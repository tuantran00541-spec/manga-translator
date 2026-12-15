"""ENGRAM-TRANSFER Kiuyha Stage B2: add a P2 (stride-4) detection scale.

Advisor order: resolution (Stage B) failed to move single/small, so test the
stride mechanism proper before any memory. Surgery on the SPPF-cut YOLO26
yaml (all indices derived from the yaml, nothing hardcoded): insert
Upsample+Concat(backbone P2)+C3k2 after the P3 neck, rewire the bottom-up
concat refs one scale up, append one extra down+concat+C3k2 stage, and make
Detect take 4 scales [P2,P3,P4,P5]. Weights: remap old layer indices
(Detect branches shift one scale up), then load only shape-matching tensors
(backbone + top-down must load fully; bottom-up/Detect mismatches stay at
construction init and are reported). New-scale score bias = old P3 - 1.0.

Usage: p2_prep.py --start-pt start.pt --out start-p2.pt [--yaml-out y.yaml]
       p2_prep.py --smoke --start-pt new5-start.pt
"""
import argparse, importlib.util, re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_deepb():
    spec = importlib.util.spec_from_file_location(
        "deepb", HERE.parent / "kiuyha-style-balance" / "deepb_prep.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def p2_yaml():
    """Return (yaml_dict, layer_map_old_to_new, detect_abs_old, detect_abs_new)."""
    deepb = load_deepb()
    d, _ = deepb.sppfcut_yaml()
    backbone, head = d["backbone"], d["head"]
    nb = len(backbone)
    det_pos = next(i for i, e in enumerate(head) if e[2] == "Detect")
    det_from = list(head[det_pos][0])
    assert len(det_from) == 3, f"expected 3-scale Detect, got {det_from}"
    p3_abs, p4_abs, p5_abs = det_from
    p3_pos = p3_abs - nb
    p3_entry, p5_entry = head[p3_pos], head[p5_abs - nb]
    assert p3_entry[2] == "C3k2" and p5_entry[2] == "C3k2"
    p3_ch, p3_rep, p5_ch = p3_entry[3][0], p3_entry[1], p5_entry[3][0]
    assert backbone[2][2] == "C3k2", backbone[2]  # stride-4 P2 feature
    # bottom-up concat refs (head entries after P3 neck, ref = head/backbone abs)
    bu = [e for e in head[p3_pos + 1:det_pos] if e[2] == "Concat"]
    assert len(bu) == 2, f"expected 2 bottom-up concats, got {len(bu)}"
    ref_p4neck, ref_p5src = bu[0][0][1], bu[1][0][1]
    # insert P2 neck after P3 neck
    ins = [[-1, 1, "nn.Upsample", [None, 2, "nearest"]],
           [[-1, 2], 1, "Concat", [1]],
           [-1, p3_rep, "C3k2", [p3_ch, False]]]
    head[p3_pos + 1:p3_pos + 1] = ins
    # rewire: bu1 -> P3 neck, bu2 -> P4 neck (refs are absolute, unaffected by insert)
    bu[0][0][1] = p3_abs
    bu[1][0][1] = ref_p4neck
    # append extra bottom-up stage before Detect
    det_pos = next(i for i, e in enumerate(head) if e[2] == "Detect")
    p4_ch = head[p4_abs - nb + 3][3][0]
    extra = [[-1, 1, "Conv", [p4_ch, 3, 2]],
             [[-1, ref_p5src], 1, "Concat", [1]],
             [-1, p5_entry[1], "C3k2", [p5_ch, True]]]
    head[det_pos:det_pos] = extra
    det_pos = next(i for i, e in enumerate(head) if e[2] == "Detect")
    new_p5_abs = nb + det_pos - 1
    head[det_pos][0] = [p3_abs + 3, p3_abs + 6, p4_abs + 3, new_p5_abs]
    # Detect args (entry[3] = [nc]) stay untouched: parse_model appends ch.
    det_abs_old = nb + (det_pos - 6)
    layer_map = {}
    for a in range(nb + det_pos - 6):
        if a <= p3_abs:
            layer_map[a] = a
        else:
            layer_map[a] = a + 3
    layer_map[det_abs_old] = nb + det_pos
    return d, layer_map, det_abs_old, nb + det_pos


def remap_sd(sd_old, layer_map, det_abs_old):
    out = {}
    for k, v in sd_old.items():
        parts = k.split(".")
        if len(parts) >= 2 and parts[0] == "model" and parts[1].isdigit():
            idx = int(parts[1])
            if idx in layer_map:
                parts[1] = str(layer_map[idx])
                k2 = ".".join(parts)
                if idx == det_abs_old:
                    k2 = re.sub(r"\.(one2one_)?cv([23])\.(\d)\.",
                                lambda m: f".{m.group(1) or ''}cv{m.group(2)}.{int(m.group(3)) + 1}.", k2)
                out[k2] = v
                continue
        out[k] = v
    return out


def build(start_pt, yaml_out, out):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    deepb = load_deepb()
    d, layer_map, det_old, det_new = p2_yaml()
    YAML.save(yaml_out, d)
    print(f"p2 yaml written: {yaml_out} (Detect {det_old} -> {det_new})")
    m = YOLO(str(yaml_out))
    sd_new_model = m.model.state_dict()
    sd_old = deepb.load_sd(start_pt)
    cand = remap_sd(sd_old, layer_map, det_old)
    keep, dropped = {}, []
    for k, v in cand.items():
        if k in sd_new_model and sd_new_model[k].shape == v.shape:
            keep[k] = v
        else:
            dropped.append(k)
    missing = [k for k in sd_new_model if k not in keep]
    p3_abs = max(a for a, b in layer_map.items() if a == b)
    bad = [k for k in missing if k.startswith("model.") and k.split(".")[1].isdigit()
           and int(k.split(".")[1]) <= p3_abs]
    assert not bad, f"backbone/topdown tensors not reused: {bad[:5]}"
    m.model.load_state_dict(keep, strict=False)
    sd_now = m.model.state_dict()
    bias_keys = [k for k in sd_now if re.search(r"cv3\.0\.\d+\.bias$", k)]
    old_bias = next((float(v.flatten()[0]) for k, v in sd_old.items()
                     if re.search(r"cv3\.0\.\d+\.bias$", k)), None)
    if bias_keys and old_bias is not None:
        with torch.no_grad():
            for k in bias_keys:
                sd_now[k].fill_(old_bias - 1.0)
        m.model.load_state_dict(sd_now, strict=False)
        print(f"P2 score bias set to {old_bias - 1.0:.2f} (old P3 {old_bias:.2f})")
    print(f"reused {len(keep)}/{len(sd_new_model)} tensors; dropped {len(dropped)}; "
          f"fresh-init {len(missing)}")
    m.model.eval()
    with torch.no_grad():
        y = m.model(torch.zeros(1, 3, 640, 640))
    print("forward ok:", type(y).__name__)
    m.save(str(out))
    print(f"saved {out}")
    return {"reused": len(keep), "total": len(sd_new_model), "dropped": len(dropped)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-pt", default="start.pt")
    ap.add_argument("--out", default="start-p2.pt")
    ap.add_argument("--yaml-out", default="yolo26n-sppfcut-p2.yaml")
    ap.add_argument("--smoke", action="store_true",
                    help="first build sppfcut start from --start-pt (NEW5 pt)")
    args = ap.parse_args()
    if args.smoke:
        load_deepb().build_sppfcut(args.start_pt, "yolo26n-sppfcut.yaml", "start.pt")
        info = build("start.pt", args.yaml_out, args.out)
    else:
        info = build(args.start_pt, args.yaml_out, args.out)
    print(f"p2_prep: {info}")


if __name__ == "__main__":
    main()
