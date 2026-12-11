"""Worker B (kiuyha-deep-weights) — prep step for the GitHub fine-tune legs.

Usage: deepb_prep.py --arm {scorebranch|p5reinit|p4reinit|sppfcut}
                     --start-pt kiuyha-tuned-new5.pt --out start.pt
                     [--yaml-out yolo26n-sppfcut.yaml]
Runs on the GitHub runner (ultralytics 8.4.164, CPU torch) and locally
(hayai venv, torch 2.15 + ultralytics 8.4.164) for smoke tests.

Arms:
  scorebranch  no-op: copy start weights (train head-only via freeze=23).
  p5reinit     re-init the full P5 path (model.20 + model.22 + cv2.2/cv3.2)
               Kaiming-uniform conv weights, BN weight=1/bias=0/mean=0/var=1,
               conv bias=0; score bias cv3.2.2 restored to the NEW5 P5 prior -4.55.
  p4reinit     same for the P4 path (model.17 + model.19 + cv2.1/cv3.1),
               score bias cv3.1.2 restored to -5.94.
  sppfcut      TRUE architecture surgery: drop the SPPF backbone node (#9)
               from the yolo26n yaml, remap every layer ref > 9 down by 1,
               rebuild the model, load NEW5 weights with remapped keys
               (strict=True must pass — SPPF keys are the only ones dropped).

Deterministic: torch.manual_seed(0) before any re-init.
"""
import argparse
import math
import shutil
import sys
from pathlib import Path

import torch

# State-dict key prefixes per path (NEW5 .pt uses one2one_cv2/one2one_cv3).
P5_PREFIXES = ["model.20.", "model.22.", "model.23.one2one_cv2.2.", "model.23.one2one_cv3.2."]
P4_PREFIXES = ["model.17.", "model.19.", "model.23.one2one_cv2.1.", "model.23.one2one_cv3.1."]
SCORE_BIAS = {
    "p5": ("model.23.one2one_cv3.2.2.bias", -4.55),
    "p4": ("model.23.one2one_cv3.1.2.bias", -5.94),
}


def load_sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = model.state_dict() if hasattr(model, "state_dict") else model
    return {k: v.clone() for k, v in sd.items()}


def save_sd(sd, out):
    torch.save({"model": sd}, out)

def reinit_path(sd, prefixes, score_key, score_val):
    torch.manual_seed(0)
    n_w = n_b = n_bn = n_stat = 0
    touched = []
    for k in list(sd):
        if not any(k.startswith(p) for p in prefixes):
            continue
        t = sd[k]
        if k.endswith("conv.weight") and t.dim() >= 2:
            torch.nn.init.kaiming_uniform_(t, a=math.sqrt(5))
            n_w += 1
        elif k.endswith(".bias"):
            t.zero_()
            n_b += 1
        elif k.endswith("bn.weight"):
            t.fill_(1.0)
            n_bn += 1
        elif k.endswith("running_mean"):
            t.zero_()
            n_stat += 1
        elif k.endswith("running_var"):
            t.fill_(1.0)
            n_stat += 1
        elif k.endswith("num_batches_tracked"):
            pass  # BN step counter: intentionally left alone
        else:
            # e.g. cv2/cv3 internal conv weights covered above; anything else: zero
            t.zero_()
            n_b += 1
        touched.append(k)
    assert touched, f"no keys matched prefixes {prefixes}"
    sd[score_key] = torch.tensor([score_val], dtype=torch.float32)
    return {"reinit_tensors": len(touched), "conv_weights": n_w,
            "biases_zeroed": n_b, "bn_weights": n_bn, "bn_stats": n_stat,
            "score_bias_restored": {score_key: score_val}}


def sppfcut_yaml():
    """Return (yaml_dict, sppf_index) with SPPF removed and refs remapped."""
    import ultralytics
    from ultralytics.utils import YAML
    src = Path(ultralytics.__file__).parent / "cfg" / "models" / "26" / "yolo26.yaml"
    d = YAML.load(str(src))
    d["nc"] = 1
    backbone = d["backbone"]
    sppf_idx = next(i for i, e in enumerate(backbone) if e[2] == "SPPF")
    del backbone[sppf_idx]

    def remap_from(f):
        if isinstance(f, int):
            if f == sppf_idx:
                raise ValueError("a layer references SPPF directly")
            return f - 1 if f > sppf_idx else f
        if isinstance(f, list):
            return [remap_from(x) for x in f]
        return f

    for section in ("backbone", "head"):
        for entry in d[section]:
            entry[0] = remap_from(entry[0])
            # Detect args are layer indices; remap them too.
            if entry[2] == "Detect":
                entry[3] = [remap_from(x) for x in entry[3]]
    return d, sppf_idx


def build_sppfcut(start_pt, yaml_out, out):
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    d, sppf_idx = sppfcut_yaml()
    YAML.save(yaml_out, d)
    print(f"sppfcut yaml written: {yaml_out} (SPPF was backbone #{sppf_idx})")
    m = YOLO(str(yaml_out))
    sd_old = load_sd(start_pt)
    sd_new = {}
    dropped = []
    for k, v in sd_old.items():
        parts = k.split(".")
        if len(parts) < 2 or parts[0] != "model" or not parts[1].isdigit():
            sd_new[k] = v
            continue
        idx = int(parts[1])
        if idx == sppf_idx:
            dropped.append(k)
            continue
        if idx > sppf_idx:
            parts[1] = str(idx - 1)
        sd_new[".".join(parts)] = v
    print(f"remapped {len(sd_new)} tensors, dropped {len(dropped)} SPPF tensors")
    assert dropped, "no SPPF tensors found in start weights"
    # NOTE (Worker B2 fix 2, 2026-12-11): name-based asserts on model.<sppf_idx>.*
    # are BOTH wrong — remapped layer sppf_idx+1 keys legitimately REUSE the
    # dropped SPPF key names (old model.10.cv1.* -> model.9.cv1.*, the new
    # layer 9 IS the old layer 10). The dropped keys were never inserted, so
    # no leak is possible by construction. The real invariant is the count
    # plus the strict load_state_dict below (missing=0, unexpected=0).
    assert len(sd_new) == len(sd_old) - len(dropped), \
        f"remap lost/added tensors: {len(sd_new)} != {len(sd_old)} - {len(dropped)}"
    missing, unexpected = m.model.load_state_dict(sd_new, strict=False)
    print(f"load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing sample:", missing[:5])
    if unexpected:
        print("  unexpected sample:", unexpected[:5])
    assert not missing and not unexpected, "strict load failed after remap"
    m.save(str(out))
    print(f"saved {out}")
    return {"sppf_index": sppf_idx, "tensors_remapped": len(sd_new),
            "sppf_tensors_dropped": len(dropped), "missing": 0, "unexpected": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["scorebranch", "p5reinit", "p4reinit", "sppfcut"])
    ap.add_argument("--start-pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yaml-out", default="yolo26n-sppfcut.yaml")
    args = ap.parse_args()
    if args.arm == "scorebranch":
        shutil.copy(args.start_pt, args.out)
        print(f"scorebranch: copied {args.start_pt} -> {args.out} (no weight change)")
        return
    if args.arm in ("p5reinit", "p4reinit"):
        from ultralytics import YOLO
        prefixes = P5_PREFIXES if args.arm == "p5reinit" else P4_PREFIXES
        key, val = SCORE_BIAS["p5" if args.arm == "p5reinit" else "p4"]
        yolo = YOLO(args.start_pt)
        sd = yolo.model.state_dict()
        before = {k: sd[k].clone() for k in sd if any(k.startswith(p) for p in prefixes)}
        info = reinit_path(sd, prefixes, key, val)
        expected_unchanged = sum(1 for k in before if k.endswith("num_batches_tracked"))
        changed = sum(1 for k in before if not torch.equal(before[k], sd[k]))
        info["tensors_changed"] = changed
        assert changed == len(before) - expected_unchanged, \
            f"only {changed}/{len(before)} changed ({expected_unchanged} num_batches_tracked expected unchanged)"
        yolo.save(args.out)
        print(f"{args.arm}: {info}")
        print(f"saved {args.out}")
        return
    if args.arm == "sppfcut":
        info = build_sppfcut(args.start_pt, args.yaml_out, args.out)
        print(f"sppfcut: {info}")
        return


if __name__ == "__main__":
    main()
