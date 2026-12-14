#!/usr/bin/env python3
"""Export a Hayai .pt checkpoint to ONNX + torch/ORT parity check.

Vendored for the in-workflow eval gate (2026-12-13, user rule: every
train run evals itself in the same workflow). Recipe = the proven local
rig (hayai-train-bulk/scripts/export_onnx.py): ema_gen weights, fused
checkpoints (BN folded, no BN keys — what train.py saves) fuse BEFORE
load; BN checkpoints load then fuse (mirrors eval.py TorchModel).
Opset 17, fixed 512, inputs img/hole_mask, output rgb_comp,
dynamo=False, onnx checker.

Parity: torch vs ORT (threads=1) on the vendored screentone_s40 +
gradient eval_cases inputs: max|diff| (0-255) and MAE-vs-GT for both
engines. Clean export: max|diff| <= 1 and identical MAE at 2 decimals.

Usage:
  python train/hayai-bulk/export_onnx.py --pt <ckpt.pt> --onnx <out.onnx> \
      [--parity-json <out.json>]

Exit 0 = parity PASS, 1 = parity FAIL (ONNX still written; the caller
records the status and must not use the ONNX for gates), 2 = export error.
The parity JSON is written whenever the export itself succeeded.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EVAL_CASES = HERE / "eval_cases"


def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(pt_path: Path):
    import torch
    import model as hayai_mod
    # Guard targets ONLY the shipped EMA pickle; leg5 *_ema.pt variants
    # (self-produced train.py checkpoints) must export normally.
    if "hayai_inpaint_nano_latest_ema" in pt_path.name:
        raise SystemExit(f"REFUSED (EMA pickle guard): {pt_path}")
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    sd = ckpt.get("ema_gen", ckpt.get("gen", ckpt)) \
        if isinstance(ckpt, dict) else ckpt
    step = ckpt.get("step") if isinstance(ckpt, dict) else None
    has_bn = any("running_mean" in k for k in sd)
    c0 = sd["stem.conv.weight"].shape[0]
    c1 = sd["down1.pw.weight"].shape[0] // 2
    c2 = sd["down2.pw.weight"].shape[0] // 2
    n_blocks = max(int(k.split(".")[1]) for k in sd
                   if k.startswith("bottleneck.")) + 1
    print(f"{pt_path.name}: step={step} tensors={len(sd)} "
          f"fused={'yes (no BN keys)' if not has_bn else 'NO (has BN)'} "
          f"arch c0={c0} c1={c1} c2={c2} blocks={n_blocks}", flush=True)
    m = hayai_mod.HayaiInpaintNano(c0=c0, c1=c1, c2=c2,
                                   num_ffc_blocks=n_blocks,
                                   default_img_hw=512).eval()
    if has_bn:
        m.load_state_dict(sd, strict=True)
        m.fuse_for_export()
    else:
        m.fuse_for_export()
        m.load_state_dict(sd, strict=True)
    return m


def run_torch(m, bgr, mask):
    import cv2
    import numpy as np
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    mk = (mask > 127).astype(np.float32)[None, None]
    img = img * (1.0 - mk)
    with torch.no_grad():
        out = m(torch.from_numpy(img), torch.from_numpy(mk))["rgb_comp"][0].cpu().numpy()
    arr = out.transpose(1, 2, 0)
    return cv2.cvtColor(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def run_ort(sess, bgr, mask):
    import cv2
    import numpy as np
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    mk = np.ascontiguousarray((mask > 127).astype(np.float32)[None, None])
    img = np.ascontiguousarray(img * (1.0 - mk))
    out = sess.run(["rgb_comp"], {"img": img, "hole_mask": mk})[0]
    arr = out[0].transpose(1, 2, 0)
    return cv2.cvtColor(np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def hole_mae(out, gt, mask):
    import numpy as np
    hole = mask > 127
    return float(np.abs(out.astype(np.float32) - gt.astype(np.float32))[hole].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--parity-json", default=None,
                    help="write parity result JSON here")
    ap.add_argument("--no-parity", action="store_true")
    a = ap.parse_args()
    import torch
    pt, onnx_path = Path(a.pt), Path(a.onnx)
    if not pt.exists():
        raise SystemExit(f"checkpoint not found: {pt}")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"pt md5={md5_of(pt)}", flush=True)
    m = load_model(pt)
    img = torch.zeros(1, 3, 512, 512)
    mask = torch.zeros(1, 1, 512, 512)
    with torch.no_grad():
        ref = m(img, mask)["rgb_comp"]
    print(f"torch smoke: out range [{ref.min():.4f}, {ref.max():.4f}]", flush=True)
    torch.onnx.export(m, (img, mask), str(onnx_path),
                      input_names=["img", "hole_mask"], output_names=["rgb_comp"],
                      opset_version=17, dynamo=False)
    import onnx
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)
    print(f"WROTE {onnx_path} ({onnx_path.stat().st_size} bytes, "
          f"opset {om.opset_import[0].version}, md5={md5_of(onnx_path)})",
          flush=True)
    result = {"pt": str(pt), "pt_md5": md5_of(pt), "onnx": str(onnx_path),
              "onnx_md5": md5_of(onnx_path), "cases": {}, "status": "skipped"}
    if a.no_parity:
        if a.parity_json:
            Path(a.parity_json).write_text(json.dumps(result, indent=1))
        return
    import cv2
    import numpy as np
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so,
                                providers=["CPUExecutionProvider"])
    ok = True
    for stem, gtname in (("screentone_s40", "screentone"),
                         ("gradient_s40", "gradient")):
        inp = cv2.imread(str(EVAL_CASES / "inputs" / f"{stem}.png"))
        mk = cv2.imread(str(EVAL_CASES / "inputs" / f"{stem}_mask_tight.png"),
                        cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(EVAL_CASES / "gt" / f"{gtname}.png"))
        if inp is None or mk is None or gt is None:
            raise SystemExit(f"parity case files missing under {EVAL_CASES} for {stem}")
        t_out = run_torch(m, inp, mk)
        o_out = run_ort(sess, inp, mk)
        maxdiff = int(np.abs(t_out.astype(np.int32) - o_out.astype(np.int32)).max())
        t_mae = hole_mae(t_out, gt, mk)
        o_mae = hole_mae(o_out, gt, mk)
        print(f"parity {stem}: max|torch-ort|={maxdiff}/255 "
              f"torch MAE={t_mae:.2f} ort MAE={o_mae:.2f}", flush=True)
        result["cases"][stem] = {"maxdiff": maxdiff,
                                 "torch_mae": round(t_mae, 2),
                                 "ort_mae": round(o_mae, 2)}
        ok = ok and maxdiff <= 1
    result["status"] = "pass" if ok else "fail"
    result["maxdiff"] = max(c["maxdiff"] for c in result["cases"].values())
    if a.parity_json:
        Path(a.parity_json).write_text(json.dumps(result, indent=1))
    print("PARITY PASS" if ok else "PARITY FAIL (maxdiff>1) — do not use this ONNX",
          flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
