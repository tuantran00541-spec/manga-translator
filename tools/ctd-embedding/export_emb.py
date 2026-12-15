"""Export a CTD-Embedding checkpoint to ONNX + verify.

Opset 17 legacy exporter, dynamic H/W, output `seg` = sigmoid
[1,1,H,W] (same contract as the champion). ORT-vs-torch max|diff|
<= 1e-4 at 256x256; odd-size 320x192 shape asserted.

--off-out additionally exports the fusion-off twin: identical
weights with head.fusion_scale = 0 baked in (embedding contribution
forced to zero). Reports mean |p_on - p_off| on the probe input as
the fusion activity stat. ONNX audit: no bitwise/hash ops; the
embedding head must be plain Conv/Normalize/Resize arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model_emb import CTDSegEmb  # noqa: E402


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(model, x, out: Path):
    torch.onnx.export(model, x, str(out), input_names=["images"],
                      output_names=["seg"], opset_version=17, dynamo=False,
                      dynamic_axes={"images": {2: "h", 3: "w"},
                                    "seg": {2: "h", 3: "w"}})
    import onnx
    import onnxruntime as ort
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"images": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    ops = Counter(n.op_type for n in m.graph.node)
    return diff, ops, len(m.graph.node)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--off-out", default="",
                    help="fusion-off twin ONNX (fusion_scale=0)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arm = ck.get("arm", ck.get("config", {}).get("arm", "emb"))
    cfg = ck.get("config", {})
    model = CTDSegEmb(arm=arm)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
    diff, ops, nnodes = export_one(model, x, out)
    assert diff <= 1e-4, f"export verify FAILED diff={diff}"
    for bad in ("BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor",
                "TopK", "Gather"):
        assert ops.get(bad, 0) == 0, f"unexpected op {bad} in graph"
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    odd = rng.rand(1, 3, 320, 192).astype(np.float32)
    got_odd = sess.run(None, {"images": odd})[0]
    assert got_odd.shape == (1, 1, 320, 192), got_odd.shape
    with torch.no_grad():
        fusion_w = float(model.head.fusion_w)
    side = {"ckpt": args.ckpt, "variant": ck.get("variant"), "arm": arm,
            "seed": ck.get("seed"), "step": ck.get("step"),
            "config": cfg, "train_config": ck.get("train_config"),
            "fusion_w": fusion_w,
            "md5": md5(str(out)), "bytes": out.stat().st_size,
            "nodes": nnodes, "op_histogram": dict(sorted(ops.items())),
            "verify_max_abs_diff_256": diff,
            "verify_odd_shape_320x192": list(got_odd.shape),
            "verify": "PASS",
            "onnx_audit": "no TopK/Gather/bitwise ops (continuous head)"}
    if args.off_out:
        with torch.no_grad():
            p_on = model(x).numpy()
            model.head.fusion_scale.fill_(0.0)
            p_off_ref = model(x).numpy()
        oout = Path(args.off_out)
        odiff, oops, _ = export_one(model, x, oout)
        assert odiff <= 1e-4, f"off export verify FAILED diff={odiff}"
        activity = float(np.abs(p_on - p_off_ref).mean())
        side["off_twin"] = {"path": str(oout), "md5": md5(str(oout)),
                            "bytes": oout.stat().st_size,
                            "verify_max_abs_diff_256": odiff,
                            "mean_abs_p_diff_on_vs_off_probe": activity}
        oout.with_suffix(".json").write_text(json.dumps(
            {"fusion_off_twin_of": str(out), **side["off_twin"]}, indent=1))
        print(f"off twin exported: activity(mean|dp|)={activity:.6f}",
              flush=True)
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps({k: side[k] for k in
                      ("arm", "md5", "bytes", "nodes", "fusion_w",
                       "verify_max_abs_diff_256", "verify")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
