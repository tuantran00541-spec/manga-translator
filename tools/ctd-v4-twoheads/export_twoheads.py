"""Export a two-heads checkpoint to ONNX + verify.

Opset 17 legacy exporter, dynamic H/W, output `seg` = sigmoid
probabilities [N,2,H,W], channel 0 = A (dialogue/narration),
channel 1 = B (display/SFX/glow/free). ORT-vs-torch max|diff| <= 1e-4
at 256x256; odd-size (320x192) ORT shape asserted. Sidecar JSON
carries md5 + the inference contract for Worker C: decode
mask = max(A,B) with per-head thresholds thrA/thrB (swept at eval;
0.3/0.3 are the rig defaults, not tuned values).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model_twoheads import CTDSegTwoHeads  # noqa: E402


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = CTDSegTwoHeads()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
    with torch.no_grad():
        ref = model(x).numpy()
    assert ref.shape == (1, 2, 256, 256), ref.shape
    torch.onnx.export(model, x, str(out), input_names=["images"],
                      output_names=["seg"], opset_version=17, dynamo=False,
                      dynamic_axes={"images": {2: "h", 3: "w"},
                                    "seg": {2: "h", 3: "w"}})
    import onnx
    import onnxruntime as ort
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    diff_ch = [float(np.abs(got[:, c] - ref[:, c]).max()) for c in (0, 1)]
    odd = rng.rand(1, 3, 320, 192).astype(np.float32)
    got_odd = sess.run(None, {"images": odd})[0]
    assert got_odd.shape == (1, 2, 320, 192), got_odd.shape
    side = {"ckpt": args.ckpt, "variant": ck.get("variant"),
            "seed": ck.get("seed"), "step": ck.get("step"),
            "config": ck.get("config"), "train_config": ck.get("train_config"),
            "md5": md5(str(out)), "bytes": out.stat().st_size,
            "nodes": len(m.graph.node),
            "output": {"name": "seg", "shape": "[N,2,H,W]", "kind": "sigmoid",
                       "channels": ["A_dialogue_narration",
                                    "B_display_sfx_glow_free"]},
            "inference_contract": {
                "decode": "mask = (A>thrA) | (B>thrB), equivalently max(A,B) "
                          "with per-head thresholds",
                "thrA_default": 0.3, "thrB_default": 0.3,
                "note": "thresholds to be swept by eval (Worker C); "
                        "H,W must be divisible by 64"},
            "verify_max_abs_diff_256": diff,
            "verify_max_abs_diff_per_channel": diff_ch,
            "verify_odd_shape_320x192": list(got_odd.shape),
            "verify": "PASS" if diff <= 1e-4 else "FAIL"}
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps(side, indent=1), flush=True)
    assert diff <= 1e-4, "export verify FAILED"


if __name__ == "__main__":
    main()
