"""Export a D6 checkpoint to ONNX + parity verify (opset 17)."""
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
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model import CTDSeg  # noqa: E402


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
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = CTDSeg(d4res=True, e1_gate=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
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
    assert diff <= 1e-4, f"export verify FAILED diff={diff}"
    odd = rng.rand(1, 3, 320, 192).astype(np.float32)
    got_odd = sess.run(None, {"images": odd})[0]
    assert got_odd.shape == (1, 1, 320, 192), got_odd.shape
    side = {"ckpt": args.ckpt, "variant": ck.get("variant"),
            "arm": ck.get("arm"), "seed": ck.get("seed"),
            "step": ck.get("step"), "train_config": ck.get("train_config"),
            "md5": md5(str(out)), "bytes": out.stat().st_size,
            "nodes": len(m.graph.node),
            "op_histogram": dict(sorted(Counter(
                n.op_type for n in m.graph.node).items())),
            "verify_max_abs_diff_256": diff, "verify": "PASS"}
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps({k: side[k] for k in
                      ("arm", "md5", "bytes", "verify_max_abs_diff_256",
                       "verify")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
