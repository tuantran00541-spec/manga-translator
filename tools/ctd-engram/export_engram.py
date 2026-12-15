"""Export an Engram checkpoint to ONNX + verify.

Opset 17 legacy exporter, dynamic H/W, output `seg` = sigmoid
[1,1,H,W] (same contract as the champion). ORT-vs-torch max|diff|
<= 1e-4 at 256x256; odd-size 320x192 shape asserted.

For the memory arm, --nomem-out additionally exports the ablation
twin: identical weights with block.gate_scale = 0 baked in (memory
forced off). The export asserts the nomem output differs from the
memory output only through the gate (checked by re-exporting the
torch model with gate_scale=0 and comparing), and reports the mean
|p_mem - p_nomem| on the probe input as the ablation activity stat.

ONNX graph audit (advisor constraints): asserts the graph contains
TopK + Gather for the memory arm and NO BitShift/BitwiseAnd (no
in-graph hashing); reports node-op histogram in the sidecar.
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
from model_engram import CTDSegEngram  # noqa: E402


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
    ap.add_argument("--nomem-out", default="",
                    help="memory arm only: ablation ONNX (gate_scale=0)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    arm = ck.get("arm", ck.get("config", {}).get("arm", "memory"))
    cfg = ck.get("config", {})
    model = CTDSegEngram(arm=arm,
                         k_slots=cfg.get("codebook_k", 2048),
                         topk=cfg.get("topk", 4))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
    diff, ops, nnodes = export_one(model, x, out)
    assert diff <= 1e-4, f"export verify FAILED diff={diff}"
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    odd = rng.rand(1, 3, 320, 192).astype(np.float32)
    got_odd = sess.run(None, {"images": odd})[0]
    assert got_odd.shape == (1, 1, 320, 192), got_odd.shape
    side = {"ckpt": args.ckpt, "variant": ck.get("variant"), "arm": arm,
            "seed": ck.get("seed"), "step": ck.get("step"),
            "config": cfg, "train_config": ck.get("train_config"),
            "md5": md5(str(out)), "bytes": out.stat().st_size,
            "nodes": nnodes, "op_histogram": dict(sorted(ops.items())),
            "verify_max_abs_diff_256": diff,
            "verify_odd_shape_320x192": list(got_odd.shape),
            "verify": "PASS"}
    if arm == "memory":
        assert ops.get("TopK", 0) >= 1, "memory graph must contain TopK"
        assert ops.get("Gather", 0) >= 1, "memory graph must contain Gather"
        for bad in ("BitShift", "BitwiseAnd", "BitwiseOr", "BitwiseXor"):
            assert ops.get(bad, 0) == 0, f"in-graph hashing op {bad} found"
        side["onnx_audit"] = "TopK+Gather present; no bitwise/hash ops"
    if args.nomem_out:
        assert arm == "memory", "--nomem-out only for the memory arm"
        with torch.no_grad():
            p_mem = model(x).numpy()
            model.block.gate_scale.fill_(0.0)
            p_nomem_ref = model(x).numpy()
        nout = Path(args.nomem_out)
        ndiff, nops, _ = export_one(model, x, nout)
        assert ndiff <= 1e-4, f"nomem export verify FAILED diff={ndiff}"
        activity = float(np.abs(p_mem - p_nomem_ref).mean())
        side["nomem"] = {"path": str(nout), "md5": md5(str(nout)),
                         "bytes": nout.stat().st_size,
                         "verify_max_abs_diff_256": ndiff,
                         "mean_abs_p_diff_mem_vs_nomem_probe": activity}
        nout.with_suffix(".json").write_text(json.dumps(
            {"ablation_of": str(out), **side["nomem"]}, indent=1))
        print(f"nomem exported: activity(mean|dp|)={activity:.6f}", flush=True)
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    print(json.dumps({k: side[k] for k in
                      ("arm", "md5", "bytes", "nodes",
                       "verify_max_abs_diff_256", "verify")}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
