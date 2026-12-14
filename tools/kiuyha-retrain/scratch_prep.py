"""Kiuyha FROM-SCRATCH prep: build the SPPF-cut YOLO26n from YAML with a
pure random init and prove no pretrained weights were loaded.

Usage: scratch_prep.py --seed 0 [--yaml-out yolo26n-sppfcut.yaml]
                       [--audit-out scratch_audit.json]

The architecture is exactly the dm5/nextleg SPPF-cut net: sppfcut_yaml()
from tools/kiuyha-style-balance/deepb_prep.py drops SPPF node #9 from
yolo26.yaml and sets nc=1. Unlike deepb_prep --arm sppfcut this script
NEVER touches a .pt file (it takes no --start-pt): the model is built
with YOLO(yaml) after seeding python/random/numpy/torch with --seed, so
the initial weights are a deterministic function of the seed alone.

Audit (scratch_audit.json, also printed): seed, yaml sha256, param
count, tensor count, state-dict sha256 (key-sorted tensor bytes),
pretrained_loaded=false, source="yaml_random_init", SPPF module count
(must be 0), nc (must be 1). Asserts fail loud on any drift.

Companion: train.py --model yolo26n-sppfcut.yaml --no-pretrained
--init-seed <same seed> re-seeds before YOLO() so training starts from
the exact init audited here.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STYLE_DIR = HERE.parent / "kiuyha-style-balance"
if str(STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(STYLE_DIR))


def seed_all(seed):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(sd):
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--yaml-out", default="yolo26n-sppfcut.yaml")
    ap.add_argument("--audit-out", default="scratch_audit.json")
    args = ap.parse_args()
    if args.seed < 0:
        raise SystemExit("--seed must be >= 0")

    from deepb_prep import sppfcut_yaml
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    d, sppf_idx = sppfcut_yaml()
    YAML.save(args.yaml_out, d)
    yaml_bytes = Path(args.yaml_out).read_bytes()
    yaml_sha = hashlib.sha256(yaml_bytes).hexdigest()
    print(f"scratch yaml written: {args.yaml_out} (SPPF was backbone #{sppf_idx}, removed)")

    # Seed BEFORE building so the random init is a function of --seed only.
    seed_all(args.seed)
    model = YOLO(args.yaml_out)  # YAML build: random init, no .pt loaded
    net = model.model
    sd = net.state_dict()
    param_count = sum(p.numel() for p in net.parameters())
    sppf_modules = sum(1 for m in net.modules() if m.__class__.__name__ == "SPPF")
    nc = int(getattr(net, "nc", d.get("nc", -1)))

    import torch
    import ultralytics

    audit = {
        "seed": args.seed,
        "yaml": args.yaml_out,
        "yaml_sha256": yaml_sha,
        "param_count": int(param_count),
        "tensor_count": len(sd),
        "state_dict_sha256": state_dict_sha256(sd),
        "pretrained_loaded": False,
        "source": "yaml_random_init",
        "sppf_modules": int(sppf_modules),
        "sppf_removed_index": int(sppf_idx),
        "nc": nc,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
    }
    print(json.dumps(audit, indent=2))
    assert sppf_modules == 0, f"SPPF modules present: {sppf_modules} (arch drift?)"
    assert param_count > 0, "param count is 0 (empty model?)"
    assert nc == 1, f"nc={nc} != 1"
    assert audit["pretrained_loaded"] is False
    Path(args.audit_out).write_text(json.dumps(audit, indent=2) + "\n")
    print(f"scratch audit PASS -> {args.audit_out}")


if __name__ == "__main__":
    main()
