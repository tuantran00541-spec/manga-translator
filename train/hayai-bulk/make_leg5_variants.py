#!/usr/bin/env python3
"""Leg5 eval variants: split each raw checkpoint into gen / ema arms.

train.py checkpoints carry both "gen" (raw generator) and "ema_gen"
(EMA shadow). export_onnx.py / eval.py prefer "ema_gen", so evaluating
the raw generator needs a checkpoint whose gen AND ema_gen are both
the raw gen. This script derives, per requested step N:

  ckpt_stepN_gen.pt   gen = ema_gen = source gen
  ckpt_stepN_ema.pt   gen = ema_gen = source ema_gen

and optionally a weight-averaged pair over --avg-steps:

  ckpt_avg250_350_500_gen.pt   gen = ema_gen = mean of source gens
  ckpt_avg250_350_500_ema.pt   gen = ema_gen = mean of source ema_gens

Averaging: float/complex tensors are averaged (in float32, cast back
to the source dtype); non-float tensors (e.g. BN num_batches_tracked)
are cloned from the first checkpoint. All averaged checkpoints must
share identical keys and shapes (asserted).

Each output config gains leg5_variant ("gen"/"ema"/"avg_gen"/"avg_ema")
and source_step (int, or the list of averaged steps).

Usage:
  python make_leg5_variants.py --src-dir runs/hayai-bulk \
      --out-dir eval_ckpts --steps 100,200,250,350,500,750,1000 \
      --avg-steps 250,350,500
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


def parse_steps(text: str) -> list[int]:
    if not text or not text.strip():
        return []
    steps = [int(x) for x in text.split(",") if x.strip()]
    if not steps or min(steps) < 1:
        raise SystemExit(f"steps must be comma-separated ints > 0, got {text!r}")
    return steps


def load_ckpt(path: Path) -> dict:
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoints produced by train.py hold tensors + a plain config
        # dict; fall back only for those trusted, self-produced files.
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "gen" not in ckpt or "ema_gen" not in ckpt:
        raise SystemExit(f"{path}: checkpoint must hold 'gen' and 'ema_gen'")
    return ckpt


def clone_sd(sd: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sd.items()}


def average_sds(sds: list[dict], what: str) -> dict:
    keys = list(sds[0].keys())
    for sd in sds[1:]:
        assert list(sd.keys()) == keys, f"{what}: key mismatch across checkpoints"
        for k in keys:
            assert sd[k].shape == sds[0][k].shape, f"{what}: shape mismatch on {k}"
    out = {}
    for k in keys:
        t0 = sds[0][k]
        if torch.is_tensor(t0) and (t0.is_floating_point() or t0.is_complex()):
            acc = t0.to(torch.float64) if t0.is_complex() else t0.to(torch.float32)
            acc = acc.clone()
            for sd in sds[1:]:
                acc += sd[k].to(acc.dtype)
            out[k] = (acc / len(sds)).to(t0.dtype)
        else:
            out[k] = t0.clone() if torch.is_tensor(t0) else t0
    return out


def save_variant(out_dir: Path, name: str, sd: dict, step, base_config: dict,
                 variant: str, source_step) -> Path:
    config = dict(base_config or {})
    config["leg5_variant"] = variant
    config["source_step"] = source_step
    sd = clone_sd(sd)
    path = out_dir / name
    torch.save({"gen": sd, "ema_gen": clone_sd(sd), "step": step,
                "config": config}, path)
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    print(f"  {name}  md5={md5}  ({path.stat().st_size} bytes)", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", required=True, help="dir holding ckpt_stepN.pt")
    ap.add_argument("--out-dir", required=True, help="dir for derived variants")
    ap.add_argument("--steps", default="100,200,250,350,500,750,1000",
                    help="comma-separated source steps")
    ap.add_argument("--avg-steps", default="250,350,500",
                    help="comma-separated steps to weight-average ('' = none)")
    a = ap.parse_args()

    steps = parse_steps(a.steps)
    avg_steps = parse_steps(a.avg_steps)
    src_dir, out_dir = Path(a.src_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpts = {}
    for n in steps:
        p = src_dir / f"ckpt_step{n}.pt"
        if not p.exists():
            raise SystemExit(f"missing source checkpoint: {p}")
        ckpts[n] = load_ckpt(p)
    for n in avg_steps:
        if n not in ckpts:
            p = src_dir / f"ckpt_step{n}.pt"
            if not p.exists():
                raise SystemExit(f"missing avg source checkpoint: {p}")
            ckpts[n] = load_ckpt(p)

    print(f"make_leg5_variants: steps={steps} avg_steps={avg_steps} -> {out_dir}",
          flush=True)
    written = []
    for n in steps:
        ck = ckpts[n]
        written.append(save_variant(out_dir, f"ckpt_step{n}_gen.pt", ck["gen"],
                                    n, ck.get("config"), "gen", n))
        written.append(save_variant(out_dir, f"ckpt_step{n}_ema.pt", ck["ema_gen"],
                                    n, ck.get("config"), "ema", n))
    if avg_steps:
        tag = "_".join(str(n) for n in avg_steps)
        avg_gen = average_sds([ckpts[n]["gen"] for n in avg_steps], "avg gen")
        avg_ema = average_sds([ckpts[n]["ema_gen"] for n in avg_steps], "avg ema")
        base_cfg = ckpts[avg_steps[0]].get("config")
        written.append(save_variant(out_dir, f"ckpt_avg{tag}_gen.pt", avg_gen,
                                    avg_steps[-1], base_cfg, "avg_gen", avg_steps))
        written.append(save_variant(out_dir, f"ckpt_avg{tag}_ema.pt", avg_ema,
                                    avg_steps[-1], base_cfg, "avg_ema", avg_steps))
    print(f"make_leg5_variants DONE: {len(written)} files", flush=True)
    for p in written:
        print(f"  {p.name}", flush=True)


if __name__ == "__main__":
    main()
