"""CTD A_FT precision round — fine-tune FROM A_FT with FP-penalised loss.

Init: a_ft.onnx (targeted FT of job #18; initializer names are torch
state_dict names because it was exported by the legacy torch exporter).
The loader also accepts the original V1 naming (Conv_*/ConvTranspose_*)
via rig/model.py:load_onnx_weights, so --init can point at either.

Freeze stem+E1 (c0..c20, same as variant (a) of #18), BN eval-mode,
train neck+decoder+head.

Loss (all configurable, precision-leaning):
  BCEWithLogits with per-pixel weights:
    positive pixels x pos_weight   (#18 used 3.0 = recall-biased)
    negative pixels x neg_weight   (FP penalty)
    negative pixels FAR from ink (outside dilate(mask, far_px))
      x neg_weight * far_mult      (far FP = erases art; near-ink halo
                                    is comparatively harmless)
  + tversky_w * Tversky(alpha=FP weight, beta=FN weight);
    alpha > beta leans precision (#18 used plain Dice = alpha=beta=0.5)
  optional focal gamma on the BCE term.

Dataset: a directory with dataset.json:
  {"entries": [{"id","type","crop","mask","split","weight","repeat",
                "window": bool}]}
  crop/mask are paths relative to the dataset dir. window=true samples a
  random 256x256 ink-biased window (real crops); window=false requires
  256x256 (synthetic / hard-neg). split "train" trains, "val" is only
  used for the periodic coverage/FP probe.
Hard-negative emphasis is data-side: entries of type "hardneg"/"negative"
get an extra sampling multiplier via --hn-repeat (applied on top of the
entry's own repeat), so configs can vary HN strength without rebuilding
the dataset.

Checkpointing: <out>/<name>_step<N>.pt every --save-every steps and at the
end, plus checkpoint_latest.pt (same content, stable name for resume) and
train_log.jsonl. --resume <ckpt.pt> continues weights+optimizer+step.
Export via export_onnx.py (opset 17 legacy, ORT-vs-torch verify).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import CTDSeg, build_from_onnx, load_onnx_weights  # noqa: E402

FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]
HN_TYPES = {"hardneg", "hard_negative", "negative", "screentone"}


def load_any_onnx(model: CTDSeg, path: str) -> str:
    """Load A_FT (torch state_dict names) or V1 (Conv_* names) ONNX."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    names = [t.name for t in m.graph.initializer]
    sd_keys = set(model.state_dict().keys())
    if names and all(n in sd_keys for n in names):
        sd = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy())
              for t in m.graph.initializer}
        missing = sd_keys - set(sd)
        # BN num_batches_tracked is not exported to ONNX; keep model default.
        missing = {k for k in missing if not k.endswith("num_batches_tracked")}
        assert not missing, f"missing tensors in {path}: {sorted(missing)}"
        model.load_state_dict(sd, strict=False)
        return f"torch-names ({len(sd)} tensors)"
    loaded, missing, skipped = load_onnx_weights(model, path)
    return f"v1-names ({len(loaded)} tensors, skipped={skipped})"


def tversky_loss(logits, target, alpha, beta, w_sample=None, eps=1e-6):
    p = torch.sigmoid(logits)
    tp = (p * target).sum(dim=(1, 2, 3))
    fp = (p * (1 - target)).sum(dim=(1, 2, 3))
    fn = ((1 - p) * target).sum(dim=(1, 2, 3))
    per_sample = 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    if w_sample is not None:
        return (per_sample * w_sample).mean()
    return per_sample.mean()


def precision_loss(logits, y, w_sample, pos_w, neg_w, far_mult, far_px,
                   tv_alpha, tv_beta, tv_w, focal_gamma, dice_w=0.0,
                   ohem_frac=1.0):
    # per-pixel weight map
    wmap = torch.where(y > 0.5,
                       torch.full_like(y, pos_w),
                       torch.full_like(y, neg_w))
    if far_mult != 1.0 and far_px > 0:
        k = 2 * far_px + 1
        near = F.max_pool2d(y, kernel_size=k, stride=1, padding=far_px)
        far_neg = (y <= 0.5) & (near <= 0.5)
        wmap = torch.where(far_neg, wmap * far_mult, wmap)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if focal_gamma > 0:
        p = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, p, 1 - p)
        bce = bce * ((1 - pt).clamp(min=1e-4) ** focal_gamma)
    if 0.0 < ohem_frac < 1.0:
        neg_active = y <= 0.5
        n_neg = int(neg_active.sum().item())
        if n_neg > 32:
            k = max(1, int(np.ceil(ohem_frac * n_neg)))
            neg_scores = (bce.detach() * wmap.detach())[neg_active]
            thresh = torch.kthvalue(neg_scores, max(1, n_neg - k + 1)).values
            easy_neg = neg_active & ((bce.detach() * wmap.detach()) < thresh)
            wmap = torch.where(easy_neg, wmap * 0.15, wmap)
    bce = ((bce * wmap).mean(dim=(1, 2, 3)) * w_sample).mean()
    tv = tversky_loss(logits, y, tv_alpha, tv_beta, w_sample=w_sample) if tv_w else torch.zeros((), device=logits.device)
    dice = tversky_loss(logits, y, 0.5, 0.5, w_sample=w_sample) if dice_w else torch.zeros((), device=logits.device)
    return bce + tv_w * tv + dice_w * dice, bce.detach(), tv.detach()


_PAIR_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
_PAIR_CACHE_BYTES = 0
_PAIR_CACHE_LIMIT = 256 * 1024 * 1024


def load_pair(crop_path, mask_path, cache_limit=_PAIR_CACHE_LIMIT):
    """Load BGR uint8 crop + binary mask with optional bounded LRU cache."""
    global _PAIR_CACHE_BYTES
    key = (str(crop_path), str(mask_path))
    if cache_limit > 0 and key in _PAIR_CACHE:
        img, msk = _PAIR_CACHE.pop(key)
        _PAIR_CACHE[key] = (img, msk)
        return img, msk
    img = cv2.imread(key[0], cv2.IMREAD_COLOR)
    msk = cv2.imread(key[1], cv2.IMREAD_GRAYSCALE)
    assert img is not None and msk is not None, (crop_path, mask_path)
    mb = msk > 0
    if cache_limit > 0:
        sz = img.nbytes + mb.nbytes
        while _PAIR_CACHE and _PAIR_CACHE_BYTES + sz > cache_limit:
            _old_k = next(iter(_PAIR_CACHE))
            oi, om = _PAIR_CACHE.pop(_old_k)
            _PAIR_CACHE_BYTES -= oi.nbytes + om.nbytes
        if sz <= cache_limit:
            _PAIR_CACHE[key] = (img, mb)
            _PAIR_CACHE_BYTES += sz
    return img, mb


def apply_complex_aug(img, msk, rng, scale_range=None, photometric_p=0.0):
    """Multi-scale + tone/contrast/blur jitter for complex manga text/art."""
    if scale_range is not None and scale_range[1] > scale_range[0] and rng.random() < 0.7:
        s = rng.uniform(scale_range[0], scale_range[1])
        if abs(s - 1.0) > 0.03:
            nh = max(32, int(round(img.shape[0] * s)))
            nw = max(32, int(round(img.shape[1] * s)))
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp)
            msk = cv2.resize(msk.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    if photometric_p > 0.0 and rng.random() < photometric_p:
        out = img.astype(np.float32)
        alpha = rng.uniform(0.82, 1.18)
        beta = rng.uniform(-16.0, 16.0)
        out = np.clip(out * alpha + beta, 0.0, 255.0)
        gamma = rng.uniform(0.85, 1.18)
        out = np.power(out / 255.0, gamma) * 255.0
        img = np.clip(out, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.35:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
    return img, msk


def random_window(img, msk, rng, size=256):
    h, w = img.shape[:2]
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        msk = cv2.copyMakeBorder(msk.astype(np.uint8), 0, ph, 0, pw,
                                 cv2.BORDER_REFLECT).astype(bool)
        h, w = img.shape[:2]
    best = None
    for _ in range(12):
        y = rng.randint(0, h - size)
        x = rng.randint(0, w - size)
        frac = msk[y:y + size, x:x + size].mean()
        if 0.02 <= frac <= 0.6:
            return img[y:y + size, x:x + size], msk[y:y + size, x:x + size]
        if best is None or abs(frac - 0.15) < abs(best[2] - 0.15):
            best = (y, x, frac)
    y, x, _ = best
    return img[y:y + size, x:x + size], msk[y:y + size, x:x + size]


def parse_repeat_spec(spec):
    """'group:type:mult;...' with * wildcards -> list of (group,type,mult)."""
    out = []
    for part in (spec or "").split(";"):
        part = part.strip()
        if not part:
            continue
        g, t, m = part.rsplit(":", 2)
        out.append((g, t, float(m)))
    return out


class TrainSet:
    def __init__(self, data_dir: Path, seed=0, hn_repeat=1.0,
                 hn_weight_mult=1.0, repeat_spec=""):
        self.rng = random.Random(1234 + seed)
        self.dir = data_dir
        man = json.loads((data_dir / "dataset.json").read_text())
        self.items = []   # (crop, mask, type, weight, window)
        self.val = []
        spec = parse_repeat_spec(repeat_spec)
        for e in man["entries"]:
            w = float(e.get("weight", 1.0))
            if e["type"] in HN_TYPES:
                w *= hn_weight_mult
            rec = (data_dir / e["crop"], data_dir / e["mask"], e["type"],
                   w, bool(e.get("window", False)), e.get("group", ""))
            if e.get("split", "train") == "val":
                self.val.append(rec)
                continue
            rep = float(e.get("repeat", 1))
            if e["type"] in HN_TYPES:
                rep *= hn_repeat
            for g, t, m in spec:
                if g in ("*", e.get("group", "")) and t in ("*", e["type"]):
                    rep *= m
            # fractional repeat -> probabilistic extra copy, deterministic rng
            n = int(rep) + (1 if self.rng.random() < rep - int(rep) else 0)
            self.items.extend([rec] * max(n, 0))
        from collections import Counter
        print("train items:", len(self.items),
              dict(Counter(i[2] for i in self.items)), flush=True)
        print("train items by group:type:",
              dict(Counter(f"{i[5]}:{i[2]}" for i in self.items)), flush=True)
        print("val items:", len(self.val),
              dict(Counter(i[2] for i in self.val)), flush=True)
        assert self.items, "empty train set"

    def batch(self, n, cache_limit=_PAIR_CACHE_LIMIT,
              scale_range=None, photometric_p=0.0):
        xs, ys, ws = [], [], []
        for _ in range(n):
            cp, mp, typ, w, window, *_ = self.rng.choice(self.items)
            img, msk = load_pair(cp, mp, cache_limit=cache_limit)
            if scale_range is not None or photometric_p > 0.0:
                img, msk = apply_complex_aug(
                    img, msk, self.rng, scale_range=scale_range, photometric_p=photometric_p)
            if window or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, self.rng)
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                msk = np.fliplr(msk)
            x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                 .transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            xs.append(torch.from_numpy(x))
            ys.append(torch.from_numpy(
                np.ascontiguousarray(msk[None, None].astype(np.float32))))
            ws.append(w)
        return torch.cat(xs), torch.cat(ys), torch.tensor(ws, dtype=torch.float32)


@torch.no_grad()
def val_probe(model, ds: TrainSet, n_per_type=8):
    """Coverage (ink recall @p>0.3) and FP-area (frac of non-ink p>0.3)
    per type on the val split. Negative-only types report cov=None."""
    by_type = {}
    for rec in ds.val:
        by_type.setdefault(rec[2], []).append(rec)
    model.eval()
    out = {}
    for typ, recs in sorted(by_type.items()):
        covs, fps = [], []
        for cp, mp, _, _, window, *_ in recs[:n_per_type]:
            img, msk = load_pair(cp, mp)
            if window or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, random.Random(7))
            x = torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                  .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
            p = model(x).numpy()[0, 0] > 0.3
            if msk.any():
                covs.append(float((p & msk).sum() / msk.sum()))
            if (~msk).any():
                fps.append(float((p & ~msk).sum() / (~msk).sum()))
        out[typ] = {"cov": round(float(np.mean(covs)), 4) if covs else None,
                    "fp": round(float(np.mean(fps)), 4) if fps else None,
                    "n": min(len(recs), n_per_type)}
    return out


def parse_scale_range(spec):
    if not spec or not spec.strip():
        return None
    parts = [float(p.strip()) for p in spec.split(",")]
    assert len(parts) == 2 and 0.25 <= parts[0] <= parts[1] <= 2.5, f"bad scale range: {spec}"
    return (parts[0], parts[1])


def resolve_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="config name, e.g. p1_hnstrong")
    ap.add_argument("--init", required=True, help="init ONNX (A_FT or V1)")
    ap.add_argument("--data", required=True, help="dataset dir with dataset.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--pos-weight", type=float, default=1.5)
    ap.add_argument("--neg-weight", type=float, default=2.0)
    ap.add_argument("--far-mult", type=float, default=2.0)
    ap.add_argument("--far-px", type=int, default=3)
    ap.add_argument("--tversky-alpha", type=float, default=0.6)
    ap.add_argument("--tversky-beta", type=float, default=0.4)
    ap.add_argument("--tversky-w", type=float, default=1.0)
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--ohem-frac", type=float, default=1.0)
    ap.add_argument("--dice-w", type=float, default=0.0)
    ap.add_argument("--hn-repeat", type=float, default=1.0)
    ap.add_argument("--hn-weight-mult", type=float, default=1.0,
                    help="multiplier on hard_negative sample weight "
                         "(dataset bakes weight=2, so 0.5 -> effective 1)")
    ap.add_argument("--repeat-spec", default="",
                    help="'group:type:mult;...' extra sampling repeat, "
                         "* wildcards (dark-positive oversample)")
    ap.add_argument("--scale-jitter", default="",
                    help="random resize range 'lo,hi' before crop (e.g. '0.75,1.20')")
    ap.add_argument("--photometric-p", type=float, default=0.0)
    ap.add_argument("--cache-mb", type=int, default=256)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", default="", help="checkpoint .pt to resume from")
    args = ap.parse_args()
    if args.grad_accum < 1 or args.steps < 1 or args.lr <= 0:
        raise SystemExit("--grad-accum >= 1, --steps >= 1, and --lr > 0 required")
    scale_range = parse_scale_range(args.scale_jitter)
    cache_limit = max(0, int(args.cache_mb)) * 1024 * 1024

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    use_amp = bool(args.amp and dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()

    # Architecture from the init ONNX itself: the pruned 17MB model on main
    # (neck/decoder/head widths cut, no D4res) and the old 100MB model both
    # load through this path; parity_check.py gates the forward match.
    model = build_from_onnx(args.init)
    print("init:", args.init, load_any_onnx(model, args.init), "device:", dev, "amp:", use_amp, flush=True)
    print("arch: d4res", model.d4res, "widths", model.widths, flush=True)
    model.to(dev)
    for name in FREEZE_SHALLOW:
        for p in getattr(model, name).parameters():
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"frozen stem+E1 {FREEZE_SHALLOW}; trainable {n_train}/{n_total}",
          flush=True)
    model.eval()  # BN stats frozen, as in #18

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr_min)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        if "scheduler" in ck:
            sched.load_state_dict(ck["scheduler"])
        else:
            for _ in range(start_step):
                sched.step()
        print(f"resumed {args.resume} at step {start_step}", flush=True)

    ds = TrainSet(Path(args.data), seed=args.seed, hn_repeat=args.hn_repeat,
                  hn_weight_mult=args.hn_weight_mult,
                  repeat_spec=args.repeat_spec)
    print("config:", json.dumps(cfg), flush=True)
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    def save(step):
        ck = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(),
              "variant": args.name, "seed": args.seed, "step": step,
              "config": {"d4res": model.d4res, "e1_gate": False,
                         "up_widths": list(model.up_widths),
                         "widths": dict(model.widths)},
              "train_config": cfg}
        torch.save(ck, out / f"{args.name}_step{step}.pt")
        torch.save(ck, out / "checkpoint_latest.pt")
        print("saved", out / f"{args.name}_step{step}.pt", flush=True)

    with open(log_path, "a" if start_step else "w") as lf:
        lf.write(json.dumps({"event": "start", "config": cfg,
                             "start_step": start_step}) + "\n"); lf.flush()
        if ds.val and dev.type == "cpu":
            v0 = val_probe(model, ds)
            print("val@init:", v0, flush=True)
            lf.write(json.dumps({"step": start_step, "val": v0}) + "\n"); lf.flush()
        for step in range(start_step + 1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            loss_acc = bce_acc = tv_acc = 0.0
            last_logits = last_y = None
            for _ in range(args.grad_accum):
                x, y, w = ds.batch(
                    args.batch, cache_limit=cache_limit,
                    scale_range=scale_range, photometric_p=args.photometric_p)
                x, y, w = x.to(dev), y.to(dev), w.to(dev)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x, return_logits=True)
                    loss, bce, tv = precision_loss(
                        logits, y, w, args.pos_weight, args.neg_weight,
                        args.far_mult, args.far_px, args.tversky_alpha,
                        args.tversky_beta, args.tversky_w, args.focal_gamma,
                        args.dice_w, ohem_frac=args.ohem_frac)
                    scaled = loss / args.grad_accum
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_acc += float(loss.detach()) / args.grad_accum
                bce_acc += float(bce) / args.grad_accum
                tv_acc += float(tv) / args.grad_accum
                last_logits, last_y = logits, y
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
            if step % args.log_every == 0 or step == start_step + 1:
                with torch.no_grad():
                    p = torch.sigmoid(last_logits.float().cpu()) > 0.3
                    ink = last_y.cpu() > 0.5
                    cov = float((p & ink).sum() / ink.sum()) if ink.any() else None
                    fp = float((p & ~ink).sum() / (~ink).sum()) if (~ink).any() else None
                rec = {"step": step, "loss": round(loss_acc, 4),
                       "bce": round(bce_acc, 4), "tversky": round(tv_acc, 4),
                       "batch_cov": round(cov, 4) if cov is not None else None,
                       "batch_fp": round(fp, 4) if fp is not None else None,
                       "lr": opt.param_groups[0]["lr"],
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if ds.val and step % args.val_every == 0:
                model_cpu = model if dev.type == "cpu" else model.cpu()
                vc = val_probe(model_cpu, ds)
                if dev.type != "cpu":
                    model.to(dev)
                print(f"step {step} val:", vc, flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    print(f"DONE {args.name} steps={args.steps} "
          f"wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
