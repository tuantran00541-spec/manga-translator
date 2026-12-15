"""CTD D6 train rig — arms real | mix | synth (exact-alpha synthetic).

Fine-tunes champion phe_hn06v2_s0 (plain CTDSeg, no extra block).
Declared recipe (README): 1500 steps, batch 4 x gacc2, lr 5e-5
(warmup 5%, cosine to lr/10), trunk freeze 200 steps (trunk lr x0.5,
shallow frozen), boundary-loss x3, NO glow-aug. Loss = engram KNOBS
(pos 2.0 / neg 1.5 / far 2.5@4px / Tversky .45/.55 / Dice .5 /
focal .5 / soft-OHEM .8) + halo rule: D6 halo pixels get BCE weight
x0.3 and are excluded from Tversky/Dice FP counting (target = core).

Data:
  real  : dataset-v4 filtered to non-synth groups + holdout-token-free
          (holdout_filter below; drops harvest_wudang/sm, cha/mta
          harvest, glowreal_w). POS 70/NEG 30 via head_routing.
  d6    : Worker A export (d6_manifest.json / dataset.json /
          manifest.json). Loader accepts crop|img, core|core_mask|
          mask, halo|halo_mask|alpha_halo, or single `alpha` PNG
          (core = alpha>=128, halo = 0<alpha<128 dilated band is NOT
          assumed; halo = (alpha>8)&~core). Entries with empty core
          are negatives.
  mix   : POS draw 50% real / 50% D6; NEG draw 50/50 when D6 has
          negatives, else real NEG.

Every run asserts manifest series ∩ P0 holdout = ∅ and writes
train_manifest.json. Val probes (real val + D6 val) every 250 steps
form the learning curves. Checkpoints <out>/<name>_step<N>.pt.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
sys.path.insert(0, str(HERE.parent / "ctd-v4-twoheads"))
from model import CTDSeg  # noqa: E402
from train_precision import (  # noqa: E402
    _PAIR_CACHE_LIMIT, apply_complex_aug, load_any_onnx, load_pair,
    parse_scale_range, random_window, resolve_device)
import head_routing  # noqa: E402

HOLDOUT = ["wudang", "ch124", "villainous", "kunon", "busybody",
           "surv", "chc", "cha", "mta", "sm"]
HOLDOUT_TOK = re.compile(
    r"(wudang|wud_|ch124|villainous|kunon|busybody|surv|chc|"
    r"cha[-_]|_cha[-_]|mta|_sm_|^sm_|hay_a_sm|hay_a_mta|glowreal_w)",
    re.I)
KNOBS = {"pos_w": 2.0, "neg_w": 1.5, "far_mult": 2.5, "far_px": 4,
         "tv_alpha": 0.45, "tv_beta": 0.55, "tv_w": 0.5, "dice_w": 0.5,
         "halo_neg_mult": 1.5, "focal_gamma": 0.5, "ohem_frac": 0.8}
HALO_BCE_MULT = 0.3
FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]
TRUNK_MODULES = ([f"c{n}" for n in (23, 26, 29, 32, 36, 39, 43, 47, 50, 53,
                                    56, 59, 63, 66, 70, 73, 77, 81, 84, 87,
                                    90, 93, 97, 101, 104, 111, 355, 357, 359,
                                    362, 365, 367, 369, 371, 374, 377, 383,
                                    385, 387, 390, 393, 399, 401, 403, 406,
                                    409, 415, 417, 419, 422, 425)]
                 + ["up1", "up2", "up3"])
TAIL_MODULES = ["up4", "c431", "c433", "c435", "c438", "c441", "up5", "c446"]


def is_holdout(e):
    s = " ".join(str(e.get(k, "")) for k in ("id", "group", "source", "series"))
    return bool(HOLDOUT_TOK.search(s))


def d6_loss(logits, y, halo, valid, sup_w, knobs, boundary_mult):
    """head_loss replica + per-pixel halo rule + boundary band term."""
    pos_w, neg_w = knobs["pos_w"], knobs["neg_w"]
    wmap = torch.where(y > 0.5, torch.full_like(y, pos_w),
                       torch.full_like(y, neg_w))
    far_mult, far_px = knobs["far_mult"], knobs["far_px"]
    near = F.max_pool2d(y, 2 * far_px + 1, stride=1, padding=far_px)
    far_neg = (y <= 0.5) & (near <= 0.5)
    wmap = torch.where(far_neg, wmap * far_mult, wmap)
    empty = (y.sum(dim=(1, 2, 3)) == 0).view(-1, 1, 1, 1)
    wmap = torch.where(empty & (y <= 0.5),
                       wmap * knobs["halo_neg_mult"], wmap)
    wmap = torch.where(halo > 0.5, wmap * HALO_BCE_MULT, wmap)
    wmap = wmap * valid * sup_w.view(-1, 1, 1, 1)
    bce_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    fg = float(knobs.get("focal_gamma", 0.0))
    if fg > 0:
        prob = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, prob, 1.0 - prob)
        bce_map = bce_map * ((1.0 - pt).clamp(min=1e-4) ** fg)
    ohem = float(knobs.get("ohem_frac", 1.0))
    if 0.0 < ohem < 1.0:
        neg_active = y <= 0.5
        n_neg = int(neg_active.sum().item())
        if n_neg > 32:
            k = max(1, int(np.ceil(ohem * n_neg)))
            scores = (bce_map.detach() * wmap.detach())[neg_active]
            thresh = torch.kthvalue(scores, max(1, n_neg - k + 1)).values
            easy = neg_active & ((bce_map.detach() * wmap.detach()) < thresh)
            wmap = torch.where(easy, wmap * 0.15, wmap)
    bce = (bce_map * wmap).sum() / wmap.sum().clamp(min=1e-6)

    def tversky(alpha, beta):
        m = (1.0 - halo) * valid  # halo+ignore excluded from FP counting
        p = torch.sigmoid(logits)
        tp = (p * y * m).sum(dim=(1, 2, 3))
        fp = (p * (1 - y) * m).sum(dim=(1, 2, 3))
        fn = ((1 - p) * y).sum(dim=(1, 2, 3))
        per = 1 - (tp + 1e-6) / (tp + alpha * fp + beta * fn + 1e-6)
        return (per * sup_w).sum() / sup_w.sum().clamp(min=1e-6)

    tv = tversky(knobs["tv_alpha"], knobs["tv_beta"])
    dice = tversky(0.5, 0.5)
    loss = bce + knobs["tv_w"] * tv + knobs["dice_w"] * dice
    if boundary_mult > 1.0:
        dil = F.max_pool2d(y, 5, stride=1, padding=2)
        ero = 1 - F.max_pool2d(1 - y, 5, stride=1, padding=2)
        band = ((dil - ero) > 0).float()
        if band.sum() >= 1:
            bw = torch.where(y > 0.5, torch.full_like(y, pos_w),
                             torch.full_like(y, neg_w))
            bl = (F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                  * bw * band).sum() / (bw * band).sum().clamp(min=1e-6)
            loss = loss + (boundary_mult - 1.0) * 0.25 * bl
    return loss, bce.detach(), tv.detach()


def ignore_band(y, radius):
    if radius <= 0:
        return torch.ones_like(y)
    k = 2 * radius + 1
    dil = F.max_pool2d(y, k, stride=1, padding=radius)
    ero = 1 - F.max_pool2d(1 - y, k, stride=1, padding=radius)
    return 1 - (dil - ero).clamp(0, 1)


def load_d6_entry(d6_dir, e):
    """-> (img_bgr uint8, core bool, halo bool)."""
    crop = e.get("crop") or e.get("img") or e.get("image")
    img = cv2.imread(str(d6_dir / crop), cv2.IMREAD_COLOR)
    assert img is not None, f"D6 crop unreadable: {crop}"
    h, w = img.shape[:2]
    core_p = e.get("core") or e.get("core_mask") or e.get("mask")
    halo_p = e.get("halo") or e.get("halo_mask") or e.get("alpha_halo")
    if core_p:
        core = cv2.imread(str(d6_dir / core_p), cv2.IMREAD_GRAYSCALE)
        assert core is not None and core.shape == (h, w), f"core {core_p}"
        core = core > 127
        halo = np.zeros((h, w), bool)
        if halo_p:
            ha = cv2.imread(str(d6_dir / halo_p), cv2.IMREAD_GRAYSCALE)
            assert ha is not None and ha.shape == (h, w), f"halo {halo_p}"
            halo = (ha > 20) & ~core
    elif e.get("alpha"):
        a = cv2.imread(str(d6_dir / e["alpha"]), cv2.IMREAD_GRAYSCALE)
        assert a is not None and a.shape == (h, w), "alpha"
        core = a >= 128
        halo = (a > 8) & ~core
    else:
        raise SystemExit(f"D6 entry {e.get('id')} has no core/alpha")
    return img, core, halo


class Data:
    def __init__(self, args):
        self.rng = random.Random(1234 + args.seed)
        self.args = args
        self.real_pos, self.real_neg, self.real_val = [], [], []
        self.d6_pos, self.d6_neg, self.d6_val = [], [], []
        self.manifest = {"holdout": HOLDOUT, "real": {}, "d6": {}}
        if args.arm in ("real", "mix"):
            self._load_real(Path(args.data))
        if args.arm in ("mix", "synth"):
            self._load_d6(Path(args.d6))
        for name, pool in (("real_pos", self.real_pos), ("real_neg", self.real_neg),
                           ("d6_pos", self.d6_pos), ("d6_neg", self.d6_neg)):
            print(f"pool {name}: {len(pool)}", flush=True)
        if args.arm == "real":
            assert self.real_pos and self.real_neg
        if args.arm == "synth":
            assert self.d6_pos, "synth arm needs D6 positives"
        if args.arm == "mix":
            assert self.real_pos and self.d6_pos

    def _load_real(self, data_dir):
        man = json.loads((data_dir / "dataset.json").read_text())
        # AMENDMENT 2026-12-15 (declared before mix/synth dispatch):
        # strict non-synth real collapsed (glow IoU 0.033 vs champ
        # 0.239; POS pool ~114 unique). Baseline redefined as the
        # champion-recipe data minus holdout: group allowlist below.
        # synth_orig/synth_precision excluded (precision-a lineage:
        # pool contains cha/mta/sm crops). synth_glow2/synth_phe kept
        # (champion's own glow teachers; dhash audit 0/3185 near
        # holdout slices, weak window-vs-page test, recorded).
        ALLOW = {"synth_glow2", "synth_phe", "harvest_hn", "harvest_pos",
                 "harvest_kowloon", "real53"}
        kept, dropped = [], []
        for e in man["entries"]:
            if e.get("group") not in ALLOW:
                dropped.append((e["id"], f"group {e.get('group')} not in allowlist"))
                continue
            if is_holdout(e):
                dropped.append((e["id"], "holdout token"))
                continue
            kept.append(e)
        series = sorted({str(e.get("group", "")) for e in kept})
        inter = [s for s in series if HOLDOUT_TOK.search(s)]
        assert not inter, f"holdout intersection: {inter}"
        self.manifest["real"] = {
            "source": "dataset-v4 allowlist groups (amendment 2026-12-15)",
            "kept": len(kept), "dropped": len(dropped),
            "groups": series, "holdout_intersection": inter,
            "dropped_sample": dropped[:20]}
        for e in kept:
            w = float(e.get("weight", 1.0))
            synth = str(e.get("group", "")).startswith("synth")
            if e["type"] == "dialogue":
                w *= 1.5
            if e["type"] == "small":
                w *= 4.0 / 3.0
            if e["type"] in ("sfx", "sfx_shadow", "sfx_hollow") and synth:
                w = 1.8
            if e["type"] == "harvest_pos":
                w = 1.0
            if e["type"] == "glow" and synth:
                w = min(w, 0.7)
            rad = 3 if e["type"] == "harvest_pos" else (2 if (e["type"] == "glow" and synth) else 0)
            rec = {"crop": data_dir / e["crop"], "mask": data_dir / e["mask"],
                   "type": e["type"], "id": e["id"],
                   "window": bool(e.get("window", False)),
                   "weight": w, "ignore_radius": rad}
            if e.get("split", "train") == "val":
                self.real_val.append(rec)
                continue
            r = head_routing.route(e)
            rep = float(e.get("repeat", 1))
            if e["type"] in ("sfx", "sfx_shadow", "sfx_hollow", "glow_real"):
                rep = min(rep * 2.5, 20.0)
            n = int(rep) + (1 if self.rng.random() < rep - int(rep) else 0)
            (self.real_neg if r["head"] == "NEG" else self.real_pos).extend(
                [rec] * max(n, 0))
        print(f"real: kept {len(kept)} dropped {len(dropped)} "
              f"val {len(self.real_val)}", flush=True)

    def _load_d6(self, d6_dir):
        # Worker A export: manifest.jsonl, files by convention
        # <split>/img/<id>.webp, <split>/alpha/<id>_core.png|_halo.png.
        # Also accepts d6_manifest.json/dataset.json with explicit paths.
        jsonl = d6_dir / "manifest.jsonl"
        if jsonl.exists():
            entries = [json.loads(l) for l in jsonl.read_text().splitlines()
                       if l.strip()]
            for e in entries:
                sp = e.get("split", "train")
                e.setdefault("crop", f"{sp}/img/{e['id']}.webp")
                e.setdefault("core", f"{sp}/alpha/{e['id']}_core.png")
                e.setdefault("halo", f"{sp}/alpha/{e['id']}_halo.png")
                e.setdefault("type", e.get("stratum", "glow"))
                e.setdefault("series", e.get("canvas_source", "?"))
            man_p = jsonl
        else:
            man_p = next((d6_dir / n for n in
                          ("d6_manifest.json", "dataset.json", "manifest.json")
                          if (d6_dir / n).exists()), None)
            assert man_p, f"no D6 manifest in {d6_dir}"
            man = json.loads(man_p.read_text())
            entries = man["entries"] if isinstance(man, dict) else man
        series = sorted({str(e.get("series", "?")) for e in entries})
        bad = [e["id"] for e in entries if is_holdout(e)]
        assert not bad, f"D6 holdout contamination: {bad[:10]}"
        self.manifest["d6"] = {"source": str(man_p), "entries": len(entries),
                               "series": series, "holdout_intersection": []}
        for e in entries:
            rec = {"e": e, "dir": d6_dir, "type": e.get("type", "glow"),
                   "id": e.get("id", "?"), "weight": float(e.get("weight", 1.0))}
            if e.get("split", "train") == "val":
                self.d6_val.append(rec)
                continue
            neg = e.get("type") in ("negative", "hard_negative", "neg")
            (self.d6_neg if neg else self.d6_pos).append(rec)
        print(f"d6: {len(entries)} entries series={series}", flush=True)

    def _real_sample(self, rec, scale_range, photometric_p):
        img, msk = load_pair(rec["crop"], rec["mask"],
                             cache_limit=_PAIR_CACHE_LIMIT)
        if scale_range is not None or photometric_p > 0:
            img, msk = apply_complex_aug(img, msk, self.rng,
                                         scale_range=scale_range,
                                         photometric_p=photometric_p)
        if rec["window"] or img.shape[:2] != (256, 256):
            img, msk = random_window(img, msk, self.rng)
        halo = np.zeros(msk.shape, bool)
        return img, msk, halo, rec["weight"], rec.get("ignore_radius", 0)

    def _d6_sample(self, rec, scale_range, photometric_p):
        img, core, halo = load_d6_entry(rec["dir"], rec["e"])
        if photometric_p > 0 and self.rng.random() < photometric_p:
            img = np.clip(img.astype(np.float32)
                          * self.rng.uniform(0.85, 1.15)
                          + self.rng.uniform(-12, 12), 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        if scale_range is not None:
            sc = self.rng.uniform(scale_range[0], scale_range[1])
            if abs(sc - 1.0) > 0.01:
                nw, nh = max(32, int(w * sc)), max(32, int(h * sc))
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                core = cv2.resize(core.astype(np.uint8), (nw, nh),
                                  interpolation=cv2.INTER_NEAREST) > 0
                halo = cv2.resize(halo.astype(np.uint8), (nw, nh),
                                  interpolation=cv2.INTER_NEAREST) > 0
                halo = halo & ~core
                h, w = img.shape[:2]
        if (h, w) != (256, 256):
            if h < 256 or w < 256:
                img = cv2.copyMakeBorder(img, 0, max(0, 256 - h),
                                         0, max(0, 256 - w), cv2.BORDER_REFLECT)
                core = np.pad(core, ((0, max(0, 256 - h)), (0, max(0, 256 - w))))
                halo = np.pad(halo, ((0, max(0, 256 - h)), (0, max(0, 256 - w))))
                h, w = img.shape[:2]
            y0 = self.rng.randint(0, h - 256); x0 = self.rng.randint(0, w - 256)
            img = img[y0:y0 + 256, x0:x0 + 256]
            core = core[y0:y0 + 256, x0:x0 + 256]
            halo = halo[y0:y0 + 256, x0:x0 + 256]
        return img, core, halo, rec["weight"], 0

    def batch(self, n, scale_range=None, photometric_p=0.0):
        a = self.args
        xs, ys, hs, vs, ws = [], [], [], [], []
        drawn = Counter()
        for _ in range(n):
            pos = self.rng.random() < a.pos_frac
            if a.arm == "real":
                src = "real"
            elif a.arm == "synth":
                src = "d6"
            else:
                src = "d6" if self.rng.random() < 0.5 else "real"
            if pos:
                pool = self.d6_pos if src == "d6" else self.real_pos
                if not pool:
                    pool = self.real_pos or self.d6_pos
                    src = "real" if pool is self.real_pos else "d6"
                rec = self.rng.choice(pool)
                img, msk, halo, w, rad = (self._d6_sample(rec, scale_range, photometric_p)
                                     if src == "d6" else
                                     self._real_sample(rec, scale_range, photometric_p))
                drawn[f"{src}_pos"] += 1
            else:
                pool = self.d6_neg if (src == "d6" and self.d6_neg) else self.real_neg
                src = "d6" if pool is self.d6_neg and self.d6_neg else "real"
                if a.arm == "synth" and not self.d6_neg:
                    pool = self.d6_pos  # no D6 negatives: POS-only fallback
                    src = "d6"
                    rec = self.rng.choice(pool)
                    img, msk, halo, w, rad = self._d6_sample(rec, scale_range, photometric_p)
                    drawn["d6_pos_fallback"] += 1
                    xs.append(self._x(img)); ys.append(self._y(msk))
                    hs.append(self._y(halo)); ws.append(w)
                    vs.append(ignore_band(self._y(msk), rad))
                    continue
                rec = self.rng.choice(pool)
                img, msk, halo, w, rad = (self._d6_sample(rec, scale_range, photometric_p)
                                     if src == "d6" else
                                     self._real_sample(rec, scale_range, photometric_p))
                drawn[f"{src}_neg"] += 1
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1); msk = np.fliplr(msk); halo = np.fliplr(halo)
            xs.append(self._x(img)); ys.append(self._y(msk))
            hs.append(self._y(halo)); ws.append(w)
            vs.append(ignore_band(self._y(msk), rad))
        meta = {"drawn": dict(drawn)}
        return (torch.cat(xs), torch.cat(ys), torch.cat(hs), torch.cat(vs),
                torch.tensor(ws, dtype=torch.float32), meta)

    @staticmethod
    def _x(img):
        return torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                 .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))

    @staticmethod
    def _y(m):
        return torch.from_numpy(np.ascontiguousarray(m[None, None].astype(np.float32)))


@torch.no_grad()
def val_probe(model, samples, kind, n_max=48):
    """Core IoU/recall + FP on val samples. samples: list of (img,core,halo)."""
    model.eval()
    ious, recs, fps, halo_fps = [], [], [], []
    for img, core, halo in samples[:n_max]:
        x = Data._x(img)
        p = model(x).numpy()[0, 0]
        pr = p > 0.35
        if core.any():
            inter = (pr & core).sum(); union = (pr | core).sum()
            ious.append(float(inter / max(union, 1)))
            recs.append(float(inter / core.sum()))
        if halo.any():
            halo_fps.append(float((pr & halo).sum() / halo.sum()))
        bg = ~core & ~halo
        if bg.any():
            fps.append(float((pr & bg).sum() / bg.sum()))
    f = lambda v: round(float(np.mean(v)), 4) if v else None  # noqa: E731
    return {"kind": kind, "core_iou": f(ious), "core_recall": f(recs),
            "fp": f(fps), "halo_fp": f(halo_fps), "n": min(len(samples), n_max)}


def param_groups(model):
    def params_of(names):
        out = []
        for n in names:
            mod = getattr(model, n, None)
            if mod is not None:
                out.extend(mod.parameters())
        return out
    return {"frozen_shallow": params_of(FREEZE_SHALLOW),
            "trunk": params_of(TRUNK_MODULES),
            "tail": params_of(TAIL_MODULES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", required=True, choices=["real", "mix", "synth"])
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--d6", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--trunk-freeze-steps", type=int, default=200)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.5)
    ap.add_argument("--pos-frac", type=float, default=0.70)
    ap.add_argument("--boundary-mult", type=float, default=3.0)
    ap.add_argument("--scale-jitter", default="0.75,1.20")
    ap.add_argument("--photometric-p", type=float, default=0.35)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    args = ap.parse_args()
    scale_range = parse_scale_range(args.scale_jitter)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    model = CTDSeg(d4res=True, e1_gate=False)
    init_report = load_any_onnx(model, args.init)
    print("init:", init_report, "arm:", args.arm, "device:", dev, flush=True)
    model.to(dev)
    groups = param_groups(model)
    for p in groups["frozen_shallow"]:
        p.requires_grad = False
    trunk_frozen = args.trunk_freeze_steps > 0
    if trunk_frozen:
        for p in groups["trunk"]:
            p.requires_grad = False
    model.eval()  # frozen BN, as prior rigs
    opt = torch.optim.AdamW([
        {"params": groups["tail"], "lr": args.lr},
        {"params": groups["trunk"], "lr": args.lr * args.trunk_lr_mult},
        {"params": groups["frozen_shallow"], "lr": args.lr * 0.1},
    ], weight_decay=1e-4)
    warm = max(1, int(args.steps * args.warmup_frac))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm),
              torch.optim.lr_scheduler.CosineAnnealingLR(
                  opt, T_max=max(1, args.steps - warm), eta_min=args.lr_min)],
        milestones=[warm])

    ds = Data(args)
    (out / "train_manifest.json").write_text(json.dumps(ds.manifest, indent=1))
    # fixed val sample sets (learning curves)
    def real_val_samples():
        ss = []
        for rec in ds.real_val[:48]:
            img, msk = load_pair(rec["crop"], rec["mask"])
            if rec["window"] or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, random.Random(7))
            ss.append((img, msk, np.zeros(msk.shape, bool)))
        return ss

    def d6_val_samples():
        ss = []
        for rec in ds.d6_val[:48]:
            img, core, halo = load_d6_entry(rec["dir"], rec["e"])
            h, w = img.shape[:2]
            if (h, w) != (256, 256):
                y0 = max(0, (h - 256) // 2); x0 = max(0, (w - 256) // 2)
                img = cv2.copyMakeBorder(img, 0, max(0, 256 - h),
                                         0, max(0, 256 - w), cv2.BORDER_REFLECT)
                core = np.pad(core, ((0, max(0, 256 - h)), (0, max(0, 256 - w))))
                halo = np.pad(halo, ((0, max(0, 256 - h)), (0, max(0, 256 - w))))
                img = img[y0:y0 + 256, x0:x0 + 256]
                core = core[y0:y0 + 256, x0:x0 + 256]
                halo = halo[y0:y0 + 256, x0:x0 + 256]
            ss.append((img, core, halo))
        return ss

    rv = real_val_samples() if ds.real_val else []
    dv = d6_val_samples() if ds.d6_val else []
    cfg = {"train_args": vars(args), "knobs": KNOBS,
           "halo_bce_mult": HALO_BCE_MULT, "init": str(init_report)}
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()

    def save(step):
        ck = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
              "variant": args.name, "arm": args.arm, "seed": args.seed,
              "step": step, "train_config": cfg}
        torch.save(ck, out / f"{args.name}_step{step}.pt")
        torch.save(ck, out / "checkpoint_latest.pt")
        print("saved", out / f"{args.name}_step{step}.pt", flush=True)

    def probe(step, lf):
        rec = {"step": step}
        if rv:
            rec["val_real"] = val_probe(model, rv, "real")
        if dv:
            rec["val_d6"] = val_probe(model, dv, "d6")
        print("val:", json.dumps(rec), flush=True)
        lf.write(json.dumps(rec) + "\n"); lf.flush()

    with open(log_path, "w") as lf:
        lf.write(json.dumps({"event": "start", "config": cfg}) + "\n"); lf.flush()
        probe(0, lf)
        for step in range(1, args.steps + 1):
            if trunk_frozen and step > args.trunk_freeze_steps:
                for p in groups["trunk"]:
                    p.requires_grad = True
                trunk_frozen = False
                print(f"step {step}: trunk unfrozen", flush=True)
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0; last = None
            for _ in range(args.grad_accum):
                x, y, halo, valid, w, meta = ds.batch(
                    args.batch, scale_range=scale_range,
                    photometric_p=args.photometric_p)
                x, y, halo, valid, w = (x.to(dev), y.to(dev), halo.to(dev),
                                        valid.to(dev), w.to(dev))
                logits = model(x, return_logits=True)
                loss, bce, tv = d6_loss(logits, y, halo, valid, w, KNOBS,
                                        args.boundary_mult)
                (loss / args.grad_accum).backward()
                loss_acc += float(loss.detach()) / args.grad_accum
                last = (logits, y, meta)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step()
            if step % args.log_every == 0 or step == 1:
                with torch.no_grad():
                    p = torch.sigmoid(last[0].float().cpu())
                    ink = last[1].cpu() > 0.5; pr = p > 0.35
                    rec = {"step": step, "loss": round(loss_acc, 4),
                           **last[2], "trunk_frozen": trunk_frozen,
                           "batch_cov": round(float((pr & ink).sum() / ink.sum()), 4) if ink.any() else None,
                           "batch_fp": round(float((pr & ~ink).sum() / (~ink).sum()), 4) if (~ink).any() else None,
                           "elapsed_s": round(time.perf_counter() - t0, 1)}
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if step % args.val_every == 0:
                probe(step, lf)
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    print(f"DONE {args.name} arm={args.arm} steps={args.steps} "
          f"wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
