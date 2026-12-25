#!/usr/bin/env python3
"""Fine-tune MI-GAN-512 (Places2, MIT weights) on the D6 manga clean
pairs -- the SAME dataset, mask variants and sampling strata as the
LaMa-D6 probe (tools/lama-d6), so the embedded P0 gate compares
MI-GAN vs the LaMa winner + DM10G control on equal footing.

Candidate only: exports a dynamic-contract ONNX (image/mask -> inpainted)
that the app Inpainter and tools/lama-d6/eval_p0.py consume unchanged.
No deploy.

Loss (no discriminator; regression fine-tune like the LaMa probe):
  hole L1 (w=6) + valid L1 (w=1) + ink-residual L1 in dilate(mask,16)
  (w=2, same as LaMa-D6) + gradient L1 (w=1) + mid-band FFT magnitude
  (w=0.25, stage2 recipe) + local-variance collapse (w=0.5).
Counterfactual consistency (partial-mask second forward, p=0.6 on
full/dm10g draws, w=0.5) mirrors LaMa-D6.

Also exports the zero-shot pretrained model (migan-base-opset18.onnx)
so the eval can separate "MI-GAN as-is" from "MI-GAN fine-tuned".
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
STRATUM_W = {"glow": 0.70, "screentone": 0.12, "flat_dialogue": 0.10,
             "sfx_nonglow": 0.08}


def log(*a):
    print(f"[migan {time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------
# D6 pairs (same geometry/mask variants as tools/lama-d6/train_lama_d6.py)
# --------------------------------------------------------------------------
class D6Pairs:
    def __init__(self, data_dir, cache_mb=512):
        man = None
        for dp, _d, fs in os.walk(data_dir):
            if "manifest.jsonl" in fs:
                man = os.path.join(dp, "manifest.jsonl")
                break
        assert man, f"manifest.jsonl not found under {data_dir}"
        self.base = os.path.dirname(man)
        rows = [json.loads(l) for l in open(man) if l.strip()]
        self.train = [r for r in rows if r.get("split", "train") == "train"]
        self.val = [r for r in rows if r.get("split") == "val"]
        self.by_stratum = {}
        for r in self.train:
            self.by_stratum.setdefault(r["stratum"], []).append(r)
        strata = [s for s in STRATUM_W if s in self.by_stratum]
        w = np.array([STRATUM_W[s] for s in strata], dtype=np.float64)
        self.strata, self.strata_p = strata, w / w.sum()
        self.cache_limit = max(0, int(cache_mb)) * 1024 * 1024
        self._cache, self._cache_bytes = {}, 0
        log(f"d6 pairs train={len(self.train)} val={len(self.val)} "
            f"strata={ {s: len(v) for s, v in self.by_stratum.items()} }")

    def _load(self, row):
        from PIL import Image
        key = row["id"]
        if key in self._cache:
            v = self._cache.pop(key)
            self._cache[key] = v
            return v
        s, i = row["split"], row["id"]
        I = np.asarray(Image.open(os.path.join(
            self.base, s, "img", i + ".webp")).convert("RGB"),
            dtype=np.float32) / 255.0
        B = np.asarray(Image.open(os.path.join(
            self.base, s, "plate", i + ".jpg")).convert("RGB"),
            dtype=np.float32) / 255.0
        ac = np.asarray(Image.open(os.path.join(
            self.base, s, "alpha", i + "_core.png")).convert("L"),
            dtype=np.float32) / 255.0
        ah = np.asarray(Image.open(os.path.join(
            self.base, s, "alpha", i + "_halo.png")).convert("L"),
            dtype=np.float32) / 255.0
        v = (I, B, ac, ah)
        if self.cache_limit > 0:
            sz = sum(x.nbytes for x in v)
            while self._cache and self._cache_bytes + sz > self.cache_limit:
                og = self._cache.pop(next(iter(self._cache)))
                self._cache_bytes -= sum(x.nbytes for x in og)
            if sz <= self.cache_limit:
                self._cache[key] = v
                self._cache_bytes += sz
        return v

    @staticmethod
    def _dilate(mask, it):
        m = mask.copy()
        for _ in range(it):
            p = np.pad(m, 1, mode="constant")
            m = np.maximum.reduce([p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                                   p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                                   p[2:, :-2], p[2:, 1:-1], p[2:, 2:]])
        return m

    def _canvas(self, row, rng, size=512):
        from PIL import Image
        I, B, ac, ah = self._load(row)
        s = float(rng.uniform(1.0, 1.6))
        h, w = ac.shape
        nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
        if (nh, nw) != (h, w):
            def rs(a, mode):
                return np.asarray(Image.fromarray(
                    (a * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                    dtype=np.float32) / 255.0
            I, B, ac, ah = rs(I, 0), rs(B, 0), rs(ac, 0), rs(ah, 0)
        ph, pw = size - nh, size - nw
        if ph < 0 or pw < 0:
            y0, x0 = max(0, -ph // 2), max(0, -pw // 2)
            I, B = I[y0:y0 + size, x0:x0 + size], B[y0:y0 + size, x0:x0 + size]
            ac, ah = ac[y0:y0 + size, x0:x0 + size], ah[y0:y0 + size, x0:x0 + size]
            ph, pw = 0, 0
        top = int(rng.integers(0, ph + 1)) if ph else 0
        left = int(rng.integers(0, pw + 1)) if pw else 0
        I = np.pad(I, ((top, ph - top), (left, pw - left), (0, 0)), mode="edge")
        B = np.pad(B, ((top, ph - top), (left, pw - left), (0, 0)), mode="edge")
        ac = np.pad(ac, ((top, ph - top), (left, pw - left)), mode="constant")
        ah = np.pad(ah, ((top, ph - top), (left, pw - left)), mode="constant")
        if rng.random() < 0.5:
            I, B, ac, ah = (I[:, ::-1].copy(), B[:, ::-1].copy(),
                            ac[:, ::-1].copy(), ah[:, ::-1].copy())
        a = ac + (1.0 - ac) * ah
        return I, B, (a > 0.02).astype(np.float32), (ac > 0.5).astype(np.float32)

    def sample(self, step, seed):
        rng = np.random.default_rng(seed * 7919 + step * 31 + 7)
        stratum = self.strata[int(rng.choice(len(self.strata), p=self.strata_p))]
        pool = self.by_stratum[stratum]
        row = pool[int(rng.integers(0, len(pool)))]
        I, B, full, core = self._canvas(row, rng)
        u = rng.random()
        if u < 0.40:
            mask, variant = self._dilate(full, int(rng.integers(0, 7))), "full"
        elif u < 0.65:
            mask, variant = self._dilate(full, 10), "dm10g"
        else:
            mask, variant = self._dilate(core, int(rng.integers(0, 3))), "partial"
        if mask.sum() < 50:
            mask, variant = self._dilate(full, 4), "full_fb"
        return {"stratum": stratum, "variant": variant, "id": row["id"],
                "I": np.ascontiguousarray(I), "B": np.ascontiguousarray(B),
                "mask": np.ascontiguousarray(mask), "full": full, "core": core}

    def val_sample(self, idx):
        row = self.val[idx % len(self.val)]
        rng = np.random.default_rng(4242 + idx)
        I, B, full, core = self._canvas(row, rng)
        return row, np.ascontiguousarray(I), np.ascontiguousarray(B), \
            self._dilate(full, 10), full


# --------------------------------------------------------------------------
# Loss pieces
# --------------------------------------------------------------------------
def _t(arr):
    import torch
    return torch.from_numpy(np.ascontiguousarray(arr))


def forward01(wrapper, I_t, mask_t):
    """I_t/mask_t: [1,3,H,W] 0..1 / [1,1,H,W] 1=hole -> out 0..1."""
    return wrapper(I_t, mask_t)


def losses(out, B_t, I_t, mask_t):
    import torch
    import torch.nn.functional as Fn
    hole = mask_t
    valid = 1.0 - hole
    diff = (out - B_t).abs()
    l_hole = (diff * hole).sum() / (hole.sum() * 3).clamp(min=1.0)
    l_valid = (diff * valid).sum() / (valid.sum() * 3).clamp(min=1.0)
    # ink-residual in dilate(mask,16), same as LaMa-D6
    band = Fn.max_pool2d(mask_t, kernel_size=33, stride=1, padding=16)
    ink_w = ((I_t - B_t).abs().amax(dim=1, keepdim=True) * 4.0).clamp(0, 1) * band
    l_res = ((diff.mean(dim=1, keepdim=True)) * ink_w).sum() / ink_w.sum().clamp(min=1.0)
    # gradient L1
    gx = (out[:, :, :, 1:] - out[:, :, :, :-1]).abs()
    gx_b = (B_t[:, :, :, 1:] - B_t[:, :, :, :-1]).abs()
    gy = (out[:, :, 1:, :] - out[:, :, :-1, :]).abs()
    gy_b = (B_t[:, :, 1:, :] - B_t[:, :, :-1, :]).abs()
    l_grad = (gx - gx_b).abs().mean() + (gy - gy_b).abs().mean()
    # mid-band FFT magnitude on hole bbox (stage2 recipe, w applied outside)
    lo = out.mean(dim=1, keepdim=True)
    lg = B_t.mean(dim=1, keepdim=True)
    ys, xs = torch.where(mask_t[0, 0] > 0.5)
    l_mid = torch.zeros((), dtype=out.dtype)
    if len(ys) > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        # pad bbox by 16 for context, clamp to canvas
        y0, x0 = max(0, y0 - 16), max(0, x0 - 16)
        y1, x1 = min(512, y1 + 16), min(512, x1 + 16)
        co, cg = lo[0, 0, y0:y1, x0:x1], lg[0, 0, y0:y1, x0:x1]
        if min(co.shape) >= 16 and float(cg.detach().std()) >= 0.01:
            # eps inside sqrt: |z| gradient is NaN at z=0 (smoke NaN)
            fo = torch.fft.rfft2(co - co.mean())
            fg = torch.fft.rfft2(cg - cg.mean())
            m_out = torch.sqrt(fo.real ** 2 + fo.imag ** 2 + 1e-6)
            m_gt = torch.sqrt(fg.real ** 2 + fg.imag ** 2 + 1e-6)
            h, wf = m_gt.shape
            fy = torch.fft.fftfreq(h, dtype=out.dtype)[:, None] * 2.0
            fx = torch.fft.rfftfreq(cg.shape[1], dtype=out.dtype)[None, :] * 2.0
            r = torch.sqrt(fy * fy + fx * fx)
            bandf = ((r >= 0.22) & (r < 0.62)).to(out.dtype)
            if float(bandf.sum()) >= 1.0:
                denom = (m_gt * bandf).sum() + bandf.sum() / 255.0
                l_mid = ((m_out - m_gt).abs() * bandf).sum().div(denom).clamp(max=5.0)
    # local variance collapse (stage2 recipe)
    k = 7
    mo = Fn.avg_pool2d(lo, k, stride=1, padding=k // 2)
    mg = Fn.avg_pool2d(lg, k, stride=1, padding=k // 2)
    vo = Fn.avg_pool2d(lo * lo, k, stride=1, padding=k // 2) - mo * mo
    vg = Fn.avg_pool2d(lg * lg, k, stride=1, padding=k // 2) - mg * mg
    # eps inside sqrt: sqrt'(0)=inf -> NaN grads on flat regions
    so = torch.sqrt(vo.clamp(min=0) + 1e-6)
    sg = torch.sqrt(vg.clamp(min=0) + 1e-6)
    wgt = ((sg > 0.015).to(out.dtype)) * band
    l_var = ((so - sg).abs() * wgt).sum() / wgt.sum().clamp(min=1.0)
    total = 6.0 * l_hole + 1.0 * l_valid + 2.0 * l_res + 1.0 * l_grad \
        + 0.25 * l_mid + 0.5 * l_var
    parts = {"hole": float(l_hole.detach()), "valid": float(l_valid.detach()),
             "res": float(l_res.detach()), "grad": float(l_grad.detach()),
             "mid": float(l_mid.detach()), "var": float(l_var.detach())}
    return total, parts


def val_metrics(wrapper, data, n=24):
    import torch
    wrapper.eval()
    maes, ratios = [], []
    with torch.inference_mode():
        for i in range(n):
            _row, I, B, mask, full = data.val_sample(i)
            I_t = _t(I.transpose(2, 0, 1)[None])
            B_t = _t(B.transpose(2, 0, 1)[None])
            m_t = _t(mask[None, None])
            out = forward01(wrapper, I_t, m_t)
            ink = (np.abs(I - B).max(axis=2) > 0.05) & (full > 0.5)
            if ink.sum() < 20:
                continue
            d_out = np.abs(out[0].numpy().transpose(1, 2, 0) - B).max(axis=2)
            d_in = np.abs(I - B).max(axis=2)
            maes.append(float(d_out[ink].mean()) * 255.0)
            ratios.append(float(d_out[ink].sum() / max(d_in[ink].sum(), 1e-6)))
    wrapper.train()
    return {"val_n": len(maes),
            "val_ink_mae255": round(float(np.mean(maes)), 2) if maes else None,
            "val_resid_ratio": round(float(np.mean(ratios)), 4) if ratios else None}


def export_onnx(wrapper, path):
    import torch
    wrapper.eval()
    dummy_img = torch.rand(1, 3, 512, 512)
    dummy_mask = (torch.rand(1, 1, 512, 512) > 0.7).float()
    torch.onnx.export(
        wrapper, (dummy_img, dummy_mask), path,
        input_names=["image", "mask"], output_names=["inpainted"],
        dynamic_axes={"image": {2: "height", 3: "width"},
                      "mask": {2: "height", 3: "width"},
                      "inpainted": {2: "height", 3: "width"}},
        opset_version=18, do_constant_folding=True)
    # parity + dynamic-shape checks
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    checks = {}
    with torch.inference_mode():
        for (h, w) in [(512, 512), (384, 256), (320, 240), (128, 640)]:
            img = torch.rand(1, 3, h, w)
            m = (torch.rand(1, 1, h, w) > 0.7).float()
            ref = wrapper(img, m).numpy()
            got = sess.run(["inpainted"],
                           {"image": img.numpy(), "mask": m.numpy()})[0]
            assert got.shape == ref.shape, (h, w, got.shape, ref.shape)
            checks[f"{h}x{w}"] = float(np.abs(got - ref).max())
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    info = {"onnx": os.path.basename(path),
            "onnx_mb": round(os.path.getsize(path) / 1e6, 2),
            "onnx_md5": md5, "parity_maxdiff": checks}
    log(f"exported {info}")
    assert max(checks.values()) < 1e-4, f"ONNX parity fail {checks}"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True,
                    help="migan_512_places2.pt (MIT pretrained)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-base-only", action="store_true",
                    help="export zero-shot pretrained ONNX and exit")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    from model import Generator, MiganLamaContract, load_pretrained

    os.makedirs(args.out, exist_ok=True)
    gen = Generator(resolution=512)
    info = load_pretrained(gen, args.weights)
    log(f"pretrained loaded: params={info['params']} "
        f"missing={info['missing']} unexpected={info['unexpected']}")
    wrapper = MiganLamaContract(gen)

    if args.export_base_only:
        meta = {"kind": "migan-base-zeroshot", "load": info,
                **export_onnx(wrapper, os.path.join(
                    args.out, "migan-base-opset18.onnx"))}
        json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
        return 0

    data = D6Pairs(args.data_dir)
    base_val = val_metrics(wrapper, data)
    log(f"val before: {base_val}")

    opt = torch.optim.AdamW(gen.parameters(), lr=args.lr,
                            betas=(0.9, 0.999), weight_decay=0.0)
    warmup = 50

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    gen.train()
    t0 = time.time()
    hist = []
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        s = data.sample(step, args.seed)
        I_t = _t(s["I"].transpose(2, 0, 1)[None])
        B_t = _t(s["B"].transpose(2, 0, 1)[None])
        m_t = _t(s["mask"][None, None])
        out = forward01(wrapper, I_t, m_t)
        loss, parts = losses(out, B_t, I_t, m_t)
        # counterfactual consistency, mirrors LaMa-D6
        rng = np.random.default_rng(args.seed * 104729 + step)
        if s["variant"] in ("full", "dm10g") and rng.random() < 0.6:
            core_mask = D6Pairs._dilate(s["core"], int(rng.integers(0, 3)))
            if core_mask.sum() >= 50:
                out_cf = forward01(wrapper, I_t, _t(core_mask[None, None]))
                band = torch.nn.functional.max_pool2d(
                    _t(s["full"][None, None]), 13, stride=1, padding=6)
                l_cf = ((out_cf - out.detach()).abs().mean(dim=1, keepdim=True)
                        * band).sum() / band.sum().clamp(min=1.0)
                loss = loss + 0.5 * l_cf
                parts["cf"] = float(l_cf.detach())
        assert torch.isfinite(loss), f"non-finite loss at step {step}: {parts}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        assert torch.isfinite(gnorm), f"non-finite grad norm at step {step}"
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            rec = {"step": step, "loss": round(float(loss.detach()), 4),
                   "lr": lr_at(step), "stratum": s["stratum"],
                   "variant": s["variant"],
                   "elapsed_s": round(time.time() - t0, 1), **parts}
            hist.append(rec)
            log(f"step {step}/{args.steps} loss={rec['loss']} "
                f"hole={parts['hole']:.4f} res={parts['res']:.4f} "
                f"mid={parts['mid']:.3f} {s['stratum']}/{s['variant']} "
                f"{rec['elapsed_s']}s")
        if (step + 1) % 500 == 0:
            vm = val_metrics(wrapper, data)
            log(f"val @ {step + 1}: {vm}")
            torch.save(gen.state_dict(),
                       os.path.join(args.out, "checkpoint_latest.pt"))

    final_val = val_metrics(wrapper, data)
    log(f"val after: {final_val} (before {base_val})")
    torch.save(gen.state_dict(), os.path.join(args.out, "checkpoint_latest.pt"))
    meta = {"kind": "migan-finetune", "seed": args.seed, "steps": args.steps,
            "lr": args.lr, "load": info, "val_before": base_val,
            "val_after": final_val, "hist_tail": hist[-5:],
            "train_wall_s": round(time.time() - t0, 1),
            **export_onnx(wrapper, os.path.join(
                args.out, f"migan-s{args.seed}-opset18.onnx"))}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    log(f"DONE {json.dumps({k: meta[k] for k in ('seed','steps','val_before','val_after','onnx_mb','train_wall_s')})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
