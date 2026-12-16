#!/usr/bin/env python3
"""D6 distribution audit vs P0 real cases (reference only, never trained on).

Embedding: DINOv2 (torch.hub) if torch importable, else handcrafted
HSV+gradient histogram embedding (documented substitution).
Metrics per stratum: energy distance, RBF-MMD^2, coverage@tau where
tau = 90th pct of real leave-one-out NN distances within stratum.
Also stroke-width / glow-radius / contrast stats, synth vs real.
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

P0 = "/home/hatch/workspace/p0-eval-lock-20261215"

def p0_crop(case, pad=24):
    series = case["series"]
    box = case["box"]
    if series in ("wudang", "ch124"):
        p = os.path.join(P0, "data", series, "slices", case["slice"])
        if not os.path.exists(p):
            return None
        im = Image.open(p).convert("RGB")
        x0 = max(0, box[0] - pad); y0 = max(0, box[1] - pad)
        x1 = min(im.width, box[2] + pad); y1 = min(im.height, box[3] + pad)
        return im.crop((x0, y0, x1, y1))
    if series in ("kunon", "busybody"):
        base = "/home/hatch/workspace/showcase-manga-20261214/chapter" if series == "kunon" \
            else "/home/hatch/workspace/showcase-hayai-20261215/chapter"
        p = os.path.join(base, case["slice"])
        if not os.path.exists(p):
            return None
        im = Image.open(p).convert("RGB")
        x0 = max(0, box[0] - pad); y0 = max(0, box[1] - pad)
        x1 = min(im.width, box[2] + pad); y1 = min(im.height, box[3] + pad)
        return im.crop((x0, y0, x1, y1))
    if series in ("surv", "chc", "cha", "mta", "sm", "synthetic-tone"):
        p = os.path.join(P0, "data/ctd-eval/raw", case["slice"])
        if not os.path.exists(p):
            return None
        im = Image.open(p).convert("RGB")
        pad = 12
        x0 = max(0, box[0] - pad); y0 = max(0, box[1] - pad)
        x1 = min(im.width, box[2] + pad); y1 = min(im.height, box[3] + pad)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return im
        return im.crop((x0, y0, x1, y1))
    return None  # villainous: slices runner-side, skipped (documented)

def handcrafted(im):
    im = im.resize((96, 96))
    a = np.asarray(im).astype(np.float32) / 255.0
    hsv = np.asarray(im.convert("HSV")).astype(np.float32) / 255.0
    feats = []
    for ch, bins in [(0, 18), (1, 8), (2, 8)]:
        hst, _ = np.histogram(hsv[:, :, ch], bins=bins, range=(0, 1))
        feats.append(hst / (hst.sum() + 1e-6))
    g = a.mean(axis=2)
    gx = np.gradient(g, axis=1); gy = np.gradient(g, axis=0)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    for sy in range(2):
        for sx in range(2):
            blk_m = mag[sy * 48:(sy + 1) * 48, sx * 48:(sx + 1) * 48]
            blk_a = ang[sy * 48:(sy + 1) * 48, sx * 48:(sx + 1) * 48]
            hst, _ = np.histogram(blk_a, bins=9, range=(0, 1), weights=blk_m)
            feats.append(hst / (hst.sum() + 1e-6))
    feats.append(np.array([g.mean(), g.std(), mag.mean(), mag.std()]))
    v = np.concatenate(feats)
    return v / (np.linalg.norm(v) + 1e-9)

def dino_embed(imgs):
    import torch
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
    model.eval()
    out = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            batch = []
            for im in imgs[i:i + 32]:
                a = np.asarray(im.resize((224, 224))).astype(np.float32) / 255.0
                batch.append(torch.from_numpy(a).permute(2, 0, 1))
            x = (torch.stack(batch) - mean) / std
            f = model(x).numpy()
            out.append(f)
    F = np.concatenate(out)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)

def energy_dist(X, Y):
    def pd(A, B):
        return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    dxy = pd(X, Y).mean(); dxx = pd(X, X).mean(); dyy = pd(Y, Y).mean()
    return float(2 * dxy - dxx - dyy)

def mmd_rbf(X, Y):
    Z = np.concatenate([X, Y])
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
    med = np.median(d[d > 0]) + 1e-9
    K = np.exp(-(d ** 2) / (2 * med ** 2))
    n, m = len(X), len(Y)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())

def coverage(X, Y):
    # X real, Y synth; tau from real LOO NN 90th pct
    def pd(A, B):
        return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    dxx = pd(X, X); np.fill_diagonal(dxx, 1e9)
    loo = dxx.min(axis=1)
    tau = float(np.percentile(loo, 90)) if len(X) > 2 else float(loo.max())
    dxy = pd(X, Y).min(axis=1)
    return float((dxy <= tau).mean()), tau, float(np.median(dxy))

def stroke_width(mask):
    if mask.sum() < 30:
        return None
    edt = distance_transform_edt(mask)
    vals = edt[mask]
    return float(2 * np.percentile(vals, 85))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p0", default=P0)
    ap.add_argument("--max-synth", type=int, default=400)
    args = ap.parse_args()
    cases = json.load(open(os.path.join(args.p0, "cases.json")))["cases"]
    real = {}
    real_stats = {}
    skipped = 0
    for c in cases:
        im = p0_crop(c)
        if im is None:
            skipped += 1
            continue
        st = c["stratum"]
        real.setdefault(st, []).append(im)
        # stroke width from core GT; glow radius from oracle-core; contrast core vs ring
        stats = real_stats.setdefault(st, {"stroke": [], "glow_r": [], "contrast": []})
        cp = c.get("core_gt_path")
        if cp and os.path.exists(os.path.join(args.p0, cp)):
            core = np.asarray(Image.open(os.path.join(args.p0, cp)).convert("L")) > 127
            sw = stroke_width(core)
            if sw:
                stats["stroke"].append(sw * 320.0 / max(core.shape[0] + 48, 1))
            op = c.get("oracle_mask_path")
            if op and os.path.exists(os.path.join(args.p0, op)):
                ora = np.asarray(Image.open(os.path.join(args.p0, op)).convert("L")) > 127
                halo = ora & ~core
                if halo.sum() > 20 and core.sum() > 20:
                    dist = distance_transform_edt(~core)
                    stats["glow_r"].append(float(np.percentile(dist[halo], 90)) * 320.0 / max(core.shape[0] + 48, 1))
            # contrast: aligned box crop (pad=0), core GT is box-sized
            im0 = p0_crop(c, pad=0)
            if im0 is not None:
                arr = np.asarray(im0.resize((core.shape[1], core.shape[0]))).astype(np.float32)
                ring = binary_dilation(core, iterations=4) & ~core
                if core.sum() > 20 and ring.sum() > 20:
                    stats["contrast"].append(float(abs(arr[core].mean() - arr[ring].mean()) / 255.0))
    print("real strata:", {k: len(v) for k, v in real.items()}, "skipped:", skipped, flush=True)
    man = [json.loads(l) for l in open(os.path.join(args.dataset, "manifest.jsonl"))]
    rng = np.random.default_rng(7)
    synth = {}
    synth_stats = {}
    for st in ["glow", "flat_dialogue", "sfx_nonglow", "screentone", "cursive_overset", "hard_negative"]:
        pool = [m for m in man if m["stratum"] == st]
        sel = pool if len(pool) <= args.max_synth else [pool[i] for i in rng.choice(len(pool), args.max_synth, replace=False)]
        imgs = []
        ss = {"stroke": [], "glow_r": [], "contrast": []}
        for m in sel:
            p = os.path.join(args.dataset, m["split"], "img", m["id"] + ".webp")
            im = Image.open(p).convert("RGB")
            bx = m["box"]
            pad = 24
            crop = im.crop((max(0, bx[0] - pad), max(0, bx[1] - pad), min(320, bx[2] + pad), min(320, bx[3] + pad)))
            imgs.append(crop)
            if st != "hard_negative":
                ac = np.asarray(Image.open(os.path.join(args.dataset, m["split"], "alpha", m["id"] + "_core.png"))) > 127
                sw = stroke_width(ac)
                if sw:
                    ss["stroke"].append(sw * 320.0 / max(m["box"][3] - m["box"][1] + 48, 1))
                if "glow_radius" in m:
                    ss["glow_r"].append(float(m["glow_radius"]) * 320.0 / max(m["box"][3] - m["box"][1] + 48, 1))
                if "contrast" in m:
                    ss["contrast"].append(float(m["contrast"]))
        synth[st] = imgs
        synth_stats[st] = ss
    # embeddings
    emb_name = "handcrafted_hsv_grad"
    try:
        import torch  # noqa
        all_imgs, keys = [], []
        for st, imgs in list(real.items()) + list(synth.items()):
            for im in imgs:
                all_imgs.append(im); keys.append(st)
        F = dino_embed(all_imgs)
        emb_name = "dinov2_vits14"
        emb = {}
        i = 0
        for st, imgs in list(real.items()) + list(synth.items()):
            emb.setdefault(st, []).append(F[i:i + len(imgs)]); i += len(imgs)
        real_e = {k: v[0] for k, v in emb.items() if k in real}
        synth_e = {k: v[-1] for k, v in emb.items() if k in synth}
    except Exception as e:
        print("DINO unavailable, fallback:", e, flush=True)
        real_e = {k: np.stack([handcrafted(im) for im in v]) for k, v in real.items()}
        synth_e = {k: np.stack([handcrafted(im) for im in v]) for k, v in synth.items() if v}
    # stratum mapping: synth cursive_overset has no real counterpart stratum; map to glow+sfx pool note
    report = {"embedding": emb_name, "skipped_real_cases": skipped, "strata": {}}
    for st in ["glow", "flat_dialogue", "sfx_nonglow", "screentone", "hard_negative"]:
        if st not in real_e or st not in synth_e:
            continue
        X, Y = real_e[st], synth_e[st]
        cov, tau, med = coverage(X, Y)
        def summ(v):
            return {"n": len(v), "p10": round(float(np.percentile(v, 10)), 3), "p50": round(float(np.percentile(v, 50)), 3),
                    "p90": round(float(np.percentile(v, 90)), 3)} if v else {"n": 0}
        report["strata"][st] = {
            "n_real": int(len(X)), "n_synth": int(len(Y)),
            "energy_distance": round(energy_dist(X, Y), 4),
            "mmd_rbf": round(mmd_rbf(X, Y), 4),
            "coverage": round(cov, 4), "tau": round(tau, 4), "median_nn_dist": round(med, 4),
            "stroke_width_real": summ(real_stats[st]["stroke"]), "stroke_width_synth": summ(synth_stats[st]["stroke"]),
            "glow_radius_real": summ(real_stats[st]["glow_r"]), "glow_radius_synth": summ(synth_stats[st]["glow_r"]),
            "contrast_real": summ(real_stats[st]["contrast"]), "contrast_synth": summ(synth_stats[st]["contrast"]),
        }
        dxy = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)).min(axis=1)
        report["strata"][st]["uncovered_frac_over_tau"] = [round(float(v), 3) for v in sorted(dxy)[-8:]]
        print(st, report["strata"][st]["coverage"], report["strata"][st]["energy_distance"], flush=True)
    json.dump(report, open(args.out, "w"), indent=1)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
