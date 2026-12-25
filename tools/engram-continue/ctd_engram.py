#!/usr/bin/env python3
"""CTD engram-continue: fit linear + VQ512 residual engram on the full
13-part corpus, select alpha/threshold on an independent dev split
(train parts 11-12, never used for the fit11 model), then evaluate once
on val333 vs base candidate vs DS1214 v2 model, with shuffled controls.

Protocol (fixes DS1214 selection bias, ENGRAM-DS1214.md):
  fit11 : parts 0-10  -> dev grid (parts 11-12 crops) picks arm/alpha/th
  fit13 : parts 0-12  -> same selected config, single val333 eval
  val333 also reports base, DS v2 lin a=1.0 th=0.3 (DS headline),
  fit11@selected, shuffled-VQ controls (3 seeds).
Candidate only. No deploy/promote. Runs on GitHub Actions only.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, cv2, onnxruntime as ort
from scipy.optimize import minimize
from ctd_features import FNAMES, IDX, feats as ctd_feats
from ctd_extract import prob_map

KEY_NAMES = ["p", "lp", "p5", "p15", "pstd", "pmax", "g_g15", "g_border",
             "R_b15", "G_b15", "B_b15", "S", "S_s15", "V_v15", "gstd", "edge",
             "xn", "yn", "dborder", "log_aspect", "log_area", "mean_p", "frac_p02",
             "mean_gray", "fracp_x_meanp"]
KEY_IDX = np.array([IDX[n] for n in KEY_NAMES], np.int64)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def sample_parts(corpus, parts, nsamp_part, seed=0):
    rng = np.random.default_rng(seed)
    Xs, gs = [], []
    for pi in parts:
        z = np.load(os.path.join(corpus, f"part_{pi:03d}.npz"), allow_pickle=True)
        X, gt = z["X"], z["gt"]
        n = len(X)
        p = X[:, IDX["p"]].astype(np.float32)
        amb = np.flatnonzero((p > 0.05) & (p < 0.95))
        k = min(nsamp_part, n)
        iu = rng.choice(n, size=k // 2, replace=False)
        ia = rng.choice(amb, size=min(k - k // 2, len(amb)), replace=False) if len(amb) else np.array([], np.int64)
        idx = np.concatenate([iu, ia])
        Xs.append(X[idx].astype(np.float32)); gs.append(gt[idx])
    return np.concatenate(Xs), np.concatenate(gs)


def assign_chunked(X, cen, chunk=16384):
    c2 = (cen ** 2).sum(1)
    lab = np.empty(len(X), np.int64); mind = np.empty(len(X), np.float32)
    for st in range(0, len(X), chunk):
        q = X[st:st + chunk]
        d = (q ** 2).sum(1)[:, None] - 2 * (q @ cen.T) + c2[None, :]
        lab[st:st + chunk] = d.argmin(1)
        mind[st:st + chunk] = np.maximum(d.min(1), 0)
    return lab, mind


def kmeans(X, K, iters=20, seed=0, subsample=200000):
    rng = np.random.default_rng(seed)
    if len(X) > subsample:
        X = X[rng.choice(len(X), size=subsample, replace=False)]
    n = len(X)
    cen = np.empty((K, X.shape[1]), np.float32)
    cen[0] = X[rng.integers(n)]
    d2 = ((X - cen[0]) ** 2).sum(1)
    for k in range(1, K):
        idx = rng.choice(n, p=d2 / max(d2.sum(), 1e-9))
        cen[k] = X[idx]
        d2 = np.minimum(d2, ((X - cen[k]) ** 2).sum(1))
    for it in range(iters):
        lab, _ = assign_chunked(X, cen)
        cnt = np.bincount(lab, minlength=K).astype(np.float32)
        new = np.zeros_like(cen)
        for dim in range(X.shape[1]):
            new[:, dim] = np.bincount(lab, weights=X[:, dim], minlength=K) / np.maximum(cnt, 1)
        empty = cnt == 0
        if empty.any():
            new[empty] = X[rng.choice(n, size=int(empty.sum()), replace=False)]
        shift = np.abs(new - cen).max(); cen = new
        log(f"  kmeans iter {it} shift {shift:.4f} dead {(cnt<5).sum()}/{K}")
        if shift < 1e-4:
            break
    return cen


def fit_model(X, g, K=512):
    p = np.clip(X[:, IDX["p"]], 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p)).astype(np.float32)
    Xk = X[:, KEY_IDX]
    mu = Xk.mean(0); sd = Xk.std(0) + 1e-6
    Xn = ((Xk - mu) / sd).astype(np.float32)
    Xd = np.concatenate([Xn, np.ones((len(Xn), 1), np.float32)], 1)
    gf = g.astype(np.float32)
    def fg(w):
        t = z + Xd @ w
        l = (gf * np.logaddexp(0, -t) + (1 - gf) * np.logaddexp(0, t)).mean() + 1e-4 * (w @ w)
        s = 1 / (1 + np.exp(-np.clip(t, -30, 30)))
        dz = (s - gf) / len(gf)
        return l, Xd.T @ dz + 2e-4 * w
    res = minimize(fg, np.zeros(Xd.shape[1], np.float32), jac=True,
                   method="L-BFGS-B", options={"maxiter": 150})
    wlin = res.x.astype(np.float32)
    log("linear fit loss", float(res.fun), "nit", res.nit)
    cen = kmeans(Xn, K, iters=20, seed=0)
    lab, mind = assign_chunked(Xn, cen)
    n = np.bincount(lab, minlength=K).astype(np.float32)
    sg = np.bincount(lab, weights=gf, minlength=K)
    sz = np.bincount(lab, weights=z, minlength=K)
    rate = (sg + 2.0) / (n + 4.0)
    v = np.log(rate / (1 - rate)) - sz / np.maximum(n, 1)
    v = np.clip(v, -4.0, 4.0) * (n / (n + 20.0))
    v[n < 5] = 0.0
    log(f"VQ K={K} active {(n>=5).sum()}/{K} used {(n>0).sum()}/{K} "
        f"val_std {v.std():.3f} val_mean_abs {np.abs(v).mean():.3f}")
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), wlin=wlin,
                key_idx=KEY_IDX, key_names=np.array(KEY_NAMES),
                cen_512=cen.astype(np.float32), val_512=v.astype(np.float32),
                cnt_512=n.astype(np.int64),
                sig_512=np.array([float(np.median(np.sqrt(mind)))], np.float32))


def delta_lin(F, model):
    Q = (F[..., model["key_idx"]] - model["mu"]) / model["sd"]
    return np.tensordot(Q, model["wlin"][:-1], axes=([-1], [0])) + model["wlin"][-1]


def delta_vq(F, model, values=None, topk=2, tau=0.5):
    cen = model["cen_512"]; v = model["val_512"] if values is None else values
    Q = ((F[..., model["key_idx"]] - model["mu"]) / model["sd"]).astype(np.float32)
    h, w, d = Q.shape
    Qf = Q.reshape(-1, d)
    out = np.empty(len(Qf), np.float32)
    c2 = (cen ** 2).sum(1)
    for st in range(0, len(Qf), 16384):
        q = Qf[st:st + 16384]
        dd = (q ** 2).sum(1)[:, None] - 2 * (q @ cen.T) + c2[None, :]
        if topk == 1:
            out[st:st + 16384] = v[dd.argmin(1)]
        else:
            idx = np.argpartition(dd, topk, axis=1)[:, :topk]
            di = np.take_along_axis(dd, idx, 1)
            ww = np.exp(-di / (2 * tau ** 2))
            ww = ww / np.maximum(ww.sum(1, keepdims=True), 1e-9)
            out[st:st + 16384] = (ww * v[idx]).sum(1)
    return out.reshape(h, w)


def summarize(s):
    prec = s["tp"] / max(s["tp"] + s["fp"], 1); rec = s["tp"] / max(s["tp"] + s["fn"], 1)
    return dict(micro_f1=round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                micro_iou=round(s["tp"] / max(s["tp"] + s["fp"] + s["fn"], 1), 4),
                precision=round(prec, 4), recall=round(rec, 4),
                ghost=round(s["ghost"] / max(s["tp"] + s["fp"], 1), 4),
                macro_f1=round(float(np.mean(s["f1s"])), 4),
                tp=s["tp"], fp=s["fp"], fn=s["fn"])


def eval_entries(entries, data, sess, delta_fns, alphas, ths, label):
    """delta_fns: {arm_name: fn(F)->delta map}. Returns {arm:{alpha:{th:stats}}}
    plus base. Comparison z+alpha*delta > logit(th), no sigmoid needed."""
    stats = {a: {al: {th: dict(tp=0, fp=0, fn=0, ghost=0, f1s=[]) for th in ths}
                 for al in alphas} for a in delta_fns}
    base = {th: dict(tp=0, fp=0, fn=0, ghost=0, f1s=[]) for th in ths}
    tlog = {th: float(np.log(th / (1 - th))) for th in ths}
    for i, e in enumerate(entries):
        im = cv2.imread(os.path.join(data, e["crop"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(os.path.join(data, e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        p = prob_map(sess, im)
        F = ctd_feats(im, p)
        pc = np.clip(p, 1e-4, 1 - 1e-4)
        z = np.log(pc / (1 - pc))
        near = cv2.dilate(gt.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        def accum(s, pr):
            a = int((pr & gt).sum()); b = int((pr & ~gt).sum()); c = int((~pr & gt).sum())
            s["tp"] += a; s["fp"] += b; s["fn"] += c
            s["ghost"] += int((pr & ~near).sum())
            s["f1s"].append(2 * a / max(2 * a + b + c, 1))
        for th in ths:
            accum(base[th], z > tlog[th])
        for arm, fn in delta_fns.items():
            d = fn(F)
            for al in alphas:
                zz = z + al * d
                for th in ths:
                    accum(stats[arm][al][th], zz > tlog[th])
        if (i + 1) % 100 == 0:
            log(f"eval {label} {i+1}/{len(entries)}")
    out = {"n": len(entries),
           "base": {str(th): summarize(base[th]) for th in ths}, "arms": {}}
    for arm in delta_fns:
        out["arms"][arm] = {str(al): {str(th): summarize(stats[arm][al][th]) for th in ths}
                            for al in alphas}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--corpus", required=True, help="extract output dir with part_*.npz")
    ap.add_argument("--ds-model", required=True, help="ctd_engram_v2_model.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(args.data, "dataset.json")))
    train = [e for e in man["entries"] if e["split"] == "train"]
    val = [e for e in man["entries"] if e["split"] == "val"]
    nparts = (len(train) + args.chunk - 1) // args.chunk
    dev_parts = [nparts - 2, nparts - 1]
    fit_parts = list(range(nparts - 2))
    dev_entries = train[dev_parts[0] * args.chunk:]
    log(f"train {len(train)} val {len(val)} parts {nparts} fit_parts {fit_parts} "
        f"dev_parts {dev_parts} dev_crops {len(dev_entries)}")
    assert nparts == 13, f"expected 13 parts, got {nparts}"

    log("fit11 sampling")
    X, g = sample_parts(args.corpus, fit_parts, 45000)
    log("fit11 samples", X.shape, "pos", float(g.mean()))
    m11 = fit_model(X, g); del X, g
    np.savez_compressed(os.path.join(args.out, "ctd_engram_fit11.npz"), **m11)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, opts, providers=["CPUExecutionProvider"])
    alphas = [0.25, 0.5, 0.75, 1.0, 1.25]
    ths = [0.25, 0.3, 0.35, 0.4]
    arms11 = {
        "lin": lambda F: delta_lin(F, m11),
        "vq_hard": lambda F: delta_vq(F, m11, topk=1),
        "vq_top2": lambda F: delta_vq(F, m11, topk=2),
        "lin_plus_vq": lambda F: 0.5 * delta_lin(F, m11) + 0.5 * delta_vq(F, m11, topk=2),
    }
    dev = eval_entries(dev_entries, args.data, sess, arms11, alphas, ths, "dev")
    log("dev base", dev["base"])
    best = None
    for arm in arms11:
        for al in alphas:
            for th in ths:
                s = dev["arms"][arm][str(al)][str(th)]
                key = (s["micro_f1"], -s["ghost"], s["macro_f1"])
                if best is None or key > best[0]:
                    best = (key, arm, al, th, s)
    _, sel_arm, sel_alpha, sel_th, sel_dev = best
    log(f"SELECTED on dev: arm={sel_arm} alpha={sel_alpha} th={sel_th} dev={sel_dev}")

    log("fit13 sampling (all 13 parts)")
    X, g = sample_parts(args.corpus, list(range(nparts)), 40000)
    log("fit13 samples", X.shape, "pos", float(g.mean()))
    m13 = fit_model(X, g); del X, g
    np.savez_compressed(os.path.join(args.out, "ctd_engram_fit13.npz"), **m13)

    ds = dict(np.load(args.ds_model, allow_pickle=True))
    rng = np.random.default_rng(7)
    shuf_vals = [m13["val_512"][rng.permutation(len(m13["val_512"]))] for _ in range(3)]
    def arm_fn(model, arm):
        if arm == "lin": return lambda F: delta_lin(F, model)
        if arm == "vq_hard": return lambda F: delta_vq(F, model, topk=1)
        if arm == "vq_top2": return lambda F: delta_vq(F, model, topk=2)
        return lambda F: 0.5 * delta_lin(F, model) + 0.5 * delta_vq(F, model, topk=2)
    val_arms = {
        "fit11_selected_arm": arm_fn(m11, sel_arm),
        "fit13_selected_arm": arm_fn(m13, sel_arm),
        "fit13_lin": lambda F: delta_lin(F, m13),
        "fit13_vq_top2": lambda F: delta_vq(F, m13, topk=2),
        "ds_v2_lin": lambda F: delta_lin(F, ds),
        "ds_v2_vq_top2": lambda F: delta_vq(F, ds, topk=2),
    }
    for i, sv in enumerate(shuf_vals):
        val_arms[f"fit13_vq_shuffled{i}"] = (lambda sv=sv: lambda F: delta_vq(F, m13, values=sv, topk=2))()
    val_res = eval_entries(val, args.data, sess, val_arms, alphas, ths, "val333")
    log("val base", val_res["base"])

    def at(arm, al, th): return val_res["arms"][arm][str(al)][str(th)]
    headline = {
        "base_th0.3": val_res["base"]["0.3"],
        "ds_v2_lin_a1.0_th0.3": at("ds_v2_lin", 1.0, 0.3),
        "fit11_selected": at("fit11_selected_arm", sel_alpha, sel_th),
        "fit13_selected": at("fit13_selected_arm", sel_alpha, sel_th),
        "fit13_lin_a1.0_th0.3": at("fit13_lin", 1.0, 0.3),
        "fit13_vq_top2_a0.5_th0.3": at("fit13_vq_top2", 0.5, 0.3),
        "shuffled_vq_a0.5_th0.3": [at(f"fit13_vq_shuffled{i}", 0.5, 0.3) for i in range(3)],
    }
    res = {"protocol": "fit11 parts0-10, dev parts11-12 select arm/alpha/th, "
                       "fit13 all parts, single val333 eval; candidate only, no deploy",
           "n_train": len(train), "n_val": len(val), "n_parts": nparts,
           "fit_parts": fit_parts, "dev_parts": dev_parts, "dev_crops": len(dev_entries),
           "selected": {"arm": sel_arm, "alpha": sel_alpha, "th": sel_th, "dev": sel_dev},
           "dev": dev, "val333": val_res, "headline": headline,
           "ds_reference": {"base_micro_f1_th0.3": 0.7165, "base_ghost_th0.3": 0.1877,
                            "ds_v2_lin_a1_th0.3_micro_f1": 0.7353, "ds_v2_lin_a1_th0.3_ghost": 0.1483}}
    json.dump(res, open(os.path.join(args.out, "ctd_engram_continue.json"), "w"), indent=1)
    lines = ["# CTD engram-continue (GitHub runner)", "",
             f"Selected on dev (parts 11-12, {len(dev_entries)} crops): "
             f"arm={sel_arm} alpha={sel_alpha} th={sel_th} dev microF1={sel_dev['micro_f1']} ghost={sel_dev['ghost']}",
             "", "| arm (val333) | microF1 | ghost | macroF1 | prec | rec |",
             "|---|---|---|---|---|---|"]
    for k, s in headline.items():
        if isinstance(s, list):
            for i, ss in enumerate(s):
                lines.append(f"| {k}[{i}] | {ss['micro_f1']} | {ss['ghost']} | {ss['macro_f1']} | {ss['precision']} | {ss['recall']} |")
        else:
            lines.append(f"| {k} | {s['micro_f1']} | {s['ghost']} | {s['macro_f1']} | {s['precision']} | {s['recall']} |")
    open(os.path.join(args.out, "ctd_summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
