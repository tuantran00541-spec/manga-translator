#!/usr/bin/env python3
"""CTD engram round 2: train tiếp từ fit13 (val333 microF1 0.7405, ghost 0.160,
run 51800789703). Candidate only, GitHub Actions only, no deploy/promote.

Round-1 engram = 0.5*linear + 0.5*VQ512 (heuristic values), alpha 1.25, th 0.3.
Round 2 arms (all residual-logit deltas on the frozen CTD candidate):
  ref512      round-1 recipe refit (control / reproduction)
  joint1024   VQ K=1024, linear weights + VQ values JOINTLY optimized
              (logistic loss, hard assignment in train, top2 soft in eval)
  joint2048   same, K=2048
  mlp         nonlinear MLP residual (25->64 tanh->1), 3-seed ensemble
  mlp_joint   0.5*mlp_ens + 0.5*joint1024
  stack       second-stage MLP on residual of ref512 delta
              (input = key feats + [delta_ref, |delta_ref|]);
              final also stacked literally on the downloaded round-1
              fit13 model (prev_fit13_stack) = train tiếp từ fit13.
Protocol (same as round 1, fixes selection bias):
  fit11 parts 0-10 -> dev parts 11-12 (748 crops) selects arm/alpha/th
  fit13 parts 0-12 -> same selected config, single val333 eval
  val333 also: base, prev fit13 @a1.25/th0.3 (0.7405 ref), ref512 refit,
  every arm @its dev-best alpha/th, shuffled-VQ control (joint1024 values).
Pre-registered gate: PASS iff selected val microF1 >= 0.7455 (fit13 +0.005)
AND ghost <= 0.160. Else no-improve vs fit13. Candidate only either way.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, cv2, onnxruntime as ort
from scipy.optimize import minimize
from ctd_features import IDX, feats as ctd_feats
from ctd_extract import prob_map
from ctd_engram import (KEY_IDX, sample_parts, fit_model, delta_lin, delta_vq,
                        eval_entries, assign_chunked, log)

ALPHAS = [0.75, 1.0, 1.25, 1.5]
THS = [0.25, 0.3, 0.35]
SCALE = 1.25  # round-1 selected alpha; joint/stack train at this scale


def znorm(X, model):
    return np.clip(((X[:, KEY_IDX] - model["mu"]) / model["sd"]).astype(np.float32), -6, 6)


def logit_p(X):
    p = np.clip(X[:, IDX["p"]], 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).astype(np.float32)


def vq_delta_pixels(Xn, cen, v, topk=2, tau=0.5):
    out = np.empty(len(Xn), np.float32)
    c2 = (cen ** 2).sum(1)
    for st in range(0, len(Xn), 16384):
        q = Xn[st:st + 16384]
        dd = (q ** 2).sum(1)[:, None] - 2 * (q @ cen.T) + c2[None, :]
        if topk == 1:
            out[st:st + 16384] = v[dd.argmin(1)]
        else:
            idx = np.argpartition(dd, topk, axis=1)[:, :topk]
            di = np.take_along_axis(dd, idx, 1)
            ww = np.exp(-di / (2 * tau ** 2))
            ww = ww / np.maximum(ww.sum(1, keepdims=True), 1e-9)
            out[st:st + 16384] = (ww * v[idx]).sum(1)
    return out


def ref_delta_pixels(X, model):
    Xn = ((X[:, KEY_IDX] - model["mu"]) / model["sd"]).astype(np.float32)
    lin = Xn @ model["wlin"][:-1] + model["wlin"][-1]
    return (0.5 * lin + 0.5 * vq_delta_pixels(Xn, model["cen_512"], model["val_512"])).astype(np.float32)


def joint_fit(X, g, model):
    """Jointly optimize linear weights + VQ values (hard assignment)."""
    z = logit_p(X); gf = g.astype(np.float32)
    Xn = ((X[:, KEY_IDX] - model["mu"]) / model["sd"]).astype(np.float32)
    Xd = np.concatenate([Xn, np.ones((len(Xn), 1), np.float32)], 1)
    lab, _ = assign_chunked(Xn, model["cen_512"])
    K = len(model["val_512"]); dw = Xd.shape[1]
    v0 = model["val_512"].astype(np.float32)
    x0 = np.concatenate([model["wlin"], v0]).astype(np.float64)
    N = len(gf)
    def fg(x):
        w, v = x[:dw], x[dw:]
        delta = 0.5 * (Xd @ w) + 0.5 * v[lab]
        t = z + SCALE * delta
        l = (gf * np.logaddexp(0, -t) + (1 - gf) * np.logaddexp(0, t)).mean()
        # pseudo-count 50 shrinkage of VQ values toward heuristic init:
        # rare cells stay near v0, dense cells move freely
        l += 1e-4 * (w @ w) + 0.5 * (50.0 / N) * ((v - v0) ** 2).sum()
        s = 1 / (1 + np.exp(-np.clip(t, -30, 30)))
        dz = (s - gf) / N * SCALE * 0.5
        gw = Xd.T @ dz + 2e-4 * w
        gv = np.bincount(lab, weights=dz, minlength=K) + (50.0 / N) * (v - v0)
        return l, np.concatenate([gw, gv])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    out = dict(model)
    out["wlin"] = res.x[:dw].astype(np.float32)
    out["val_512"] = np.clip(res.x[dw:], -4, 4).astype(np.float32)
    log(f"joint K={K} loss {float(res.fun):.5f} nit {res.nit} "
        f"val_std {out['val_512'].std():.3f} (init {v0.std():.3f})")
    return out


def mlp_fit(Xin, zbase, g, hidden=64, seed=0, wd=3e-5, maxiter=180):
    """MLP residual: delta = MLP(Xin); loss logistic(zbase + delta)."""
    rng = np.random.default_rng(seed)
    d = Xin.shape[1]; gf = g.astype(np.float32); N = len(gf)
    W1 = (rng.standard_normal((d, hidden)) * np.sqrt(1.0 / d)).astype(np.float64)
    b1 = np.zeros(hidden); w2 = (rng.standard_normal(hidden) * 0.01); b2 = np.zeros(1)
    x0 = np.concatenate([W1.ravel(), b1, w2, b2])
    Xd = Xin.astype(np.float64); zb = zbase.astype(np.float64)
    def fg(x):
        W1 = x[:d * hidden].reshape(d, hidden); b1 = x[d * hidden:d * hidden + hidden]
        w2 = x[d * hidden + hidden:d * hidden + 2 * hidden]; b2 = x[-1]
        H = np.tanh(Xd @ W1 + b1)
        delta = H @ w2 + b2
        t = zb + delta
        l = (gf * np.logaddexp(0, -t) + (1 - gf) * np.logaddexp(0, t)).mean()
        l += wd * ((W1 ** 2).sum() + (w2 ** 2).sum())
        s = 1 / (1 + np.exp(-np.clip(t, -30, 30)))
        dz = (s - gf) / N
        gw2 = H.T @ dz + 2 * wd * w2; gb2 = np.array([dz.sum()])
        dH = np.outer(dz, w2) * (1 - H ** 2)
        gW1 = Xd.T @ dH + 2 * wd * W1; gb1 = dH.sum(0)
        return l, np.concatenate([gW1.ravel(), gb1, gw2, gb2])
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    x = res.x
    mlp = dict(W1=x[:d * hidden].reshape(d, hidden).astype(np.float32),
               b1=x[d * hidden:d * hidden + hidden].astype(np.float32),
               w2=x[d * hidden + hidden:d * hidden + 2 * hidden].astype(np.float32),
               b2=np.array([x[-1]], np.float32))
    log(f"mlp d={d} h={hidden} seed={seed} loss {float(res.fun):.5f} nit {res.nit}")
    return mlp


def mlp_delta_pixels(Xin, mlp):
    H = np.tanh(np.clip(Xin, -6, 6) @ mlp["W1"] + mlp["b1"])
    return (H @ mlp["w2"] + mlp["b2"][0]).astype(np.float32)


def build_arms(X, g, prev_model=None):
    """Fit every arm on sampled pixels X/gt g. Returns dict name->delta_fn(F)
    plus serializable state."""
    z = logit_p(X)
    ref = fit_model(X, g, K=512)
    Xn = znorm(X, ref)
    j1024 = joint_fit(X, g, fit_model(X, g, K=1024))
    j2048 = joint_fit(X, g, fit_model(X, g, K=2048))
    mlps = [mlp_fit(Xn, z, g, seed=s) for s in range(3)]
    # stack: residual MLP on top of SCALE*delta_ref
    dref = ref_delta_pixels(X, ref)
    extra = np.stack([dref, np.abs(dref)], 1).astype(np.float32)
    emu, esd = extra.mean(0), extra.std(0) + 1e-6
    Xin_stack = np.concatenate([Xn, (extra - emu) / esd], 1).astype(np.float32)
    stack_mlp = mlp_fit(Xin_stack, z + SCALE * dref, g, hidden=32, seed=0)
    state = dict(ref=ref, j1024=j1024, j2048=j2048, mlps=mlps,
                 stack_mlp=stack_mlp, stack_emu=emu, stack_esd=esd)
    if prev_model is not None:
        dprev = ref_delta_pixels(X, prev_model)
        extra_p = np.stack([dprev, np.abs(dprev)], 1).astype(np.float32)
        emu_p, esd_p = extra_p.mean(0), extra_p.std(0) + 1e-6
        Xin_p = np.concatenate([znorm(X, prev_model), (extra_p - emu_p) / esd_p], 1).astype(np.float32)
        state["prev_stack_mlp"] = mlp_fit(Xin_p, z + SCALE * dprev, g, hidden=32, seed=0)
        state["prev_stack_emu"] = emu_p; state["prev_stack_esd"] = esd_p
    return state


def arm_fns(state, prev_model=None):
    ref, j1024, j2048, mlps = state["ref"], state["j1024"], state["j2048"], state["mlps"]
    def qnorm(F, model):
        return np.clip((F[..., model["key_idx"]] - model["mu"]) / model["sd"], -6, 6).astype(np.float32)
    def mlp_ens(F):
        Q = qnorm(F, ref); h, w, d = Q.shape
        return np.mean([mlp_delta_pixels(Q.reshape(-1, d), m) for m in mlps], 0).reshape(h, w)
    def stack(F, base_model, mlp, emu, esd):
        dref = 0.5 * delta_lin(F, base_model) + 0.5 * delta_vq(F, base_model, topk=2)
        Q = qnorm(F, base_model); h, w, d = Q.shape
        extra = np.stack([dref, np.abs(dref)], -1).astype(np.float32)
        Xin = np.concatenate([Q, (extra - emu) / esd], -1).reshape(-1, d + 2)
        return SCALE * dref + mlp_delta_pixels(Xin, mlp).reshape(h, w)
    fns = {
        "ref512": lambda F: 0.5 * delta_lin(F, ref) + 0.5 * delta_vq(F, ref, topk=2),
        "joint1024": lambda F: 0.5 * delta_lin(F, j1024) + 0.5 * delta_vq(F, j1024, topk=2),
        "joint2048": lambda F: 0.5 * delta_lin(F, j2048) + 0.5 * delta_vq(F, j2048, topk=2),
        "mlp_ens": mlp_ens,
        "mlp_joint": lambda F: 0.5 * mlp_ens(F) + 0.5 * (0.5 * delta_lin(F, j1024) + 0.5 * delta_vq(F, j1024, topk=2)),
        "stack": lambda F: stack(F, ref, state["stack_mlp"], state["stack_emu"], state["stack_esd"]),
    }
    if prev_model is not None and "prev_stack_mlp" in state:
        fns["prev_fit13"] = lambda F: 0.5 * delta_lin(F, prev_model) + 0.5 * delta_vq(F, prev_model, topk=2)
        fns["prev_fit13_stack"] = lambda F: stack(F, prev_model, state["prev_stack_mlp"],
                                                  state["prev_stack_emu"], state["prev_stack_esd"])
    return fns


def save_state(path, state):
    flat = {}
    for name in ("ref", "j1024", "j2048"):
        for k, v in state[name].items():
            flat[f"{name}.{k}"] = v
    for i, m in enumerate(state["mlps"]):
        for k, v in m.items():
            flat[f"mlp{i}.{k}"] = v
    for k, v in state["stack_mlp"].items():
        flat[f"stack_mlp.{k}"] = v
    flat["stack_emu"] = state["stack_emu"]; flat["stack_esd"] = state["stack_esd"]
    if "prev_stack_mlp" in state:
        for k, v in state["prev_stack_mlp"].items():
            flat[f"prev_stack_mlp.{k}"] = v
        flat["prev_stack_emu"] = state["prev_stack_emu"]
        flat["prev_stack_esd"] = state["prev_stack_esd"]
    np.savez_compressed(path, **flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prev-model", default="", help="round-1 ctd_engram_fit13.npz (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--nsamp-part", type=int, default=50000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(args.data, "dataset.json")))
    train = [e for e in man["entries"] if e["split"] == "train"]
    val = [e for e in man["entries"] if e["split"] == "val"]
    nparts = (len(train) + args.chunk - 1) // args.chunk
    assert nparts == 13, f"expected 13 parts, got {nparts}"
    dev_entries = train[11 * args.chunk:]
    log(f"train {len(train)} val {len(val)} dev_crops {len(dev_entries)}")
    prev = None
    if args.prev_model and os.path.exists(args.prev_model):
        prev = dict(np.load(args.prev_model, allow_pickle=True))
        log("prev fit13 loaded", args.prev_model)
    else:
        log("prev fit13 NOT available; prev arms skipped")

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, opts, providers=["CPUExecutionProvider"])

    log("fit11 sampling + arms")
    X, g = sample_parts(args.corpus, list(range(11)), args.nsamp_part)
    log("fit11 samples", X.shape, "pos", float(g.mean()))
    st11 = build_arms(X, g, prev_model=None)  # dev selection must not see prev-fit13 stack
    del X, g
    save_state(os.path.join(args.out, "ctd_engram_r2_fit11.npz"), st11)
    dev = eval_entries(dev_entries, args.data, sess, arm_fns(st11), ALPHAS, THS, "dev")
    log("dev base", dev["base"])
    best, per_arm = None, {}
    for arm in dev["arms"]:
        for al in ALPHAS:
            for th in THS:
                s = dev["arms"][arm][str(al)][str(th)]
                key = (s["micro_f1"], -s["ghost"], s["macro_f1"])
                if arm not in per_arm or key > per_arm[arm][0]:
                    per_arm[arm] = (key, al, th, s)
                if best is None or key > best[0]:
                    best = (key, arm, al, th, s)
    _, sel_arm, sel_alpha, sel_th, sel_dev = best
    log(f"SELECTED on dev: arm={sel_arm} alpha={sel_alpha} th={sel_th} dev={sel_dev}")
    for arm, (_, al, th, s) in per_arm.items():
        log(f"dev best {arm}: a={al} th={th} {s}")

    log("fit13 sampling + arms (prev stack trained here)")
    X, g = sample_parts(args.corpus, list(range(13)), args.nsamp_part, seed=1)
    log("fit13 samples", X.shape, "pos", float(g.mean()))
    st13 = build_arms(X, g, prev_model=prev)
    del X, g
    save_state(os.path.join(args.out, "ctd_engram_r2_fit13.npz"), st13)

    fns13 = arm_fns(st13, prev_model=prev)
    rng = np.random.default_rng(7)
    shuf = st13["j1024"]["val_512"][rng.permutation(len(st13["j1024"]["val_512"]))]
    fns13["joint1024_shuffled"] = lambda F: 0.5 * delta_lin(F, st13["j1024"]) + \
        0.5 * delta_vq(F, st13["j1024"], values=shuf, topk=2)
    val_res = eval_entries(val, args.data, sess, fns13, ALPHAS, THS, "val333")
    log("val base", val_res["base"])

    def at(arm, al, th): return val_res["arms"][arm][str(al)][str(th)]
    headline = {"base_th0.3": val_res["base"]["0.3"]}
    if prev is not None:
        headline["prev_fit13_a1.25_th0.3"] = at("prev_fit13", 1.25, 0.3)
    headline["ref512_refit_a1.25_th0.3"] = at("ref512", 1.25, 0.3)
    for arm, (_, al, th, _) in per_arm.items():
        headline[f"{arm}_devbest_a{al}_th{th}"] = at(arm, al, th)
    if prev is not None:
        headline["prev_fit13_stack_a1.0_th0.3"] = at("prev_fit13_stack", 1.0, 0.3)
    headline["joint1024_shuffled_a1.25_th0.3"] = at("joint1024_shuffled", 1.25, 0.3)
    sel_val = at(sel_arm, sel_alpha, sel_th)
    gate_pass = sel_val["micro_f1"] >= 0.7455 and sel_val["ghost"] <= 0.160
    res = {"protocol": "r2: fit11 dev-select arm/alpha/th, fit13 single val333; "
                       "gate micro>=0.7455 & ghost<=0.160 vs fit13 0.7405/0.160; candidate only",
           "selected": {"arm": sel_arm, "alpha": sel_alpha, "th": sel_th, "dev": sel_dev,
                        "val333": sel_val},
           "gate_pass": gate_pass,
           "dev_best_per_arm": {a: {"alpha": al, "th": th, "dev": s}
                                for a, (_, al, th, s) in per_arm.items()},
           "headline": headline, "dev": dev, "val333": val_res,
           "fit13_reference": {"micro_f1": 0.7405, "ghost": 0.160, "run": 51800789703}}
    json.dump(res, open(os.path.join(args.out, "ctd_engram_r2.json"), "w"), indent=1)
    lines = ["# CTD engram round 2 (GitHub runner)", "",
             f"Selected on dev: arm={sel_arm} alpha={sel_alpha} th={sel_th} "
             f"dev microF1={sel_dev['micro_f1']} ghost={sel_dev['ghost']}",
             f"Gate (>=0.7455 & ghost<=0.160 vs fit13 0.7405/0.160): "
             f"{'PASS' if gate_pass else 'FAIL/no-improve'} — candidate only, no deploy",
             "", "| arm (val333) | microF1 | ghost | macroF1 | prec | rec |",
             "|---|---|---|---|---|---|"]
    for k, s in headline.items():
        lines.append(f"| {k} | {s['micro_f1']} | {s['ghost']} | {s['macro_f1']} | "
                     f"{s['precision']} | {s['recall']} |")
    open(os.path.join(args.out, "ctd_r2_summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
