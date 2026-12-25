#!/usr/bin/env python3
"""Kiuyha engram-continue verifier (GitHub runner).

Adapted from DS1214 engram_continue_kiuyha.py (ENGRAM-DS1214): stronger
learned rescue verifier on cache/broad_rescue_pool (429 pages), chapter-
disjoint CV (2-fold DS replica + balanced 5-fold), logistic/MLP/GBM/RF/ET,
feature combos conf+PCA+meta+geometry+series+page-ctx, nested inner-CV
tuning, Platt/isotonic calibration (nested), operating points combined
with conf>0.20, audit371 transfer. Candidate only, no deploy.
Assets come from release engram-continue-assets-v1 (same repo).
"""
import argparse, csv, json, os, sys, time, warnings
from collections import Counter, defaultdict
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss, brier_score_loss

ap = argparse.ArgumentParser()
ap.add_argument("--assets", required=True)
ap.add_argument("--out", required=True)
ARGS = ap.parse_args()
os.makedirs(ARGS.out, exist_ok=True)
A = ARGS.assets
POOL = os.path.join(A, "broad_rescue_pool.npz")
CACHE = os.path.join(A, "kiuyha_featcache.npz")
PCAC = os.path.join(A, "kiuyha_pca.npz")
S4C = os.path.join(A, "broad_s4_feats.npz")
PROP = os.path.join(A, "rescue_proposals_pages.jsonl")
OUT = os.path.join(ARGS.out, "kiuyha_verifier_continue.json")
SCORES_OUT = os.path.join(ARGS.out, "kiuyha_oof_scores.npz")

def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(1.0, (a[2]-a[0])*(a[3]-a[1])) + max(1.0, (b[2]-b[0])*(b[3]-b[1])) - inter
    return inter / ua

def greedy_match(preds, gts, iou_thr=0.5):
    """Score-descending greedy one-to-one matching (embedded_eval rule).
    Returns (matched_gt_idx set, matched_pred_idx set, pairs {gt: pred})."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4])
    used_gt, used_pred, pairs = set(), set(), {}
    for pi in order:
        best, best_iou = None, iou_thr
        for gi, g in enumerate(gts):
            if gi in used_gt:
                continue
            v = _iou(preds[pi][:4], g)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            used_gt.add(best); used_pred.add(pi); pairs[best] = pi
    return used_gt, used_pred, pairs

class _EE:
    greedy_match = staticmethod(greedy_match)
ee = _EE()

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    sv = s[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        if j > i: ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    npos = int(y.sum()); nneg = len(y) - npos
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))

def rank01(s):
    o = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort").astype(float)
    return o / (len(s) - 1)

# ---------------------------------------------------------------- broad gate
def gt_pages_roles():
    pages = {}
    for mf in ["manifest_sfx_v4.csv", "manifest_geo_v4.csv"]:
        for r in csv.DictReader(open(os.path.join(A, mf))):
            k = (r["chapter"], int(r["page"]))
            pages.setdefault(k, []).append((float(r["final_x1"]), float(r["final_y1"]),
                                            float(r["final_x2"]), float(r["final_y2"]), r["role"]))
    return pages

z = np.load(POOL, allow_pickle=True)
X = z["X"].astype(np.float32); lab = z["lab"].astype(bool); conf = z["conf"].astype(np.float64)
chapters = z["chapters"]; pages = z["pages"]; boxes = z["boxes"].astype(np.float64)
base_matched = int(z["base_matched"]); base_pred = int(z["base_pred"])
gp = gt_pages_roles()
rows = [json.loads(l) for l in open(PROP) if l.strip()]
per_page = {}
for r in rows:
    k = (r["chapter"], int(r["page"]))
    if k not in gp: continue
    raw = [tuple(b) for b in r["raw05"]]
    std = sorted([b for b in raw if b[4] >= 0.45], key=lambda b: -b[4])
    gts = gp[k]
    mg, mp, pairs = ee.greedy_match(std, [g[:4] for g in gts])
    per_page[k] = {"std": std, "gts": gts, "mg": mg,
                   "sfx_m": sum(1 for gi in mg if gts[gi][4] == "sfx")}
n_gt = sum(len(v["gts"]) for v in per_page.values())
n_sfx = sum(sum(1 for g in v["gts"] if g[4] == "sfx") for v in per_page.values())
sfx_base = sum(v["sfx_m"] for v in per_page.values())
log(f"broad pages {len(per_page)} gt {n_gt} sfx {n_sfx} base {base_matched}/{base_pred} sfx_base {sfx_base} pool {len(X)} tp {int(lab.sum())} chapters {len(set(chapters.tolist()))}")

role = np.array([""] * len(X), dtype=object); derived_tp = np.zeros(len(X), bool)
for k, v in per_page.items():
    sel = np.flatnonzero((chapters == k[0]) & (pages == k[1]))
    unm = [gi for gi in range(len(v["gts"])) if gi not in v["mg"]]
    pool = [(boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3], float(conf[i])) for i in sel]
    um, up, pairs = ee.greedy_match(pool, [v["gts"][gi][:4] for gi in unm])
    for gi_l, pi_l in pairs.items():
        derived_tp[sel[pi_l]] = True
        role[sel[pi_l]] = v["gts"][unm[gi_l]][4]
log("derived_tp", int(derived_tp.sum()), "agree with lab", int((derived_tp == lab).sum()), "/", len(lab),
    "roles", dict(Counter(role[derived_tp].tolist())))
is_sfx_tp = derived_tp & (role == "sfx")

def gate_sel(sel):
    add_by_page = defaultdict(list)
    for i in np.flatnonzero(sel):
        add_by_page[(chapters[i], int(pages[i]))].append(
            (boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3], float(conf[i])))
    matched = sfx = preds = 0
    for k, v in per_page.items():
        ext = sorted(v["std"] + add_by_page.get(k, []), key=lambda b: -b[4])
        mg, mp, _ = ee.greedy_match(ext, [g[:4] for g in v["gts"]])
        matched += len(mg); preds += len(ext)
        sfx += sum(1 for gi in mg if v["gts"][gi][4] == "sfx")
    return dict(added=int(sel.sum()), rescue_tp=int((sel & lab).sum()),
                sfx_tp=int((sel & is_sfx_tp).sum()),
                matched=matched, matched_delta=matched - base_matched,
                sfx=sfx, sfx_delta=sfx - sfx_base,
                recall=round(matched / n_gt, 4), sfx_recall=round(sfx / n_sfx, 4),
                precision=round(matched / max(preds, 1), 4),
                prec_delta=round(matched / max(preds, 1) - base_matched / base_pred, 4))

def topk_sel(score, k, mask=None):
    sel = np.zeros(len(score), bool)
    idx = np.arange(len(score)) if mask is None else np.flatnonzero(mask)
    sel[idx[np.argsort(-score[idx], kind="mergesort")[:k]]] = True
    return sel

def fast_topk(score, k):
    sel = topk_sel(score, k)
    return dict(added=k, rescue_tp=int((sel & lab).sum()), sfx_tp=int((sel & is_sfx_tp).sum()),
                prec_approx=round((base_matched + int((sel & lab).sum())) / (base_pred + k), 4))

# ---------------------------------------------------------------- features
zz = np.load(CACHE, allow_pickle=True)
P = zz["pos_tr"].astype(np.float32); N = zz["neg_tr"].astype(np.float32)
mu = np.concatenate([P, N], 0).mean(0)
zp = np.load(PCAC); mup = zp["mu"]; evecs = zp["evecs"]
def pca_emb(Q, d, whiten=True, normalize=True):
    W = evecs[:, :d]
    Ztr = ((np.concatenate([P, N], 0) - mup) @ W).astype(np.float32)
    Wh = Ztr.std(0) + 1e-6
    Zq = ((Q - mup) @ W).astype(np.float32)
    if whiten: Zq = Zq / Wh
    if normalize: Zq = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-9)
    return Zq
def emb_raw(Q):
    q = Q - mu
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)

def series_scores(Q, qch, qpg, s4_X, s4_ch, s4_pg):
    out = {}
    for space, ef in [("raw", emb_raw), ("pca64", lambda A: pca_emb(A, 64))]:
        Qe = ef(Q); Se = ef(s4_X)
        same_max = np.full(len(Q), -1, np.float32); same_k5 = np.full(len(Q), -1, np.float32)
        other_max = np.full(len(Q), -1, np.float32)
        for ch in sorted(set(qch.tolist())):
            qi = np.flatnonzero(qch == ch); si = np.flatnonzero(s4_ch == ch)
            oi = np.flatnonzero(s4_ch != ch)
            if len(oi): other_max[qi] = (Qe[qi] @ Se[oi].T).max(1)
            for pg in sorted(set(qpg[qi].tolist())):
                qidx = qi[qpg[qi] == pg]; bidx = si[s4_pg[si] != pg]
                if len(bidx) == 0: continue
                sc = Qe[qidx] @ Se[bidx].T
                same_max[qidx] = sc.max(1)
                kk = min(5, sc.shape[1])
                same_k5[qidx] = np.partition(sc, -kk, axis=1)[:, -kk:].mean(1)
        neg_max, _ = _masked_topk(Qe @ ef(N).T, zz["neg_tr_ch"], qch, k=1)
        out[f"series_{space}_same_max"] = same_max
        out[f"series_{space}_same_k5"] = same_k5
        out[f"series_{space}_same_minus_other"] = same_max - other_max
        out[f"series_{space}_same_minus_neg"] = same_max - neg_max
    return out

P_CH = zz["pos_tr_ch"]; N_CH = zz["neg_tr_ch"]
def _masked_topk(S, bank_ch, qch, k=5):
    """max and topk-mean of S rows excluding bank crops from query's own chapter."""
    mx = np.empty(len(S), np.float32); tk = np.empty(len(S), np.float32)
    for ch in sorted(set(qch.tolist())):
        qi = np.flatnonzero(qch == ch)
        keep = bank_ch != ch
        sub = S[np.ix_(qi, keep)] if not keep.all() else S[qi]
        mx[qi] = sub.max(1)
        kk = min(k, sub.shape[1])
        tk[qi] = np.partition(sub, -kk, axis=1)[:, -kk:].mean(1)
    return mx, tk

def bank_margins(Q, qch):
    """Bank NN scores, leave-own-chapter-out (bank = GT crops from train split;
    pool pages are train split too, so same-chapter bank crops leak)."""
    Qn = emb_raw(Q); Pn = emb_raw(P); Nn = emb_raw(N)
    sp = Qn @ Pn.T; sn = Qn @ Nn.T
    Qz = pca_emb(Q, 64); Pz = pca_emb(P, 64); Nz = pca_emb(N, 64)
    sp2 = Qz @ Pz.T; sn2 = Qz @ Nz.T
    p_max, p_k5 = _masked_topk(sp, P_CH, qch); n_max, n_k5 = _masked_topk(sn, N_CH, qch)
    p2_max, p2_k5 = _masked_topk(sp2, P_CH, qch); n2_max, n2_k5 = _masked_topk(sn2, N_CH, qch)
    return {
        "bank_raw_c_k5": p_k5 - n_k5,
        "bank_raw_c_k1": p_max - n_max,
        "bank_raw_pos_max": p_max, "bank_raw_neg_max": n_max,
        "bank_raw_pos_k5": p_k5, "bank_raw_neg_k5": n_k5,
        "bank_raw_sum_max": p_max + n_max,
        "bank_pca_k5": p2_k5 - n2_k5,
        "bank_pca_k1": p2_max - n2_max,
        "bank_pca_pos_max": p2_max, "bank_pca_neg_max": n2_max,
    }

def bank_margins_contaminated(Q):
    """DS-style bank (same-chapter GT crops included) - only to quantify leakage."""
    Qn = emb_raw(Q); Pn = emb_raw(P); Nn = emb_raw(N)
    sp = Qn @ Pn.T; sn = Qn @ Nn.T
    return {"bank_raw_pos_max": sp.max(1), "bank_raw_neg_max": sn.max(1),
            "bank_raw_c_k5": np.partition(sp, -5, axis=1)[:, -5:].mean(1) - np.partition(sn, -5, axis=1)[:, -5:].mean(1)}

zs4 = np.load(S4C, allow_pickle=True)
s4_X = zs4["X"].astype(np.float32); s4_ch = zs4["ch"]; s4_pg = zs4["pg"]
SER = series_scores(X, chapters, pages, s4_X, s4_ch, s4_pg)
BANK = bank_margins(X, chapters)
BANK_CONT = bank_margins_contaminated(X)
for nm, s_ in BANK_CONT.items(): log(f'  CONTAMINATED score {nm:24s} auc {auc(s_, lab):.4f}')
for nm, s in {**SER, **BANK}.items():
    log(f"  score {nm:32s} auc {auc(s, lab):.4f}")

def build_blocks(Q, cf, bx, ch_arr, pg_arr, std_count_by_page, ser=None, bank=None):
    w = np.maximum(bx[:, 2] - bx[:, 0], 1.0); h = np.maximum(bx[:, 3] - bx[:, 1], 1.0)
    area = w * h
    blocks = {}
    blocks["conf"] = cf[:, None]
    blocks["conf_ext"] = np.column_stack([cf, np.log(cf / (1 - cf)), cf ** 2])
    blocks["geom_ds"] = np.column_stack([np.log(area + 1), np.log(w / h + 1)])
    blocks["geom_ext"] = np.column_stack([np.log(area + 1), np.log(w / h + 1), np.log(w), np.log(h),
                                          np.minimum(w, h) / np.maximum(w, h), np.log(np.hypot(w, h))])
    blocks["meta"] = Q[:, -15:]
    blocks["pca64"] = pca_emb(Q, 64)
    blocks["pca32"] = pca_emb(Q, 32)
    blocks["pca128"] = pca_emb(Q, 128)
    blocks["pca64raw"] = pca_emb(Q, 64, whiten=False, normalize=False)
    n_pool = np.zeros(len(Q)); conf_rank = np.zeros(len(Q)); conf_gap = np.zeros(len(Q)); n_std = np.zeros(len(Q))
    bypg = defaultdict(list)
    for i in range(len(Q)): bypg[(ch_arr[i], int(pg_arr[i]))].append(i)
    for k, idxs in bypg.items():
        idxs = np.array(idxs); c = cf[idxs]
        n_pool[idxs] = len(idxs)
        conf_rank[idxs] = (c[:, None] > c[None, :]).mean(1) if len(idxs) > 1 else 0.5
        conf_gap[idxs] = c - c.max()
        n_std[idxs] = std_count_by_page.get(k, 0)
    blocks["page_ctx"] = np.column_stack([np.log1p(n_pool), conf_rank, conf_gap, np.log1p(n_std)])
    if ser is not None:
        blocks["series"] = np.column_stack([ser[k] for k in sorted(ser)])
    if bank is not None:
        blocks["bank"] = np.column_stack([bank[k] for k in sorted(bank)])
    return blocks

std_count = {k: len(v["std"]) for k, v in per_page.items()}
BLK = build_blocks(X, conf, boxes, chapters, pages, std_count, SER, BANK)
BANK_NAMES = sorted(BANK)

SETS = {
    "conf_only": ["conf"],
    "ds_conf_meta_geom": ["conf", "geom_ds", "meta"],
    "ds_conf_pca64_meta": ["conf", "pca64", "meta", "geom_ds"],
    "conf_pca64_meta_geomext": ["conf_ext", "pca64", "meta", "geom_ext"],
    "full_series": ["conf_ext", "pca64", "meta", "geom_ext", "series", "bank"],
    "full_page": ["conf_ext", "pca64", "meta", "geom_ext", "page_ctx"],
    "full_all": ["conf_ext", "pca64", "meta", "geom_ext", "series", "bank", "page_ctx"],
    "no_pca_all": ["conf_ext", "meta", "geom_ext", "series", "bank", "page_ctx"],
    "appearance_pca_meta": ["pca64", "meta"],
    "appearance_series": ["pca64", "meta", "series", "bank"],
    "pca128_all": ["conf_ext", "pca128", "meta", "geom_ext", "series", "bank", "page_ctx"],
    "pca32_geomext": ["conf_ext", "pca32", "meta", "geom_ext"],
    "pca64raw_geomext": ["conf_ext", "pca64raw", "meta", "geom_ext"],
    "bank_only": ["bank"],
    "conf_bank": ["conf_ext", "bank"],
    "conf_series": ["conf_ext", "series"],
    "conf_bank_series": ["conf_ext", "bank", "series"],
    "appearance_bank": ["pca64", "meta", "bank"],
}
def feat(set_name, blocks=BLK):
    return np.concatenate([blocks[b] for b in SETS[set_name]], 1).astype(np.float64)
for sn in SETS: log("set", sn, feat(sn).shape)

# ---------------------------------------------------------------- CV folds
uch = sorted(set(chapters.tolist()))
fold2 = np.array([uch.index(c) % 2 for c in chapters])
def balanced_folds(ch_arr, y, k, seed=0):
    rng = np.random.default_rng(seed)
    stats = [(c, int((ch_arr == c).sum()), int(y[ch_arr == c].sum())) for c in sorted(set(ch_arr.tolist()))]
    stats.sort(key=lambda t: -t[1])
    fold_n = np.zeros(k); fold_p = np.zeros(k); assign = {}
    for c, n, p in stats:
        f = int(np.argmin(fold_n + 3.0 * fold_p + rng.random(k) * 1e-6))
        assign[c] = f; fold_n[f] += n; fold_p[f] += p
    return np.array([assign[c] for c in ch_arr]), assign
fold5, assign5 = balanced_folds(chapters, lab, 5)
for nm, fo in [("fold2", fold2), ("fold5", fold5)]:
    log(nm, [(int((fo == f).sum()), int(lab[fo == f].sum())) for f in sorted(set(fo.tolist()))])

# ---------------------------------------------------------------- models
def mk_logistic(C=1.0, cw=None):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight=cw))
def mk_gbm(lr=0.06, leaves=31, min_leaf=20, l2=1.0, depth=None, seed=0):
    return HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves,
        min_samples_leaf=min_leaf, l2_regularization=l2, max_depth=depth,
        max_iter=400, early_stopping=True, validation_fraction=0.15, random_state=seed)
def mk_rf(n=600, min_leaf=3, cw="balanced_subsample", seed=0):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=min_leaf, max_features="sqrt",
                                  class_weight=cw, n_jobs=-1, random_state=seed)
def mk_et(n=600, min_leaf=3, seed=0):
    return ExtraTreesClassifier(n_estimators=n, min_samples_leaf=min_leaf, max_features="sqrt",
                                class_weight="balanced", n_jobs=-1, random_state=seed)
def mk_mlp(hidden=(96,), alpha=1.0, seed=0):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
        activation="relu", solver="adam", learning_rate_init=1e-3, max_iter=600,
        early_stopping=False, random_state=seed))

def oof(model_fn, F, y, folds, weights=None):
    sc = np.zeros(len(y))
    for f in sorted(set(folds.tolist())):
        tr = folds != f; te = folds == f
        m = model_fn()
        if weights is not None:
            if hasattr(m, "named_steps") and "logisticregression" in m.named_steps:
                m.fit(F[tr], y[tr], logisticregression__sample_weight=weights[tr])
            else:
                m.fit(F[tr], y[tr], sample_weight=weights[tr])
        else:
            m.fit(F[tr], y[tr])
        sc[te] = m.predict_proba(F[te])[:, 1]
    return sc

def ds_logistic_oof(F, y, folds):
    from scipy.optimize import minimize
    sc = np.zeros(len(y))
    for f in sorted(set(folds.tolist())):
        tr = folds != f; te = folds == f
        mu_ = F[tr].mean(0); sd_ = F[tr].std(0) + 1e-5
        Xtr = (F[tr] - mu_) / sd_; Xte = (F[te] - mu_) / sd_
        ytr = y[tr].astype(float); d = Xtr.shape[1]
        l2 = 5e-3 if d <= 20 else (2e-3 if d <= 100 else 1e-3)
        def fg(w):
            t = Xtr @ w[:-1] + w[-1]
            l = (ytr * np.logaddexp(0, -t) + (1 - ytr) * np.logaddexp(0, t)).mean() + l2 * (w[:-1] @ w[:-1])
            s = 1 / (1 + np.exp(-np.clip(t, -30, 30))); dz = (s - ytr) / len(ytr)
            return l, np.concatenate([Xtr.T @ dz + 2 * l2 * w[:-1], [dz.sum()]])
        r = minimize(fg, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
        sc[te] = Xte @ r.x[:-1] + r.x[-1]
    return sc

RESULTS = {"pool": int(len(X)), "pool_tp": int(lab.sum()), "n_gt": n_gt, "n_sfx_gt": n_sfx,
           "baseline": dict(matched=base_matched, sfx=sfx_base, preds=base_pred,
                            recall=round(base_matched / n_gt, 4), sfx_recall=round(sfx_base / n_sfx, 4),
                            precision=round(base_matched / base_pred, 4)),
           "chapters": len(uch), "models": {}, "ops": {}, "calibration": {}, "audit": {},
           "bank_score_auc_clean_leave_chapter_out": {k: round(auc(v, lab), 4) for k, v in BANK.items()},
           "bank_score_auc_contaminated_same_chapter": {k: round(auc(v, lab), 4) for k, v in BANK_CONT.items()},
           "series_score_auc": {k: round(auc(v, lab), 4) for k, v in SER.items()}}
SCORES = {}

def record(name, score, folds=fold2, exact_gate=False):
    a = auc(score, lab); ap = float(average_precision_score(lab, score))
    fold_aucs = [round(auc(score[folds == f], lab[folds == f]), 4) for f in sorted(set(folds.tolist()))]
    r = {"auc": round(a, 4), "ap": round(ap, 4), "fold_aucs": fold_aucs,
         "top100": fast_topk(score, 100), "top200": fast_topk(score, 200),
         "top300": fast_topk(score, 300), "top500": fast_topk(score, 500)}
    if exact_gate:
        r["gate_top100"] = gate_sel(topk_sel(score, 100))
        r["gate_top200"] = gate_sel(topk_sel(score, 200))
        r["gate_top500"] = gate_sel(topk_sel(score, 500))
    RESULTS["models"][name] = r; SCORES[name] = score
    log(f"{name:44s} auc {a:.4f} ap {ap:.4f} folds {fold_aucs} top100tp {r['top100']['rescue_tp']} top200tp {r['top200']['rescue_tp']} (sfx {r['top200']['sfx_tp']}) top500tp {r['top500']['rescue_tp']}")
    return r

record("conf_only_score", conf, exact_gate=True)
for th in [0.15, 0.2, 0.25, 0.3]:
    RESULTS["ops"][f"conf>{th}"] = gate_sel(conf > th)
    log("conf op", th, RESULTS["ops"][f"conf>{th}"])

record("ds_logistic_conf_pca64_meta", ds_logistic_oof(feat("ds_conf_pca64_meta"), lab, fold2), exact_gate=True)
record("ds_logistic_conf_meta_geom", ds_logistic_oof(feat("ds_conf_meta_geom"), lab, fold2))
record("ds_logistic_appearance", ds_logistic_oof(feat("appearance_pca_meta"), lab, fold2))

for sn in SETS:
    if sn == "conf_only": continue
    record(f"logistic[{sn}]", oof(lambda: mk_logistic(1.0), feat(sn), lab, fold2))
record("logistic_C0.1[full_all]", oof(lambda: mk_logistic(0.1), feat("full_all"), lab, fold2))
record("logistic_C10[full_all]", oof(lambda: mk_logistic(10.0), feat("full_all"), lab, fold2))
record("logistic_balanced[full_all]", oof(lambda: mk_logistic(1.0, "balanced"), feat("full_all"), lab, fold2))

for sn in ["ds_conf_meta_geom", "ds_conf_pca64_meta", "conf_pca64_meta_geomext",
           "full_series", "full_page", "full_all", "no_pca_all", "pca128_all", "appearance_series",
           "bank_only", "conf_bank", "conf_series", "conf_bank_series"]:
    record(f"gbm[{sn}]", oof(lambda: mk_gbm(), feat(sn), lab, fold2))
for sn in ["ds_conf_pca64_meta", "conf_pca64_meta_geomext", "full_all", "no_pca_all"]:
    record(f"rf[{sn}]", oof(lambda: mk_rf(), feat(sn), lab, fold2))
record("et[full_all]", oof(lambda: mk_et(), feat("full_all"), lab, fold2))
for sn in ["ds_conf_pca64_meta", "conf_pca64_meta_geomext", "full_all"]:
    record(f"mlp96[{sn}]", oof(lambda: mk_mlp((96,), 1.0), feat(sn), lab, fold2))
record("mlp128x32_a1[full_all]", oof(lambda: mk_mlp((128, 32), 1.0), feat("full_all"), lab, fold2))
record("mlp96_a0.1[full_all]", oof(lambda: mk_mlp((96,), 0.1), feat("full_all"), lab, fold2))
record("mlp96_a10[full_all]", oof(lambda: mk_mlp((96,), 10.0), feat("full_all"), lab, fold2))
mlp_seeds = [oof(lambda s=s: mk_mlp((96,), 1.0, seed=s), feat("full_all"), lab, fold2) for s in (1, 2)]
record("mlp96_seedavg[full_all]", np.mean([SCORES["mlp96[full_all]"]] + mlp_seeds, 0))

record("gbm_lr03_leaf15[full_all]", oof(lambda: mk_gbm(0.03, 15, 30, 1.0), feat("full_all"), lab, fold2))
record("gbm_lr10_leaf31[full_all]", oof(lambda: mk_gbm(0.10, 31, 20, 1.0), feat("full_all"), lab, fold2))
record("gbm_leaf63_min10[full_all]", oof(lambda: mk_gbm(0.06, 63, 10, 0.1), feat("full_all"), lab, fold2))
record("gbm_depth3[full_all]", oof(lambda: mk_gbm(0.06, 31, 20, 1.0, depth=3), feat("full_all"), lab, fold2))
w_bal = np.where(lab, len(lab) / (2 * lab.sum()), len(lab) / (2 * (~lab).sum()))
record("gbm_balanced[full_all]", oof(lambda: mk_gbm(), feat("full_all"), lab, fold2, weights=w_bal))
w_sfx = np.where(is_sfx_tp, 3.0, 1.0)
record("gbm_sfxw3[full_all]", oof(lambda: mk_gbm(), feat("full_all"), lab, fold2, weights=w_sfx))
record("logistic_sfxw3[full_all]", oof(lambda: mk_logistic(1.0), feat("full_all"), lab, fold2, weights=w_sfx))
record("rf_minleaf1[full_all]", oof(lambda: mk_rf(min_leaf=1), feat("full_all"), lab, fold2))
record("rf_minleaf10[full_all]", oof(lambda: mk_rf(min_leaf=10), feat("full_all"), lab, fold2))

record("logistic[raw2791+conf]", oof(lambda: mk_logistic(0.1), np.column_stack([conf, X]), lab, fold2))
record("mlp64[raw2791+conf]", oof(lambda: mk_mlp((64,), 10.0), np.column_stack([conf, X]), lab, fold2))

def nested_tuned(name, F, configs):
    sc = np.zeros(len(lab)); chosen = []
    for f in (0, 1):
        tr = fold2 != f; te = fold2 == f
        inner, _ = balanced_folds(chapters[tr], lab[tr], 3, seed=7)
        best = None
        for label, fn in configs:
            a = auc(oof(fn, F[tr], lab[tr], inner), lab[tr])
            log(f"  nested {name} outer{f} cfg {label} inner_auc {a:.4f}")
            if best is None or a > best[0]: best = (a, label, fn)
        chosen.append(best[1])
        m = best[2](); m.fit(F[tr], lab[tr]); sc[te] = m.predict_proba(F[te])[:, 1]
    record(name, sc)
    RESULTS["models"][name]["chosen_configs"] = chosen
    return sc

nested_tuned("gbm_nested[full_all]", feat("full_all"), [
    ("lr.03_leaf15_min30", lambda: mk_gbm(0.03, 15, 30, 1.0)),
    ("lr.06_leaf31_min20", lambda: mk_gbm(0.06, 31, 20, 1.0)),
    ("lr.10_leaf31_min20", lambda: mk_gbm(0.10, 31, 20, 1.0)),
    ("lr.06_leaf63_min10_l2.1", lambda: mk_gbm(0.06, 63, 10, 0.1)),
    ("lr.06_depth3", lambda: mk_gbm(0.06, 31, 20, 1.0, depth=3)),
    ("lr.03_leaf31_min10", lambda: mk_gbm(0.03, 31, 10, 0.0)),
])
nested_tuned("mlp_nested[full_all]", feat("full_all"), [
    ("96_a0.1", lambda: mk_mlp((96,), 0.1)), ("96_a1", lambda: mk_mlp((96,), 1.0)),
    ("96_a10", lambda: mk_mlp((96,), 10.0)), ("128x32_a1", lambda: mk_mlp((128, 32), 1.0)),
    ("48_a1", lambda: mk_mlp((48,), 1.0)),
])
nested_tuned("rf_nested[full_all]", feat("full_all"), [
    ("minleaf1", lambda: mk_rf(min_leaf=1)), ("minleaf3", lambda: mk_rf(min_leaf=3)),
    ("minleaf10", lambda: mk_rf(min_leaf=10)), ("minleaf3_nobal", lambda: mk_rf(min_leaf=3, cw=None)),
])

def ens(name, members, weights=None):
    w = weights or [1.0] * len(members)
    return record(name, np.average([rank01(SCORES[m]) for m in members], 0, weights=w))
ens("ens_dslog+gbm+mlp", ["ds_logistic_conf_pca64_meta", "gbm[full_all]", "mlp96_seedavg[full_all]"])
ens("ens_log+gbm+rf+mlp[full_all]", ["logistic[full_all]", "gbm[full_all]", "rf[full_all]", "mlp96_seedavg[full_all]"])
ens("ens_gbm+rf+et+mlp[full_all]", ["gbm[full_all]", "rf[full_all]", "et[full_all]", "mlp96_seedavg[full_all]"])
ens("ens_gbm_nested+mlp_nested+rf_nested", ["gbm_nested[full_all]", "mlp_nested[full_all]", "rf_nested[full_all]"])
ens("ens_all_strong", ["ds_logistic_conf_pca64_meta", "logistic[full_all]", "gbm[full_all]",
                       "gbm_nested[full_all]", "rf[full_all]", "mlp96_seedavg[full_all]"])
ens("ens_gbm+logistic[full_all]", ["gbm[full_all]", "logistic[full_all]"])

ranked = sorted(RESULTS["models"].items(), key=lambda kv: -kv[1]["auc"])
log("TOP by AUC:", [(k, v["auc"], v["top200"]["rescue_tp"]) for k, v in ranked[:12]])
for name, _ in ranked[:8]:
    if "gate_top200" not in RESULTS["models"][name]:
        RESULTS["models"][name]["gate_top100"] = gate_sel(topk_sel(SCORES[name], 100))
        RESULTS["models"][name]["gate_top200"] = gate_sel(topk_sel(SCORES[name], 200))
        RESULTS["models"][name]["gate_top500"] = gate_sel(topk_sel(SCORES[name], 500))
        log("exact gate", name, RESULTS["models"][name]["gate_top200"])

for name, fn, sn in [("ds_logistic_5fold", None, "ds_conf_pca64_meta"),
                     ("gbm[full_all]_5fold", lambda: mk_gbm(), "full_all"),
                     ("logistic[full_all]_5fold", lambda: mk_logistic(1.0), "full_all"),
                     ("mlp96[full_all]_5fold", lambda: mk_mlp((96,), 1.0), "full_all"),
                     ("rf[full_all]_5fold", lambda: mk_rf(), "full_all")]:
    sc = ds_logistic_oof(feat(sn), lab, fold5) if fn is None else oof(fn, feat(sn), lab, fold5)
    record(name, sc, folds=fold5)
record("ens[full_all]_5fold", np.mean([rank01(SCORES[k]) for k in
       ["gbm[full_all]_5fold", "logistic[full_all]_5fold", "mlp96[full_all]_5fold", "rf[full_all]_5fold"]], 0), folds=fold5)

# ---------------------------------------------------------------- calibration
def ece(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)); edges[0] -= 1e-9
    tot = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum(): tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)
def calib_metrics(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(brier=round(float(brier_score_loss(y, p)), 4),
                logloss=round(float(log_loss(y, p)), 4), ece10=round(ece(p, y), 4),
                mean_p=round(float(p.mean()), 4), base_rate=round(float(y.mean()), 4))
def nested_calibration(name, model_fn, F):
    raw = np.zeros(len(lab)); platt = np.zeros(len(lab)); iso = np.zeros(len(lab))
    for f in (0, 1):
        tr = fold2 != f; te = fold2 == f
        inner, _ = balanced_folds(chapters[tr], lab[tr], 3, seed=11)
        p_in = oof(model_fn, F[tr], lab[tr], inner)
        m = model_fn(); m.fit(F[tr], lab[tr]); p_te = m.predict_proba(F[te])[:, 1]
        raw[te] = p_te
        def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
        pl = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p_in)[:, None], lab[tr])
        platt[te] = pl.predict_proba(lg(p_te)[:, None])[:, 1]
        iso[te] = IsotonicRegression(out_of_bounds="clip").fit(p_in, lab[tr]).predict(p_te)
    RESULTS["calibration"][name] = {"raw": calib_metrics(raw, lab),
                                    "platt": calib_metrics(platt, lab),
                                    "isotonic": calib_metrics(iso, lab)}
    SCORES[name + "_rawprob"] = raw; SCORES[name + "_platt"] = platt; SCORES[name + "_iso"] = iso
    log("calibration", name, RESULTS["calibration"][name])
nested_calibration("gbm[full_all]", lambda: mk_gbm(), feat("full_all"))
nested_calibration("logistic[full_all]", lambda: mk_logistic(1.0), feat("full_all"))
nested_calibration("mlp96[full_all]", lambda: mk_mlp((96,), 1.0), feat("full_all"))
ds_p = 1 / (1 + np.exp(-SCORES["ds_logistic_conf_pca64_meta"]))
RESULTS["calibration"]["ds_logistic"] = {"raw_sigmoid": calib_metrics(ds_p, lab)}
log("calibration ds_logistic", RESULTS["calibration"]["ds_logistic"])

# ---------------------------------------------------------------- operating points vs conf>0.20
best_name = ranked[0][0]
op_scores = {}
for nm in [best_name, "gbm[full_all]", "ens_all_strong", "ds_logistic_conf_pca64_meta"]:
    if nm in SCORES and nm not in op_scores: op_scores[nm] = SCORES[nm]
conf20 = conf > 0.20
for nm, sc in op_scores.items():
    ops = {}
    ops["verifier_top200"] = gate_sel(topk_sel(sc, 200))
    ops["verifier_top500"] = gate_sel(topk_sel(sc, 500))
    ops["verifier_top1242_eq_conf20_count"] = gate_sel(topk_sel(sc, int(conf20.sum())))
    ops["verifier_top807_eq_conf30_count"] = gate_sel(topk_sel(sc, int((conf > 0.30).sum())))
    for k in [50, 100, 200, 300]:
        ops[f"union_conf20+verifier_top{k}_below"] = gate_sel(conf20 | topk_sel(sc, k, mask=~conf20))
    for q in [0.1, 0.2, 0.3, 0.5]:
        idx = np.flatnonzero(conf20)
        keep_n = int(round(len(idx) * (1 - q)))
        sel = np.zeros(len(sc), bool)
        sel[idx[np.argsort(-sc[idx], kind="mergesort")[:keep_n]]] = True
        ops[f"filter_conf20_drop_bottom{int(q*100)}pct_by_verifier"] = gate_sel(sel)
    for alpha in [0.25, 0.5, 0.75]:
        blend = alpha * rank01(conf) + (1 - alpha) * rank01(sc)
        ops[f"blend_rank_conf{alpha}_top500"] = gate_sel(topk_sel(blend, 500))
        ops[f"blend_rank_conf{alpha}_top1242"] = gate_sel(topk_sel(blend, int(conf20.sum())))
    RESULTS["ops"][nm] = ops
    log("OPS", nm)
    for k, v in ops.items():
        log(f"  {k:46s} added {v['added']:4d} matched +{v['matched_delta']:3d} sfx +{v['sfx_delta']:3d} prec {v['precision']:.3f} ({v['prec_delta']:+.3f}) rec {v['recall']:.3f} sfxrec {v['sfx_recall']:.3f}")
gp_platt = SCORES["gbm[full_all]_platt"]
ops = {}
for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
    ops[f"platt_p>{th}"] = gate_sel(gp_platt > th)
    ops[f"union_conf20_or_platt_p>{th}"] = gate_sel(conf20 | (gp_platt > th))
    ops[f"conf20_and_platt_p>{th}"] = gate_sel(conf20 & (gp_platt > th))
RESULTS["ops"]["gbm_platt_thresholds"] = ops
for k, v in ops.items():
    log(f"  {k:34s} added {v['added']:4d} matched +{v['matched_delta']:3d} sfx +{v['sfx_delta']:3d} prec {v['precision']:.3f} rec {v['recall']:.3f}")

# ---------------------------------------------------------------- chapter bootstrap
rng = np.random.default_rng(42)
ch_idx = {c: np.flatnonzero(chapters == c) for c in uch}
def boot_diff(sa, sb, reps=500):
    diffs, t200 = [], []
    for _ in range(reps):
        pick = rng.choice(uch, size=len(uch), replace=True)
        idx = np.concatenate([ch_idx[c] for c in pick])
        if lab[idx].sum() in (0, len(idx)): continue
        diffs.append(auc(sa[idx], lab[idx]) - auc(sb[idx], lab[idx]))
        ka = idx[np.argsort(-sa[idx], kind="mergesort")[:200]]
        kb = idx[np.argsort(-sb[idx], kind="mergesort")[:200]]
        t200.append(int(lab[ka].sum()) - int(lab[kb].sum()))
    d = np.array(diffs); t = np.array(t200)
    return dict(auc_diff_mean=round(float(d.mean()), 4),
                auc_diff_ci95=[round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)],
                p_diff_le0=round(float((d <= 0).mean()), 3),
                top200_tp_diff_mean=round(float(t.mean()), 1),
                top200_tp_diff_ci95=[float(np.quantile(t, .025)), float(np.quantile(t, .975))], reps=len(d))
RESULTS["bootstrap"] = {}
for nm in [best_name, "gbm[full_all]", "ens_all_strong"]:
    if nm == "ds_logistic_conf_pca64_meta": continue
    RESULTS["bootstrap"][f"{nm} vs ds_logistic"] = boot_diff(SCORES[nm], SCORES["ds_logistic_conf_pca64_meta"])
    log("bootstrap", nm, "vs ds", RESULTS["bootstrap"][f"{nm} vs ds_logistic"])
RESULTS["bootstrap"]["ds_logistic vs conf"] = boot_diff(SCORES["ds_logistic_conf_pca64_meta"], conf)
log("bootstrap ds vs conf", RESULTS["bootstrap"]["ds_logistic vs conf"])

# ---------------------------------------------------------------- group permutation importance (GBM)
F_full = feat("full_all")
group_slices, pos = {}, 0
for b in SETS["full_all"]:
    d = BLK[b].shape[1]; group_slices[b] = slice(pos, pos + d); pos += d
imp = {}
for f in (0, 1):
    tr = fold2 != f; te = fold2 == f
    m = mk_gbm(); m.fit(F_full[tr], lab[tr])
    base_a = auc(m.predict_proba(F_full[te])[:, 1], lab[te])
    for g, sl in group_slices.items():
        drops = []
        for rep in range(3):
            Fp = F_full[te].copy()
            Fp[:, sl] = Fp[rng.permutation(len(Fp))][:, sl]
            drops.append(base_a - auc(m.predict_proba(Fp)[:, 1], lab[te]))
        imp.setdefault(g, []).append(float(np.mean(drops)))
RESULTS["gbm_group_permutation_auc_drop"] = {g: round(float(np.mean(v)), 4) for g, v in imp.items()}
log("gbm group permutation AUC drop", RESULTS["gbm_group_permutation_auc_drop"])

# ---------------------------------------------------------------- audit371 transfer
PACK_GT = os.path.join(A, "audit_gt")
S4_PATH = os.path.join(A, "boxes_audit.jsonl")
gt_a = {}
for fn in sorted(os.listdir(PACK_GT)):
    d = json.load(open(os.path.join(PACK_GT, fn)))
    gt_a[d["page"].replace(".webp", "")] = [dict(box=(b["x1"], b["y1"], b["x2"], b["y2"]),
                                                 type=b.get("type", "other")) for b in d["boxes"]]
s4_rows = {r["page"]: r for r in (json.loads(l) for l in open(S4_PATH) if l.strip())}
def max_cover(box, others):
    bx1, by1, bx2, by2 = box[:4]; ba = max(1.0, (bx2 - bx1) * (by2 - by1)); m = 0.0
    for o in others:
        ix = max(0.0, min(bx2, o[2]) - max(bx1, o[0])); iy = max(0.0, min(by2, o[3]) - max(by1, o[1]))
        m = max(m, ix * iy / ba)
    return m
za = np.load(os.path.join(A, "audit_pool_raw05.npz"), allow_pickle=True)
Xa_all = za["X"].astype(np.float32); page_all = za["page"]; box_all = za["box"].astype(np.float64)
conf_all = za["conf"].astype(np.float64); chap_all = za["chapter"]
keep, tp_a, sfx_a = [], [], []
bypage = defaultdict(list)
for i, p in enumerate(page_all): bypage[p].append(i)
for page, idxs in bypage.items():
    gts = gt_a[page]; s4 = [tuple(b) for b in s4_rows[page]["S4"]]
    mg, mp, _ = ee.greedy_match(s4, [g["box"] for g in gts])
    unm = [gi for gi in range(len(gts)) if gi not in mg]
    surv = [i for i in idxs if max_cover(box_all[i], s4) < 0.5]
    pool = [(box_all[i][0], box_all[i][1], box_all[i][2], box_all[i][3], float(conf_all[i])) for i in surv]
    um, up, pairs = ee.greedy_match(pool, [gts[gi]["box"] for gi in unm])
    matched_local = {pi: gts[unm[gi]]["type"] for gi, pi in pairs.items()}
    for k, i in enumerate(surv):
        keep.append(i); tp_a.append(k in matched_local); sfx_a.append(matched_local.get(k) == "sfx")
keep = np.array(keep); tl_a = np.array(tp_a, bool); sfx_tp_a = np.array(sfx_a, bool)
Xa = Xa_all[keep]; confa = conf_all[keep]; boxa = box_all[keep]; pagea = page_all[keep]; chapa = chap_all[keep]
base_m = base_sfx_a = base_p = n_gt_a = n_sfx_a = 0
for page, gts in gt_a.items():
    s4 = [tuple(b) for b in s4_rows[page]["S4"]]
    mg, mp, _ = ee.greedy_match(s4, [g["box"] for g in gts])
    base_m += len(mg); base_p += len(s4); n_gt_a += len(gts)
    n_sfx_a += sum(1 for g in gts if g["type"] == "sfx")
    base_sfx_a += sum(1 for gi in mg if gts[gi]["type"] == "sfx")
log(f"audit pool {len(keep)} tp {int(tl_a.sum())} sfx_tp {int(sfx_tp_a.sum())} baseline {base_m}/{n_gt_a} sfx {base_sfx_a}/{n_sfx_a} preds {base_p}")
def audit_gate(sel):
    matched = sfx = preds = 0
    for page, gts in gt_a.items():
        s4 = [tuple(b) for b in s4_rows[page]["S4"]]
        m = sel & (pagea == page)
        add = [(boxa[i][0], boxa[i][1], boxa[i][2], boxa[i][3], float(confa[i])) for i in np.flatnonzero(m)]
        ext = sorted(s4 + add, key=lambda b: -b[4])
        mg, mp, _ = ee.greedy_match(ext, [g["box"] for g in gts])
        matched += len(mg); preds += len(ext)
        sfx += sum(1 for gi in mg if gts[gi]["type"] == "sfx")
    return dict(added=int(sel.sum()), rescue_tp=int((sel & tl_a).sum()),
                matched=matched, matched_delta=matched - base_m, sfx=sfx, sfx_delta=sfx - base_sfx_a,
                recall=round(matched / n_gt_a, 4), sfx_recall=round(sfx / n_sfx_a, 4),
                precision=round(matched / max(preds, 1), 4),
                prec_delta=round(matched / max(preds, 1) - base_m / base_p, 4))
RESULTS["audit"] = {"pool": int(len(keep)), "pool_tp": int(tl_a.sum()), "sfx_tp": int(sfx_tp_a.sum()),
                    "baseline": dict(matched=base_m, sfx=base_sfx_a, preds=base_p, n_gt=n_gt_a, n_sfx=n_sfx_a,
                                     recall=round(base_m / n_gt_a, 4), sfx_recall=round(base_sfx_a / n_sfx_a, 4),
                                     precision=round(base_m / base_p, 4)),
                    "oracle_all": audit_gate(np.ones(len(keep), bool)), "methods": {}}
uniq_pages = sorted(set(pagea.tolist()))
pg_idx_a = np.array([uniq_pages.index(p) for p in pagea])
std_by_idx = {}
for p in uniq_pages:
    i0 = np.flatnonzero(pagea == p)[0]
    std_by_idx[(chapa[i0], uniq_pages.index(p))] = len(s4_rows[p]["S4"])
BLK_A = build_blocks(Xa, confa, boxa, chapa, pg_idx_a, std_by_idx, ser=None, bank=bank_margins(Xa, chapa))
BLK_A["series"] = np.tile(np.median(BLK["series"], 0), (len(Xa), 1))  # no same-chapter bank on audit
def feat_a(sn): return np.concatenate([BLK_A[b] for b in SETS[sn]], 1).astype(np.float64)

def audit_record(name, score):
    r = {"auc": round(auc(score, tl_a), 4)}
    for k in [10, 20, 50]:
        sel = np.zeros(len(score), bool); sel[np.argsort(-score, kind="mergesort")[:k]] = True
        r[f"top{k}"] = audit_gate(sel)
    below = ~(confa > 0.2)
    sel = (confa > 0.2).copy()
    idx_below = np.flatnonzero(below)
    sel[idx_below[np.argsort(-score[idx_below], kind="mergesort")[:20]]] = True
    r["conf20_union_top20below"] = audit_gate(sel)
    RESULTS["audit"]["methods"][name] = r
    log(f"audit {name:40s} auc {r['auc']:.4f} top10tp {r['top10']['rescue_tp']} top20tp {r['top20']['rescue_tp']} top50tp {r['top50']['rescue_tp']} top20 prec {r['top20']['precision']:.3f} matched+{r['top20']['matched_delta']}")
    return score
audit_record("conf_only", confa)
audit_record("bank_raw_c_k5_margin", BLK_A["bank"][:, BANK_NAMES.index("bank_raw_c_k5")])
transfer = [
    ("logistic[ds_conf_pca64_meta]", lambda: mk_logistic(1.0), "ds_conf_pca64_meta"),
    ("logistic[full_page]", lambda: mk_logistic(1.0), "full_page"),
    ("gbm[conf_pca64_meta_geomext]", lambda: mk_gbm(), "conf_pca64_meta_geomext"),
    ("gbm[full_page]", lambda: mk_gbm(), "full_page"),
    ("rf[full_page]", lambda: mk_rf(), "full_page"),
    ("mlp96[full_page]", lambda: mk_mlp((96,), 1.0), "full_page"),
    ("gbm[full_all]_series_median_imputed", lambda: mk_gbm(), "full_all"),
    ("logistic[no_pca_all]_series_imputed", lambda: mk_logistic(1.0), "no_pca_all"),
]
audit_scores = {}
for nm, fn, sn in transfer:
    m = fn(); m.fit(feat(sn), lab)
    audit_scores[nm] = audit_record(nm, m.predict_proba(feat_a(sn))[:, 1])
ens_a = np.mean([rank01(audit_scores[k]) for k in
                 ["logistic[full_page]", "gbm[full_page]", "rf[full_page]", "mlp96[full_page]"]], 0)
audit_record("ens[full_page]_transfer", ens_a)
RESULTS["audit"]["conf_ops"] = {f"conf>{th}": audit_gate(confa > th) for th in [0.1, 0.15, 0.2, 0.25, 0.3]}
for k, v in RESULTS["audit"]["conf_ops"].items(): log("audit", k, v)

json.dump(RESULTS, open(OUT, "w"), indent=1)
np.savez_compressed(SCORES_OUT, **{k.replace("[", "_").replace("]", "").replace("/", "_"): v for k, v in SCORES.items()},
                    lab=lab, conf=conf, chapters=chapters)
log("saved", OUT, SCORES_OUT, f"{time.time()-T0:.1f}s")


# ---------------------------------------------------------------- summary md
ranked = sorted(RESULTS["models"].items(), key=lambda kv: -kv[1]["auc"])
lines = ["# Kiuyha verifier engram-continue (GitHub runner)", "",
         f"pool {RESULTS['pool']} tp {RESULTS['pool_tp']} chapters {RESULTS['chapters']} "
         f"baseline matched {RESULTS['baseline']['matched']} prec {RESULTS['baseline']['precision']} "
         f"recall {RESULTS['baseline']['recall']} sfx_recall {RESULTS['baseline']['sfx_recall']}",
         "DS reference: conf_pca_meta logistic AUC 0.7432 top200 +132 matched prec 0.375; conf>0.20 +496 prec 0.363",
         "", "| model | AUC | AP | top100 TP | top200 TP (SFX) | top500 TP |",
         "|---|---|---|---|---|---|"]
for k, v in ranked[:20]:
    lines.append(f"| {k} | {v['auc']} | {v['ap']} | {v['top100']['rescue_tp']} | "
                 f"{v['top200']['rescue_tp']} ({v['top200']['sfx_tp']}) | {v['top500']['rescue_tp']} |")
lines += ["", "conf ops: " + json.dumps(RESULTS["ops"].get("conf>0.2", {})),
          "audit baseline: " + json.dumps(RESULTS["audit"]["baseline"])]
open(os.path.join(ARGS.out, "kiuyha_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
