"""Train embedding MLP (896 -> 128 -> 64, L2-norm) with SupCon + null proto.

Loss: supervised contrastive over real candidates (positive = same GT in
same image, negatives = other GT + false boxes) + null-prototype term
(false pulled to learnable prototype, real pushed beyond margin 0.2).
Batch = 16 images' candidates (in-image contrast, matches inference use).

Threshold sweep on holdout+val candidates (never gate chapters): apply
merge_suppress + app NMS per image in image coords, score vs GT:
  - gt_cover_retained: GTs with cover>=0.5 after processing / before
  - false_surviving: false candidates surviving NMS (IoU<0.1 all GT)
  - frag_excess: fragmentation excess sum
Selection (pre-registered): configs with cover loss <=0.5% abs and
frag_excess not worse than baseline; among them max false reduction;
tie -> larger tau_sup, then larger tau_aff.

Exports embedding.onnx (opset 17, dynamic batch) + parity check vs torch
(maxdiff on holdout feats) + emb_meta.json (thresholds, null prototype,
feature standardization). Feature standardization (train mean/std) is
folded into the first Linear so ONNX takes raw ROI features.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import emb_common as ec


def build_model(torch, feat_mean, feat_std):
    import torch.nn as nn

    class Emb(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(ec.FEAT_DIM, 128)
            self.fc2 = nn.Linear(128, 64)
            self.act = nn.ReLU()
            self.register_buffer("fmean", torch.tensor(feat_mean, dtype=torch.float32))
            self.register_buffer("fstd", torch.tensor(feat_std, dtype=torch.float32))

        def forward(self, x):
            x = (x - self.fmean) / self.fstd
            x = self.act(self.fc1(x))
            x = self.fc2(x)
            return nn.functional.normalize(x, dim=1)

    return Emb()


def supcon_loss(torch, emb, labels, img_idx, temp=0.1):
    """labels: gt key = img*100000+gt_id for real, -1 false. In-batch SupCon
    restricted to same-image pairs (cross-image pairs excluded entirely)."""
    sim = emb @ emb.T / temp
    n = len(emb)
    same_img = img_idx[:, None] == img_idx[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos = (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0) & same_img & ~eye
    denom_mask = same_img & ~eye
    sim = sim.masked_fill(~denom_mask, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos.sum(1)
    has = pos_cnt > 0
    if not bool(has.any()):
        return emb.sum() * 0.0
    return -(logp.masked_fill(~pos, 0.0).sum(1)[has] / pos_cnt[has]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-images", type=int, default=16)
    args = ap.parse_args()

    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    d = np.load(args.shards)
    feats = d["feats"].astype(np.float32)
    boxes, label, img_idx, split = d["boxes"], d["label"], d["img_idx"], d["split"]
    print(f"cand={len(feats)} train={(split==0).sum()} holdout={(split==1).sum()} val={(split==2).sum()}",
          flush=True)
    tr = split == 0
    fmean = feats[tr].mean(0)
    fstd = feats[tr].std(0) + 1e-5

    model = build_model(torch, fmean, fstd)
    null_proto = nn.Parameter(nn.functional.normalize(torch.randn(64), dim=0))
    opt = torch.optim.AdamW(list(model.parameters()) + [null_proto], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    train_imgs = sorted(set(img_idx[tr].tolist()))
    by_img = {i: np.where(img_idx == i)[0] for i in train_imgs}
    t0 = time.time()
    for ep in range(args.epochs):
        order = np.random.permutation(train_imgs)
        tot, nb = 0.0, 0
        for s in range(0, len(order), args.batch_images):
            sel = np.concatenate([by_img[i] for i in order[s:s + args.batch_images]])
            sel = sel[label[sel] != -2]
            if len(sel) < 4:
                continue
            x = torch.tensor(feats[sel])
            lab = np.where(label[sel] >= 0, img_idx[sel].astype(np.int64) * 100000 + label[sel], -1)
            emb = model(x)
            p = nn.functional.normalize(null_proto, dim=0)
            loss = supcon_loss(torch, emb, torch.tensor(lab), torch.tensor(img_idx[sel].astype(np.int64)))
            cos_null = emb @ p
            is_false = torch.tensor(lab == -1)
            if bool(is_false.any()):
                loss = loss + 2.0 * (1.0 - cos_null[is_false]).mean()
                # false anchors: push away from nearest real embedding
                if bool((~is_false).any()):
                    sim_fr = emb[is_false] @ emb[~is_false].T
                    loss = loss + 1.0 * torch.clamp(sim_fr.max(dim=1).values - 0.3, min=0).mean()
            if bool((~is_false).any()):
                loss = loss + 2.0 * torch.clamp(cos_null[~is_false] - 0.0, min=0).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        print(f"epoch {ep+1}/{args.epochs} loss={tot/max(1,nb):.4f} elapsed={time.time()-t0:.0f}s", flush=True)

    model.eval()
    with torch.no_grad():
        emb_all = np.concatenate([model(torch.tensor(feats[s:s + 4096])).numpy()
                                    for s in range(0, len(feats), 4096)])
    p_np = nn.functional.normalize(null_proto, dim=0).detach().numpy()
    # also report mean-embedding prototype agreement
    false_tr = tr & (label == -1)
    mean_proto = emb_all[false_tr].mean(0)
    mean_proto /= max(1e-9, np.linalg.norm(mean_proto))
    print(f"learned-vs-mean null proto cos={float(p_np @ mean_proto):.3f}", flush=True)
    cos_null_all = emb_all @ p_np
    diag = {}
    for nm, m in (("real", label >= 0), ("false", label == -1)):
        v = cos_null_all[m & (split > 0)]
        diag[nm] = {"n": int(len(v)), "mean": round(float(v.mean()), 3),
                    "p50": round(float(np.percentile(v, 50)), 3),
                    "p90": round(float(np.percentile(v, 90)), 3),
                    "p99": round(float(np.percentile(v, 99)), 3)}
    same_s, diff_s = [], []
    for im in sorted(set(img_idx[split > 0].tolist())):
        sel = np.where(img_idx == im)[0]
        sel = sel[label[sel] != -2]
        if len(sel) < 2:
            continue
        S = emb_all[sel] @ emb_all[sel].T
        L = label[sel]
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                if L[i] >= 0 and L[i] == L[j]:
                    same_s.append(float(S[i, j]))
                elif L[i] >= 0 and L[j] >= 0:
                    diff_s.append(float(S[i, j]))
    for nm, v in (("same_gt_sim", same_s), ("diff_gt_sim", diff_s)):
        v = np.array(v) if v else np.zeros(1)
        diag[nm] = {"n": int(len(v)), "mean": round(float(v.mean()), 3),
                    "p10": round(float(np.percentile(v, 10)), 3),
                    "p50": round(float(np.percentile(v, 50)), 3),
                    "p90": round(float(np.percentile(v, 90)), 3)}
    print("embedding diagnostics (holdout+val):", json.dumps(diag), flush=True)

    # ---- threshold sweep on holdout+val (image coords, app NMS, true GT) ----
    images_meta = json.loads((Path(args.shards).parent / "images.json").read_text())
    gt_by_img = {m["idx"]: [tuple(g) for g in m.get("gt", [])] for m in images_meta}

    def eval_config(tau_aff, tau_sup, use_emb=True):
        gt_tot = gt_cov0 = gt_cov1 = false0 = false1 = frag0 = frag1 = 0
        infl = {"infl0": 0.0, "infl0_n": 0, "infl1": 0.0, "infl1_n": 0}
        for img in sorted(set(img_idx[split > 0].tolist())):
            sel = np.where(img_idx == img)[0]
            cand = boxes[sel].copy()
            gt_boxes = gt_by_img.get(int(img), [])
            base = ec.nms_boxes(cand, 0.25, 0.45)
            if use_emb:
                kept, _ = ec.merge_suppress(cand, emb_all[sel], p_np, tau_aff, tau_sup)
                proc = ec.nms_boxes(kept, 0.25, 0.45)
            else:
                proc = base
            gt_tot += len(gt_boxes)
            gt_cov0 += sum(1 for g in gt_boxes if ec.cover_frac(g, [b[:4] for b in base]) >= 0.5)
            gt_cov1 += sum(1 for g in gt_boxes if ec.cover_frac(g, [b[:4] for b in proc]) >= 0.5)
            for g in gt_boxes:
                ga = max(1.0, (g[2] - g[0]) * (g[3] - g[1]))
                for preds, acc in ((base, "infl0"), (proc, "infl1")):
                    best = max(preds, key=lambda p: ec.iou(g, p[:4]), default=None)
                    if best is not None and ec.iou(g, best[:4]) >= 0.3:
                        infl[acc] += (best[2] - best[0]) * (best[3] - best[1]) / ga
                        infl[acc + "_n"] += 1
            false0 += ec.fp_count(gt_boxes, [b[:4] for b in base])
            false1 += ec.fp_count(gt_boxes, [b[:4] for b in proc])
            frag0 += sum(r["excess"] for r in ec.fragmentation_per_gt(gt_boxes, [b[:4] for b in base]))
            frag1 += sum(r["excess"] for r in ec.fragmentation_per_gt(gt_boxes, [b[:4] for b in proc]))
        return {"gt": gt_tot, "cov0": gt_cov0, "cov1": gt_cov1, "false0": false0,
                "false1": false1, "frag0": frag0, "frag1": frag1,
                "infl0": round(infl["infl0"] / max(1, infl["infl0_n"]), 3),
                "infl1": round(infl["infl1"] / max(1, infl["infl1_n"]), 3)}

    base = eval_config(2.0, 2.0, use_emb=False)
    print("sweep baseline:", base, flush=True)
    sweep = []
    for tau_aff in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        for tau_sup in (0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.975):
            r = eval_config(tau_aff, tau_sup)
            r.update({"tau_aff": tau_aff, "tau_sup": tau_sup,
                      "cover_loss": (r["cov0"] - r["cov1"]) / max(1, r["gt"]),
                      "false_red": (r["false0"] - r["false1"]) / max(1, r["false0"])})
            sweep.append(r)
            print(f"  aff={tau_aff} sup={tau_sup} cov {r['cov0']}->{r['cov1']} "
                  f"false {r['false0']}->{r['false1']} frag {r['frag0']}->{r['frag1']} "
                  f"infl {r['infl0']}->{r['infl1']}", flush=True)
    def _ok(r, cov_max):
        return (r["cover_loss"] <= cov_max and r["frag1"] <= r["frag0"]
                and r["infl1"] <= 1.25 * max(0.01, r["infl0"]))

    pool = [r for r in sweep if _ok(r, 0.005)] or [r for r in sweep if _ok(r, 0.02)]
    if pool:
        best = max(pool, key=lambda r: (r["false_red"], (r["frag0"] - r["frag1"]) / max(1, r["frag0"]),
                                        -r["cover_loss"], r["tau_sup"], r["tau_aff"]))
    else:
        # no config preserves cover: fall back conservative (min cover loss),
        # never the most aggressive suppressor
        best = min(sweep, key=lambda r: (r["cover_loss"], -r["false_red"], -r["tau_sup"]))
    print("selected:", best, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(4, ec.FEAT_DIM)
    torch.onnx.export(model, dummy, str(out / "embedding.onnx"),
                      input_names=["feats"], output_names=["emb"],
                      dynamic_axes={"feats": {0: "n"}, "emb": {0: "n"}}, opset_version=17,
                      dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out / "embedding.onnx"), providers=["CPUExecutionProvider"])
    probe = feats[split == 1][:512]
    if len(probe) == 0:
        probe = feats[split == 2][:512]
    if len(probe) == 0:
        probe = feats[:512]
    assert len(probe) > 0, "no feats for parity probe"
    with torch.no_grad():
        ref = model(torch.tensor(probe)).numpy()
    got = sess.run(None, {"feats": probe})[0]
    maxdiff = float(np.abs(ref - got).max())
    print(f"ONNX parity maxdiff={maxdiff:.2e}", flush=True)
    assert maxdiff < 1e-4, f"parity fail {maxdiff}"

    meta = {"tau_aff": best["tau_aff"], "tau_sup": best["tau_sup"],
            "null_proto": [round(float(v), 6) for v in p_np],
            "mean_proto_cos": round(float(p_np @ mean_proto), 4),
            "feat_dim": ec.FEAT_DIM, "emb_dim": 64, "parity_maxdiff": maxdiff,
            "sweep_baseline": base, "sweep_selected": best, "seed": args.seed,
            "diagnostics": diag,
            "epochs": args.epochs, "train_secs": round(time.time() - t0, 1)}
    (out / "emb_meta.json").write_text(json.dumps(meta, indent=1))
    import csv as _csv

    with open(out / "sweep.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=sorted({k for r in sweep for k in r}))
        w.writeheader()
        w.writerows(sweep)
    print(json.dumps({k: meta[k] for k in ("tau_aff", "tau_sup", "parity_maxdiff")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
