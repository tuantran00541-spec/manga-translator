"""ENGRAM-TRANSFER Kiuyha Stage A: box-merge postprocessing sweep.

Advisor (session6) cheap baseline for fragmentation: if merging fragments
cures the fragmented slice, there is no memory problem. Pure python.

Scores saved embedded-eval boxes (boxes_audit.jsonl) on body GT (371) with
embedded_eval's own greedy matching. Metrics: full-frame recall @IoU>=0.5
and >=0.75, fragments per GT, fragmented-slice recall (baseline bestIoU<0.5
but cover>=0.5), oracle-merge ceiling (union of GT-assigned contributors),
single/small recall, precision.

Usage: python tools/kiuyha-engram/merge_sweep.py --boxes <boxes_audit.jsonl>
       [--stage S4] [--out merge.json]
"""
import argparse, importlib.util, itertools, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "ee", HERE.parent / "kiuyha-retrain" / "embedded_eval.py")
ee = importlib.util.module_from_spec(spec); spec.loader.exec_module(ee)

GT = json.loads((HERE.parent / "kiuyha-f2-e2e" / "audit_body_gt.json").read_text())
GT_PAGES = {p: [{"box": tuple(b["body"]), "type": b.get("type", "other")} for b in v]
            for p, v in GT.items()}
SS_TYPES = {"single", "small"}


def inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy) if (dx == 0 or dy == 0) else (dx * dx + dy * dy) ** 0.5


def merge_boxes(preds, iou_t, ov_t, gap_px, max_growth):
    n = len(preds); parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def members(r):
        return [i for i in range(n) if find(i) == r]

    def union_box(idxs):
        return (min(preds[i][0] for i in idxs), min(preds[i][1] for i in idxs),
                max(preds[i][2] for i in idxs), max(preds[i][3] for i in idxs))

    changed = True
    while changed:
        changed = False
        for i, j in itertools.combinations(range(n), 2):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            a, b = preds[i][:4], preds[j][:4]
            ia = inter(a, b); minarea = min(ee.area(a), ee.area(b)) or 1.0
            linked = (ee.iou(a, b) >= iou_t or ia / minarea >= ov_t
                      or (gap_px > 0 and gap(a, b) <= gap_px))
            if not linked:
                continue
            idxs = members(ri) + members(rj)
            if ee.area(union_box(idxs)) > max_growth * sum(ee.area(preds[k][:4]) for k in idxs):
                continue
            parent[rj] = ri; changed = True
    out = []
    for r in sorted({find(i) for i in range(n)}):
        idxs = members(r); ub = union_box(idxs)
        out.append((*ub, max(preds[k][4] for k in idxs)))
    return out


def score(preds_by_page, frag_slice):
    tot = {"gt": 0, "r50": 0, "r75": 0, "ss": 0, "ss_tot": 0, "pred": 0,
           "matched_pred": 0, "frag_tot": 0, "frag_r50": 0, "frags": 0, "covered": 0}
    for page, gts in GT_PAGES.items():
        preds = preds_by_page.get(page, [])
        tot["pred"] += len(preds)
        for thr, key in ((0.5, "r50"), (0.75, "r75")):
            mg, mp, _ = ee.greedy_match(preds, [g["box"] for g in gts], thr)
            tot[key] += len(mg)
            if thr == 0.5:
                tot["matched_pred"] += len(mp)
        for gi, g in enumerate(gts):
            tot["gt"] += 1
            best = max((ee.iou(p[:4], g["box"]) for p in preds), default=0.0)
            if ee.cover_frac(g["box"], [p[:4] for p in preds]) >= 0.5:
                tot["covered"] += 1
            tot["frags"] += sum(1 for p in preds if ee.iou(p[:4], g["box"]) >= 0.1)
            if g["type"] in SS_TYPES:
                tot["ss_tot"] += 1
                if best >= 0.5:
                    tot["ss"] += 1
            if (page, gi) in frag_slice:
                tot["frag_tot"] += 1
                if best >= 0.5:
                    tot["frag_r50"] += 1
    tot["frags_per_gt"] = round(tot.pop("frags") / max(1, tot["gt"]), 3)
    tot["precision"] = round(tot["matched_pred"] / max(1, tot["pred"]), 4)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--stage", default="S4", choices=["S0", "S4"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    raw = {}
    for line in Path(args.boxes).read_text().splitlines():
        if line.strip():
            r = json.loads(line); raw[r["page"]] = [tuple(b) for b in r[args.stage]]
    frag, oracle_pass, multi = set(), 0, 0
    for page, gts in GT_PAGES.items():
        preds = raw.get(page, [])
        for gi, g in enumerate(gts):
            best = max((ee.iou(p[:4], g["box"]) for p in preds), default=0.0)
            if best < 0.5 and ee.cover_frac(g["box"], [p[:4] for p in preds]) >= 0.5:
                frag.add((page, gi))
                contrib = [p[:4] for p in preds if ee.iou(p[:4], g["box"]) >= 0.05]
                if len(contrib) >= 2:
                    multi += 1
                if contrib:
                    ub = (min(c[0] for c in contrib), min(c[1] for c in contrib),
                          max(c[2] for c in contrib), max(c[3] for c in contrib))
                    if ee.iou(ub, g["box"]) >= 0.5:
                        oracle_pass += 1
    rows = [{"cfg": "baseline(no merge)", **score(raw, frag)}]
    for iou_t, ov_t, gap_px, mg in itertools.product(
            [0.05, 0.15, 0.3], [0.3, 0.5, 0.7], [0, 8, 16, 32], [1.6, 2.5, 4.0]):
        merged = {p: merge_boxes(v, iou_t, ov_t, gap_px, mg) for p, v in raw.items()}
        rows.append({"cfg": f"iou{iou_t} ov{ov_t} gap{gap_px} g{mg}", **score(merged, frag)})
    best_frag = max(rows, key=lambda r: (r["frag_r50"], r["r50"]))
    best_r50 = max(rows, key=lambda r: (r["r50"], r["precision"]))
    summary = {"stage": args.stage, "frag_slice": len(frag), "frag_multi_contrib": multi,
               "oracle_merge_ceiling": oracle_pass, "baseline": rows[0],
               "best_by_frag": best_frag, "best_by_r50": best_r50, "rows": rows}
    print(json.dumps({k: summary[k] for k in
                      ("stage", "frag_slice", "frag_multi_contrib", "oracle_merge_ceiling",
                       "baseline", "best_by_frag", "best_by_r50")}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
