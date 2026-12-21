#!/usr/bin/env python3
"""Headline numbers for $GITHUB_STEP_SUMMARY + out/results/headline.json."""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT

R = OUT / "results"


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def arm_totals(arm):
    segs = [load(p.name) for p in sorted(R.glob(f"arm_{arm}_segment_*.json"))]
    segs = [s for s in segs if s]
    rows = []
    rp = R / f"arm_{arm}_pages.jsonl"
    if rp.exists():
        rows = [json.loads(l) for l in open(rp)]
    rows.sort(key=lambda r: r["page"])
    t = {}
    for s in segs:
        for k, v in s["timers"]["t"].items():
            t[k] = t.get(k, 0.0) + v
    rss = {r["page"]: r["rss_mb"] for r in rows}
    return {
        "segments": len(segs),
        "wall_s": round(sum(s["wall_s"] for s in segs), 1),
        "peak_hwm_mb": max((s["hwm_mb"] for s in segs), default=None),
        "timers": {k: round(v, 2) for k, v in t.items()},
        "post_chain_s": round(t.get("letter_mask", 0) - t.get("ctd_probability_in_lm", 0), 2),
        "rss_at": {str(p): rss.get(p) for p in (9, 49, 99, 145)},
        "rss_series": [[r["page"], r["rss_mb"]] for r in rows],
    }


headline = {"P": arm_totals("P"), "R": arm_totals("R")}
cmp_ = load("compare.json")
if cmp_:
    s = cmp_["summary"]
    headline["compare"] = {k: s[k] for k in ("pages", "mask_iou_min", "mask_iou_median",
                                             "mask_iou_mean", "letters_iou_median",
                                             "total_boxes_p", "total_boxes_r",
                                             "pages_identical_clean", "mean_absdiff_chapter")}
    headline["compare"]["worst_iou"] = [(r["page"], r["mask_iou"]) for r in s["worst_mask_iou"]]
    headline["compare"]["worst_diff"] = [(r["page"], r["clean_pct_px_gt8"]) for r in s["worst_clean_diff"]]
for arm in ("P", "R"):
    tr = load(f"transient_{arm}.json")
    if tr:
        headline[f"transient_{arm}"] = {k: tr[k] for k in ("bpp_median", "bpp_max", "bpp_weighted",
                                                           "rss_delta_30calls_mb", "n_boxes")}
    st = load(f"subset_timing_{arm}.json")
    if st:
        headline[f"subset_{arm}"] = {"letter_mask_s": st["timers"]["t"]["letter_mask"],
                                     "prob_in_lm_s": st["timers"]["t"]["ctd_probability_in_lm"],
                                     "png_write_21_s": st["png_write_21_s"]}
stn = load("subset_timing_N.json")
if stn:
    headline["subset_N"] = {"letter_mask_s": stn["timers"]["t"]["letter_mask"],
                            "prob_in_lm_s": stn["timers"]["t"]["ctd_probability_in_lm"],
                            "png_write_21_s": stn["png_write_21_s"]}
dc = load("detect_cache_summary.json")
if dc:
    headline["ep"] = dc.get("ep")
json.dump(headline, open(R / "headline.json", "w"), indent=1)

lines = ["## Shape A fused-post e2e (BB ch.2, runner)", ""]
for arm in ("P", "R"):
    a = headline[arm]
    lines.append(f"- Arm {arm}: wall {a['wall_s']}s, letter_mask {a['timers'].get('letter_mask')}s "
                 f"(post chain {a['post_chain_s']}s), inpaint {a['timers'].get('inpainter_inpaint')}s, "
                 f"peak HWM {a['peak_hwm_mb']}MB, RSS@10/50/100/146 {a['rss_at']}")
if "compare" in headline:
    c = headline["compare"]
    lines.append(f"- Mask IoU min {c['mask_iou_min']:.4f} median {c['mask_iou_median']:.4f}; "
                 f"boxes P/R {c['total_boxes_p']}/{c['total_boxes_r']}; identical cleans {c['pages_identical_clean']}/146")
    lines.append(f"- Worst IoU: {c['worst_iou']}")
    lines.append(f"- Worst clean diff %px>8: {c['worst_diff']}")
for arm in ("P", "R"):
    if f"transient_{arm}" in headline:
        t = headline[f"transient_{arm}"]
        lines.append(f"- Transient {arm}: median {t['bpp_median']:.2f} B/px, max {t['bpp_max']:.2f}, "
                     f"RSS delta 30 calls {t['rss_delta_30calls_mb']}MB")
if "subset_N" in headline and "subset_P" in headline and "subset_R" in headline:
    lines.append(f"- Subset letter_mask: N {headline['subset_N']['letter_mask_s']}s, "
                 f"P {headline['subset_P']['letter_mask_s']}s, R {headline['subset_R']['letter_mask_s']}s")
summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
if summary_path:
    with open(summary_path, "a") as f:
        f.write("\n".join(lines) + "\n")
print("\n".join(lines))
