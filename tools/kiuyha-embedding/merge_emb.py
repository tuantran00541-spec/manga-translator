"""Merge embedding e2e cells + audit into paired gate verdict.

Inputs: cells dir with <arm>-<chapter>/{summary.json,boxes.jsonl,s0_boxes.jsonl,
per_gt.csv,emb_log.json}, audit dir with audit_summary.json + per-arm boxes,
slices dir (for eye JPGs, optional), gt604 + seed0_boxes.json from rig dir.

Paired metrics per arm: lost dialogue (total + per chapter, Kowloon singled),
seed0 false-box survival (11 cases; S4 + S0), FP totals on gate chapters,
fragmentation excess per GT (paired bootstrap CI on E-A), wall detect ratio,
Eoff==A exact-box check, Eshuffle vs A. Gate (pre-registered):
  lost_E <= 16/331 and Kowloon lost not up; false-box reduction >=30% vs A;
  fragmentation reduction (CI excludes 0 on the good side); wall <=1.2x;
  Eoff==A; Eshuffle ~= A. KILL if false reduction <30% or lost up >2.
Eye JPGs: decisive slices (suppressed false-box cases, merge groups, lost
flips) drawn A (red) vs E (green) at full slice resolution.
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import emb_common as ec

HERE = Path(__file__).resolve().parent
F2_DIR = HERE.parent / "kiuyha-f2-e2e"
ARMS = ["A", "E", "Eoff", "Eshuffle"]
CHAPTERS = ["wudang", "sm", "kowloon", "ch124"]


def load_jsonl(path):
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["slice"]] = [tuple(b[:5]) for b in d["boxes"]]
    return out


def seed0_survival(seed0, boxes_by_slice, iou_thr=0.25):
    rows = []
    for c in seed0:
        if c["label"] != "false_box":
            continue
        preds = boxes_by_slice.get((c["chapter"], Path(c["slice"]).stem), [])
        fb = c["first"]
        best = max((ec.iou(fb, p[:4]) for p in preds), default=0.0)
        cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
        center_in = any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in preds)
        rows.append({**c, "best_iou": round(best, 3), "survives": bool(best >= iou_thr or center_in)})
    return rows


def bootstrap_ci(diffs, seed=2, n=4000):
    if not diffs:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    boots = []
    for _ in range(n):
        boots.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    boots.sort()
    return (round(m, 4), round(boots[int(0.025 * n)], 4), round(boots[int(0.975 * n)], 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--audit", default="")
    ap.add_argument("--slices-root", default="", help="dir with <chapter>/ slice images for eye JPGs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--emb-meta", default="")
    args = ap.parse_args()

    cells = Path(args.cells)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt_all = json.loads((F2_DIR / "gt604.json").read_text())
    seed0 = json.loads((HERE / "seed0_boxes.json").read_text())
    gt_text = {}
    gt_dlg = {}
    for g in gt_all:
        if g["label"] == "text":
            gt_text.setdefault((g["chapter"], Path(g["slice"]).stem), []).append(g["box"])
        if g["label"] == "text" and g["subclass"] in ("dialogue", "narration"):
            gt_dlg.setdefault((g["chapter"], Path(g["slice"]).stem), []).append(g["box"])

    arms_present = [a for a in ARMS if any((cells / f"{a}-{c}").exists() for c in CHAPTERS)]
    per_arm = {}
    frag_per_gt = {}   # arm -> {(chapter,slice,gt_i): excess} S4, dialogue GTs
    frag_s0_per_gt = {}
    for arm in arms_present:
        lost = {}
        t_detect = 0.0
        fp_s4 = fp_s0 = 0
        boxes_s4_all, boxes_s0_all = {}, {}
        for ch in CHAPTERS:
            d = cells / f"{arm}-{ch}"
            if not d.exists():
                continue
            summ = json.loads((d / "summary.json").read_text())
            lost[ch] = summ["lost_dialogue"]
            t_detect += summ["t_detect"]
            s4 = load_jsonl(d / "boxes.jsonl")
            s0 = load_jsonl(d / "s0_boxes.jsonl")
            for sl, preds in s4.items():
                boxes_s4_all[(ch, sl)] = preds
                fp_s4 += ec.fp_count(gt_text.get((ch, sl), []), preds)
                for gi, g in enumerate(gt_dlg.get((ch, sl), [])):
                    frag_per_gt.setdefault(arm, {})[(ch, sl, gi)] = \
                        ec.fragmentation_per_gt([g], preds)[0]["excess"]
            for sl, preds in s0.items():
                boxes_s0_all[(ch, sl)] = preds
                fp_s0 += ec.fp_count(gt_text.get((ch, sl), []), preds)
                for gi, g in enumerate(gt_dlg.get((ch, sl), [])):
                    frag_s0_per_gt.setdefault(arm, {})[(ch, sl, gi)] = \
                        ec.fragmentation_per_gt([g], preds)[0]["excess"]
        s0_by_slice = dict(boxes_s0_all)
        s4_by_slice = dict(boxes_s4_all)
        seed_rows_s4 = seed0_survival(seed0, s4_by_slice)
        seed_rows_s0 = seed0_survival(seed0, s0_by_slice)
        per_arm[arm] = {
            "lost_by_chapter": lost, "lost_total": sum(lost.values()),
            "t_detect": round(t_detect, 1), "fp_s4": fp_s4, "fp_s0": fp_s0,
            "seed0_false_survive_s4": sum(r["survives"] for r in seed_rows_s4),
            "seed0_false_survive_s0": sum(r["survives"] for r in seed_rows_s0),
            "seed0_rows_s4": seed_rows_s4,
            "frag_excess_s4": sum(frag_per_gt.get(arm, {}).values()),
            "frag_excess_s0": sum(frag_s0_per_gt.get(arm, {}).values()),
        }

    def paired_frag(a, b, table):
        keys = sorted(set(table.get(a, {})) & set(table.get(b, {})))
        diffs = [table[a][k] - table[b][k] for k in keys]
        return {"n_gt": len(keys), "mean_diff": bootstrap_ci(diffs)[0],
                "ci95": bootstrap_ci(diffs)[1:], "total_diff": int(sum(diffs))}

    # Eoff == A exact check
    eoff_eq = None
    if "A" in arms_present and "Eoff" in arms_present:
        diff_slices = 0
        total_slices = 0
        for ch in CHAPTERS:
            a = load_jsonl(cells / f"A-{ch}" / "boxes.jsonl")
            e = load_jsonl(cells / f"Eoff-{ch}" / "boxes.jsonl")
            for sl in set(a) | set(e):
                total_slices += 1
                ka = sorted((round(b[0]), round(b[1]), round(b[2]), round(b[3])) for b in a.get(sl, []))
                ke = sorted((round(b[0]), round(b[1]), round(b[2]), round(b[3])) for b in e.get(sl, []))
                if ka != ke:
                    diff_slices += 1
        eoff_eq = {"diff_slices": diff_slices, "total_slices": total_slices, "exact": diff_slices == 0}

    audit = {}
    if args.audit and (Path(args.audit) / "audit_summary.json").exists():
        audit = json.loads((Path(args.audit) / "audit_summary.json").read_text())

    A = per_arm.get("A", {})
    E = per_arm.get("E", {})
    # False-box gate: primary = seed0 S4 survival reduction. If production
    # already kills all 11 at S4 (A==0), the S4 ratio is undefined; fall back
    # to S0 survival (the level embedding acts at), then to FP totals. The
    # level used is reported explicitly; S4==0 for both arms is NOT a pass
    # by itself.
    false_red = None
    false_level = None
    if A and E:
        if A["seed0_false_survive_s4"] > 0:
            false_level = "seed0_s4"
            false_red = round((A["seed0_false_survive_s4"] - E["seed0_false_survive_s4"])
                              / A["seed0_false_survive_s4"], 4)
        elif A["seed0_false_survive_s0"] > 0:
            false_level = "seed0_s0"
            false_red = round((A["seed0_false_survive_s0"] - E["seed0_false_survive_s0"])
                              / A["seed0_false_survive_s0"], 4)
        elif A["fp_s4"] > 0:
            false_level = "fp_s4"
            false_red = round((A["fp_s4"] - E["fp_s4"]) / A["fp_s4"], 4)
    wall_ratio = round(E["t_detect"] / A["t_detect"], 3) if A and E and A["t_detect"] else None
    frag_paired = paired_frag("E", "A", frag_per_gt) if A and E else {}
    frag_s0_paired = paired_frag("E", "A", frag_s0_per_gt) if A and E else {}
    kowloon_ok = (E.get("lost_by_chapter", {}).get("kowloon", 0)
                  <= A.get("lost_by_chapter", {}).get("kowloon", 0)) if A and E else None
    lost_ok = (E.get("lost_total", 999) <= 16 and E.get("lost_total", 999) <= A.get("lost_total", 0) + 2
               and kowloon_ok) if A and E else None
    frag_ok = bool(frag_paired and frag_paired["ci95"][1] < 0) if frag_paired else None
    gate = {
        "lost_le16_and_kowloon_ok": lost_ok,
        "false_box_reduction": false_red,
        "false_box_level": false_level,
        "false_box_ge30pct": (false_red is not None and false_red >= 0.30),
        "fragmentation_paired": frag_paired,
        "fragmentation_s0_paired": frag_s0_paired,
        "fragmentation_ci_excludes_0_good": frag_ok,
        "wall_ratio": wall_ratio,
        "wall_le_1_2": (wall_ratio is not None and wall_ratio <= 1.2),
        "eoff_eq_A": eoff_eq,
        "eshuffle_lost": per_arm.get("Eshuffle", {}).get("lost_total"),
        "eshuffle_seed0_s4": per_arm.get("Eshuffle", {}).get("seed0_false_survive_s4"),
    }
    kill = bool(A and E and ((false_red is not None and false_red < 0.30)
                             or E["lost_total"] > A["lost_total"] + 2))
    passed = bool(lost_ok and gate["false_box_ge30pct"] and frag_ok and gate["wall_le_1_2"]
                  and eoff_eq and eoff_eq["exact"])
    verdict = "KILL" if kill else ("PASS" if passed else "FAIL-GATE")
    result = {"verdict": verdict, "per_arm": per_arm, "gate": gate, "audit": audit,
              "emb_meta": json.loads(Path(args.emb_meta).read_text()) if args.emb_meta and Path(args.emb_meta).exists() else {}}
    (out / "verdict.json").write_text(json.dumps(result, indent=1))

    with open(out / "paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "lost_total", "lost_wudang", "lost_sm", "lost_kowloon", "lost_ch124",
                    "seed0_false_s4", "seed0_false_s0", "fp_s4", "fp_s0", "frag_s4", "frag_s0", "t_detect"])
        for arm in arms_present:
            r = per_arm[arm]
            w.writerow([arm, r["lost_total"], r["lost_by_chapter"].get("wudang"), r["lost_by_chapter"].get("sm"),
                        r["lost_by_chapter"].get("kowloon"), r["lost_by_chapter"].get("ch124"),
                        r["seed0_false_survive_s4"], r["seed0_false_survive_s0"], r["fp_s4"], r["fp_s0"],
                        r["frag_excess_s4"], r["frag_excess_s0"], r["t_detect"]])

    lines = [f"# Kiuyha embedding gate verdict: {verdict}", ""]
    for arm in arms_present:
        r = per_arm[arm]
        lines.append(f"- {arm}: lost {r['lost_total']}/331 {r['lost_by_chapter']} · "
                     f"seed0-false S4 {r['seed0_false_survive_s4']}/11 S0 {r['seed0_false_survive_s0']}/11 · "
                     f"FP S4 {r['fp_s4']} S0 {r['fp_s0']} · frag S4 {r['frag_excess_s4']} S0 {r['frag_excess_s0']} · "
                     f"t_detect {r['t_detect']}s")
    lines += ["", f"- false-box reduction ({false_level}): {false_red} (gate >=0.30)",
              f"- lost gate (<=16, Kowloon not up): {lost_ok}",
              f"- fragmentation paired E-A: {frag_paired} (CI<0 good: {frag_ok})",
              f"- wall ratio E/A: {wall_ratio} (gate <=1.2)",
              f"- Eoff==A: {eoff_eq}",
              f"- Eshuffle lost/seed0: {gate['eshuffle_lost']}/{gate['eshuffle_seed0_s4']} (control, expect ~A)"]
    for arm, r in audit.items():
        lines.append(f"- audit {arm}: S4 body r50 {r['audit_body']['S4']['matched']}/371 "
                     f"S0 {r['audit_body']['S0']['matched']}/371 gate {r['wudang_gate_v2_fixed']['gate_iou_pass']}/6")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # ---- eye JPGs ----
    if args.slices_root and "A" in arms_present and "E" in arms_present:
        import cv2

        eye = out / "eye"
        eye.mkdir(exist_ok=True)
        # decisive: seed0 slices + slices with E merges/suppressions + lost flips
        decisive = set()
        for c in seed0:
            if c["label"] == "false_box":
                decisive.add((c["chapter"], c["slice"]))
        for ch in CHAPTERS:
            logp = cells / f"E-{ch}" / "emb_log.json"
            if logp.exists():
                for e in json.loads(logp.read_text()):
                    decisive.add((ch, e["slice"] + ".png"))
        n_eye = 0
        for ch, sl in sorted(decisive):
            stem = Path(sl).stem
            cand_files = list(Path(args.slices_root).rglob(f"{stem}.*"))
            cand_files = [p for p in cand_files if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
            if not cand_files:
                continue
            img = cv2.imread(str(cand_files[0]))
            if img is None:
                continue
            for arm, color in (("A", (0, 0, 255)), ("E", (0, 200, 0))):
                boxes = load_jsonl(cells / f"{arm}-{ch}" / "boxes.jsonl").get(stem, [])
                for b in boxes:
                    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 3)
            for c in seed0:
                if c["chapter"] == ch and Path(c["slice"]).stem == stem:
                    fb = c["first"]
                    cv2.rectangle(img, (fb[0], fb[1]), (fb[2], fb[3]), (255, 0, 255), 4)
            cv2.imwrite(str(eye / f"{ch}-{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            n_eye += 1
            if n_eye >= 24:
                break
        print(f"eye JPGs: {n_eye}", flush=True)


if __name__ == "__main__":
    main()
