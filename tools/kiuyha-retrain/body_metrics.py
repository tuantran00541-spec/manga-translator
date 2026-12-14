"""Body-convention metrics for Kiuyha embedded eval outputs (nextleg rig).

embedded_eval.py scores candidates against the eval pack's letters-tight GT
(371 audit + 6 Wudang gate). Production comparison (dm5-s2+F2) is reported
on body-convention GT: audit_body_gt.json (371 GT, body boxes) and
wudang_gate_gt_v2_fixed.json (6 gate instances, body boxes). This script
re-scores the boxes embedded_eval already saved (boxes_audit.jsonl,
boxes_wudang_gate.jsonl) against the body GT with embedded_eval's own pure
metric functions — no re-detection, numbers directly comparable.

Usage: python tools/kiuyha-retrain/body_metrics.py --eval-root eval-<arm>
Walks <eval-root>/<tag>/ dirs; per tag writes body_metrics.json +
body_metrics.md and appends the md to $GITHUB_STEP_SUMMARY when set.
Tags without boxes files are skipped with a note (partial eval). Exit 0
unless the GT files or metric code are broken (rig error = loud).
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
F2_DIR = HERE.parent / "kiuyha-f2-e2e"


def load_embedded():
    spec = importlib.util.spec_from_file_location(
        "embedded_eval", HERE / "embedded_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_body_gt():
    audit = json.loads((F2_DIR / "audit_body_gt.json").read_text())
    pages = {}
    total = 0
    for page, boxes in audit.items():
        pages[page] = [{"box": tuple(b["body"]), "type": b.get("type", "other")}
                       for b in boxes]
        total += len(boxes)
    assert total == 371, f"body audit GT total {total} != 371 (GT drift?)"
    gate = json.loads((F2_DIR / "wudang_gate_gt_v2_fixed.json").read_text())
    assert len(gate) == 6, f"gate v2-fixed instances {len(gate)} != 6"
    return pages, gate


def score_tag(ee, tag_dir, gt_pages, gate_inst):
    audit_f = tag_dir / "boxes_audit.jsonl"
    gate_f = tag_dir / "boxes_wudang_gate.jsonl"
    if not audit_f.exists() or not gate_f.exists():
        return None
    per_page = {}
    for line in audit_f.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gts = gt_pages[r["page"]]
        per_page[r["page"]] = {
            "S0": ee.audit_stage_metrics([tuple(b) for b in r["S0"]], gts),
            "S4": ee.audit_stage_metrics([tuple(b) for b in r["S4"]], gts),
        }
    audit_body = ee.combine_audit(per_page)
    boxes_by_slice = {}
    for line in gate_f.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        boxes_by_slice[r["unit"]] = [tuple(b) for b in r["boxes"]]
    gate_body = ee.gate_metrics(boxes_by_slice, gate_inst)
    return {"audit_body": audit_body, "wudang_gate_v2_fixed": gate_body}


def fmt_md(tag, res):
    a, g = res["audit_body"], res["wudang_gate_v2_fixed"]
    s0, s4 = a["S0"], a["S4"]
    lines = [
        f"### Body-convention metrics — {tag}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| S0 body recall | {s0['matched']}/371 (covered {s0['covered']}) |",
        f"| S4 body recall | {s4['matched']}/371 (covered {s4['covered']}, boxes {s4['n_pred']}, precision {s4['precision']}) |",
        f"| single/small body S0 / S4 | {s0['single_small']}/13 · {s4['single_small']}/13 |",
        f"| SFX body S4 | {s4['by_type'].get('sfx', {'matched': 0})['matched']}/89 |",
        f"| dialogue body S4 | {s4['by_type'].get('dialogue', {'matched': 0})['matched']}/130 |",
        f"| Wudang gate v2-fixed IoU>=0.5 | {g['gate_iou_pass']}/6 (mean IoU {g['mean_iou']}, shout {g['shout_ious']}) |",
        f"| gate v2-fixed signed area err | mean {g['mean_signed_area_error']} · shout {g['shout_mean_signed_area_error']} |",
        "",
        "| gate v2-fixed instance | IoU | cover | signed area err | conf |",
        "|---|---|---|---|---|",
    ]
    for r in g["rows"]:
        lines.append(f"| {r['slice']} {r['disease']} | {r['iou']} | {r['cover']} | {r['signed_area_error']} | {r['best_conf']} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True,
                    help="eval-<arm> dir containing <tag>/ subdirs")
    args = ap.parse_args()
    ee = load_embedded()
    gt_pages, gate_inst = load_body_gt()
    root = Path(args.eval_root)
    tag_dirs = sorted(d for d in root.iterdir() if d.is_dir()) if root.exists() else []
    if not tag_dirs:
        print(f"body_metrics: no tag dirs under {root} — nothing scored")
        return
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    for tag_dir in tag_dirs:
        res = score_tag(ee, tag_dir, gt_pages, gate_inst)
        if res is None:
            print(f"body_metrics: skip {tag_dir.name} (boxes files missing)")
            continue
        (tag_dir / "body_metrics.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False))
        md = fmt_md(tag_dir.name, res)
        (tag_dir / "body_metrics.md").write_text(md)
        print(md, flush=True)
        if summary_path:
            with open(summary_path, "a") as f:
                f.write(md + "\n")


if __name__ == "__main__":
    main()
