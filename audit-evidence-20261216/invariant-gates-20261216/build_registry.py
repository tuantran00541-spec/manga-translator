#!/usr/bin/env python3
"""Build Defect Registry (registry.json) from locked sources. No hand-copied numbers:
every count/measurement is parsed from the source files below.

Sources:
  - ~/workspace/p0-eval-lock-20261215/cases.json            (367 P0 cases)
  - ~/workspace/safety-net-design-20261216/census.md        (139 instances, 38 classes)
  - ~/workspace/safety-net-design-20261216/raw-trio/*.csv   (raw/app/net measurements)
  - ~/workspace/bubble-border-fix-20261216/gate/gate*.json  (border survival before/after fix)

Invariants (user order 2026-12-16, "3 hard principles" -> 5 invariant gates):
  I-M1  mask ∩ bubble-border = 0 before clean
  I-C1  residual-gated repair only (clean regions untouchable)
  I-T2  no duplicate text on overlapping boxes
  I-R3  fit failure reports a blocker instead of restoring source text
  I-J1  finish forbidden while any page has clean_revision > render_revision
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

HOME = Path.home()
OUT = HOME / "workspace/invariant-gates-20261216/registry.json"
P0_CASES = HOME / "workspace/p0-eval-lock-20261215/cases.json"
CENSUS = HOME / "workspace/safety-net-design-20261216/census.md"
RAW = HOME / "workspace/safety-net-design-20261216/raw-trio"
GATE_DIR = HOME / "workspace/bubble-border-fix-20261216/gate"

# ---------------------------------------------------------------- invariant map
# census class -> (invariants, out_of_scope_reason or None)
CLASS_MAP = {
    "D01": ([], "Kiuyha miss khung: cần cổng detect/recall riêng, 5 cổng invariant không phủ tầng detect"),
    "D02": ([], "False box Kiuyha: cần cổng precision detect riêng; trong registry đóng vai control FP"),
    "D03": (["I-T2"], None),  # overlap subset; primary=0 in census
    "D04": ([], "Phân loại SFX/shout: chính sách phân loại, không thuộc 5 cổng"),
    "D05": ([], "Sign/logo bị detect thành text: cần routing preserve trước mask, không thuộc 5 cổng"),
    "D06": ([], "Stratum chữ nhỏ/tương phản thấp: bệnh detect/data, không thuộc 5 cổng"),
    "M01": (["I-M1"], None),
    "M02": (["I-M1"], None),
    "M03": (["I-C1"], None),
    "M04": (["I-C1"], None),
    "M05": ([], "Overmask art/sign: I-M1 chỉ phủ viền bubble; overmask art cần cổng mask-precision/preserve riêng"),
    "M06": (["I-C1"], None),
    "M07": (["I-C1"], None),
    "CL01": (["I-C1"], None),
    "CL02": (["I-C1"], None),
    "CL03": (["I-C1"], None),
    "CL04": (["I-C1"], None),
    "CL05": (["I-C1"], None),
    "CL06": (["I-C1"], None),
    "T01": ([], "Mất thoại tầng dịch/detect: không thuộc 5 cổng (riêng mất do render-loss nằm ở A01/I-J1)"),
    "T02": ([], "Dịch sai nghĩa: chất lượng LLM, không thuộc 5 cổng"),
    "T03": (["I-T2"], None),
    "T04": ([], "Chính sách SFX: không thuộc 5 cổng"),
    "T05": ([], "Credits/junk chưa dịch: khoảng trống chính sách, không thuộc 5 cổng"),
    "T06": ([], "Artifact dấu câu: không thuộc 5 cổng"),
    "R01": (["I-R3"], None),
    "R02": (["I-R3"], None),
    "R03": ([], "Sai vị trí/căn lệch: hình học placement, I-R3 chỉ phủ fit-fail->blocker; cần cổng placement riêng"),
    "R04": (["I-T2"], None),
    "R05": (["I-R3"], None),
    "R06": ([], "Font/style: leg zero-font riêng, không thuộc 5 cổng"),
    "A01": (["I-J1"], None),
    "A02": ([], "Manifest-write fatal: cổng độ bền job riêng; I-J1 chỉ phủ quan hệ clean/render revision"),
    "A03": ([], "Render crash đã fix+push: ngoài phạm vi cổng invariant"),
    "A04": ([], "Mất job record/export fail: cổng độ bền job riêng"),
    "A05": ([], "Quota file-count VM: hạ tầng, không thuộc 5 cổng"),
    "A06": ([], "QA mù điểm: chính registry này là thuốc; không phải một trong 5 cổng"),
    "A07": ([], "Lane/relay ops: vận hành, không thuộc 5 cổng"),
    "CLEAN": ([], "Ca sạch control: dùng đo FP, không kỳ vọng cổng nào gắn cờ"),
}

CHAPTER_ALIASES = [
    ("Star", "star"), ("MLR", "mlr"), ("Moonlight", "moonlight"), ("Aoashi", "aoashi"),
    ("Kunon", "kunon"), ("Villainous", "villainous"), ("Busybody", "busybody"),
]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def entry(**kw):
    base = dict(id=None, source=None, granularity=None, chapter=None, slice=None, box=None,
                defect_class=None, invariants_expected=[], out_of_scope_reason=None,
                gt_status=None, control=False, baseline={}, evidence_ref=None, notes="")
    base.update(kw)
    inv, reason = CLASS_MAP.get(base["defect_class"], ([], "class chưa có trong bảng map"))
    if not base["invariants_expected"] and inv:
        base["invariants_expected"] = list(inv)
    if base["out_of_scope_reason"] is None and not base["invariants_expected"]:
        base["out_of_scope_reason"] = reason
    return base


# ---------------------------------------------------------------- P0 (367)
def build_p0():
    cases = json.loads(P0_CASES.read_text())["cases"]
    per_case = {r["id"]: r for r in csv.DictReader(open(RAW / "per_case.csv"))}
    out = []
    for c in cases:
        r = per_case.get(c["id"], {})
        tax = r.get("taxonomy", "")
        mask_rim = fnum(r.get("mask_rim_px")) or 0
        raw_surv = fnum(r.get("raw_surv"))
        raw_ghost = fnum(r.get("raw_ghost_pct"))
        raw_clean = r.get("raw_clean") == "1"
        # defect class from measured taxonomy + stratum
        if raw_clean or tax == "clean":
            cls, gt, ctrl = "CLEAN", "sach", True
        elif tax == "lost_kiuyha":
            cls, gt, ctrl = "D01", "hong", False
        elif tax == "fp_hardneg":
            cls, gt, ctrl = "D02", "sach", True  # no story text to clean: control for FP
        elif tax == "ctd_mask":
            cls, gt, ctrl = ("M04" if c["stratum"] == "glow" else "M03"), "hong", False
        elif tax == "frame_induced":
            cls, gt, ctrl = ("M01" if mask_rim > 0 else "M03"), "hong", False
        elif tax == "lama_prior":
            cls, gt, ctrl = ("CL01" if r.get("raw_gv3_risk") == "1" else "CL02"), "hong", False
        else:  # unclassified_no_oracle / missing row: classify from measurements
            if mask_rim > 0 and raw_surv is not None and raw_surv < 0.95:
                cls = "M01"
            elif raw_ghost is not None and raw_ghost >= 5:
                cls = "CL01"
            elif r.get("lost") == "1":
                cls = "D01"
            else:
                cls = "M03"
            gt, ctrl = "hong", False
        e = entry(
            id=f"p0:{c['id']}", source="p0", granularity="case",
            chapter=c["series"], slice=c["slice"], box=c["box"],
            defect_class=cls, gt_status=gt, control=ctrl,
            baseline={
                "stratum": c["stratum"], "subtype": c.get("subtype"), "taxonomy": tax,
                "ctd_iou": fnum(r.get("ctd_iou")), "lost": r.get("lost"),
                "mask_rim_px": mask_rim, "pred_surv": fnum(r.get("pred_surv")),
                "raw_surv": raw_surv, "raw_ghost_pct": raw_ghost,
                "raw_fringe_pct": fnum(r.get("raw_fringe_pct")),
                "raw_gv3_risk": r.get("raw_gv3_risk"),
                "of_ghost_pct": fnum(r.get("of_ghost_pct")),
                "om_ghost_pct": fnum(r.get("om_ghost_pct")),
                "net_ghost_pct": fnum(r.get("net_ghost_pct")),
                "net_surv": fnum(r.get("net_surv")), "net_applied": r.get("net_applied"),
                "raw_clean": r.get("raw_clean"), "net_clean": r.get("net_clean"),
                "halo_cov": fnum(r.get("halo_cov")),
            },
            evidence_ref=f"p0-eval-lock-20261215/cases.json#{c['id']} + raw-trio/per_case.csv#{c['id']}",
            notes="gt sach khi raw_clean=1 (raw trio sạch end-to-end) hoặc hard_negative không có chữ truyện",
        )
        # secondary invariant: border damage is I-M1 territory regardless of primary class
        if mask_rim > 0 and raw_surv is not None and raw_surv < 0.95 and "I-M1" not in e["invariants_expected"]:
            e["invariants_expected"] = e["invariants_expected"] + ["I-M1"]
            e["out_of_scope_reason"] = None
        out.append(e)
    return out


# ---------------------------------------------------------------- census (139 + A-occurrences)
def parse_census():
    text = CENSUS.read_text()
    classes = []  # (class_id, class_name, primary_count, evidence_cell)
    for line in text.splitlines():
        m = re.match(r"\| ([A-Z]+\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", line)
        if not m:
            continue
        cid, name, primary_cell, evidence = m.group(1), m.group(2).strip(), m.group(3), m.group(4).strip()
        if cid.startswith("A"):
            continue  # A-table has occurrence column, parsed below
        pm = re.search(r"\d+", primary_cell)
        classes.append((cid, name, int(pm.group()) if pm else 0, evidence))
    a_classes = []
    for line in text.splitlines():
        m = re.match(r"\| (A\d+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", line)
        if m:
            pm = re.search(r"\d+", m.group(3))
            a_classes.append((m.group(1), m.group(2).strip(), int(pm.group()) if pm else 0, m.group(4).strip()))
    return classes, a_classes


def extract_instances(evidence, primary):
    """Split an evidence cell into (chapter, slice_ref) mentions; pad to primary count."""
    mentions = []
    for m in re.finditer(r"(Star|MLR|Moonlight|Aoashi|Kunon|Villainous|Busybody)[^;|]{0,60}", evidence):
        seg = m.group(0)
        ch = dict(CHAPTER_ALIASES)[m.group(1)]
        sl = re.search(r"(?:lát|slice|S|p|trang)\s*\.?\s*(\d+)", seg)
        mentions.append((ch, f"slice {sl.group(1)}" if sl else None, seg.strip()))
    # de-dup consecutive identical (chapter, slice)
    ded = []
    for t in mentions:
        if not ded or ded[-1][:2] != t[:2]:
            ded.append(t)
    mentions = ded
    out = mentions[:primary]
    while len(out) < primary:
        out.append((None, None, "instance gộp từ primary count của census (không tách được lát/chapter từ ô bằng chứng)"))
    return out


def build_census():
    classes, a_classes = parse_census()
    out = []
    for cid, name, primary, evidence in classes:
        for i, (ch, sl, seg) in enumerate(extract_instances(evidence, primary), 1):
            out.append(entry(
                id=f"census:{cid}-{i:02d}", source="census", granularity="instance",
                chapter=ch, slice=sl, defect_class=cid, gt_status="hong",
                baseline={"class_name": name, "primary_count_class": primary},
                evidence_ref="safety-net-design-20261216/census.md §3",
                notes=seg[:300],
            ))
    # A01 contributes 1 chapter-level instance to the 139 total (census §2); its
    # occurrence count (5 jobs / 3 chapters) is kept in baseline, not multiplied.
    for cid, name, occ, evidence in a_classes:
        n_instances = 1 if cid == "A01" else occ
        for i in range(1, n_instances + 1):
            out.append(entry(
                id=f"census:{cid}-{i:02d}", source="census",
                granularity="chapter-instance" if cid == "A01" else "occurrence",
                defect_class=cid, gt_status="hong",
                baseline={"class_name": name, "occurrence_count_class": occ,
                          "counts_toward_139": cid == "A01"},
                evidence_ref="safety-net-design-20261216/census.md §3.6",
                notes=evidence[:300],
            ))
    return out, classes, a_classes


# ---------------------------------------------------------------- raw-trio chapter bubbles + slices
def build_raw_trio():
    out = []
    for r in csv.DictReader(open(RAW / "per_bubble.csv")):
        mask_rim = fnum(r.get("mask_rim_px")) or 0
        raw_surv = fnum(r.get("raw_surv"))
        raw_ghost = fnum(r.get("raw_ghost_pct"))
        if r.get("raw_clean") == "1":
            cls, gt, ctrl = "CLEAN", "sach", True
        elif r.get("lost") == "1":
            cls, gt, ctrl = "D01", "hong", False
        elif raw_surv is not None and raw_surv < 0.95:
            cls, gt, ctrl = "M01", "hong", False
        elif raw_ghost is not None and raw_ghost >= 5:
            cls, gt, ctrl = "CL01", "hong", False
        else:
            cls, gt, ctrl = "CL02", "hong", False
        e = entry(
            id=f"raw-trio:bubble:{r['chapter']}:{r['slice']}:{r['box_id']}",
            source="raw-trio", granularity="bubble",
            chapter=r["chapter"], slice=r["slice"], box=r["gt_box"],
            defect_class=cls, gt_status=gt, control=ctrl,
            baseline={
                "semantic_type": r.get("semantic_type"), "lost": r.get("lost"),
                "mask_rim_px": mask_rim, "union_mask_rim_px": fnum(r.get("union_mask_rim_px")),
                "pred_surv": fnum(r.get("pred_surv")), "raw_surv": raw_surv,
                "raw_ghost_pct": raw_ghost, "app_ghost_pct": fnum(r.get("app_ghost_pct")),
                "net_ghost_pct": fnum(r.get("net_ghost_pct")),
                "app_surv": fnum(r.get("app_surv")), "net_surv": fnum(r.get("net_surv")),
                "raw_clean": r.get("raw_clean"), "app_clean": r.get("app_clean"),
                "net_clean": r.get("net_clean"), "rim_chain": r.get("rim_chain"),
            },
            evidence_ref=f"raw-trio/per_bubble.csv#{r['box_id']}",
        )
        if mask_rim > 0 and raw_surv is not None and raw_surv < 0.95 and "I-M1" not in e["invariants_expected"]:
            e["invariants_expected"] += ["I-M1"]
            e["out_of_scope_reason"] = None
        out.append(e)
    for r in csv.DictReader(open(RAW / "per_slice.csv")):
        clean = r.get("raw_slice_clean") == "1"
        e = entry(
            id=f"raw-trio:slice:{r['chapter']}:{r['slice']}",
            source="raw-trio", granularity="slice",
            chapter=r["chapter"], slice=r["slice"],
            defect_class="CLEAN" if clean else "CL01",
            gt_status="sach" if clean else "hong", control=clean,
            baseline={
                "n_frames": r.get("n_frames"), "n_boxes": r.get("n_boxes"),
                "lost_boxes": r.get("lost_boxes"), "fp_frames": r.get("fp_frames"),
                "raw_slice_clean": r.get("raw_slice_clean"),
                "net_slice_clean": r.get("net_slice_clean"),
                "app_slice_clean": r.get("app_slice_clean"),
            },
            evidence_ref=f"raw-trio/per_slice.csv#{r['chapter']}/{r['slice']}",
            notes="slice-level: hỏng/sạch theo raw_slice_clean; class chi tiết nằm ở bubble con" if not clean else "",
        )
        if not clean:
            e["invariants_expected"] = ["I-M1", "I-C1"]
            e["out_of_scope_reason"] = None
        out.append(e)
    return out


# ---------------------------------------------------------------- border-fix gates
def build_gate():
    out = []
    gate = json.loads((GATE_DIR / "gate.json").read_text())
    for r in gate:
        ctrl = r.get("kind") == "control"
        out.append(entry(
            id=f"gate:gate:{r['slice']}:{r['box']}", source="gate", granularity="gate-box",
            chapter="star", slice=f"slice {r['slice']}", box=r["box"],
            defect_class="CLEAN" if ctrl else "M01",
            gt_status="sach" if ctrl else "hong", control=ctrl,
            baseline={"kind": r.get("kind"), "surv_old": r["surv_old"], "surv_new": r["surv_new"],
                      "sector_old": r["sector_old"], "sector_new": r["sector_new"],
                      "ghost_old": r["ghost_old"], "ghost_new": r["ghost_new"]},
            evidence_ref="bubble-border-fix-20261216/gate/gate.json",
        ))
    gate3 = json.loads((GATE_DIR / "gate3.json").read_text())
    for r in gate3:
        ctrl = r["surv_old"] == 1.0 and r["ghost_old"] == 0
        out.append(entry(
            id=f"gate:gate3:{r['slice']}:{r['box']}", source="gate", granularity="gate-box",
            chapter="star", slice=f"slice {r['slice']}", box=r["box"],
            defect_class="CLEAN" if ctrl else "M01",
            gt_status="sach" if ctrl else "hong", control=ctrl,
            baseline={"surv_old": r["surv_old"], "surv_new": r["surv_new"],
                      "sector_old": r["sector_old"], "sector_new": r["sector_new"],
                      "ghost_old": r["ghost_old"], "ghost_new": r["ghost_new"]},
            evidence_ref="bubble-border-fix-20261216/gate/gate3.json",
            notes="control suy ra: surv_old=1.0 và ghost_old=0 (gate3 không có trường kind)",
        ))
    ext = json.loads((GATE_DIR / "gate_extended.json").read_text())
    for r in ext:
        has_rim = r["surv"] is not None
        resid = (r.get("ghost") or {}).get("residual")
        cls = "M01" if has_rim else "CL01"
        out.append(entry(
            id=f"gate:ext:{r['page']}:{r['box']}", source="gate", granularity="gate-box",
            chapter="star", slice=f"page {r['page']}", box=r["box"],
            defect_class=cls, gt_status="hong",
            baseline={"surv": r["surv"], "sector": r["sector"], "ghost_residual": resid,
                      "ghost_letter_ink": (r.get("ghost") or {}).get("letter_ink")},
            evidence_ref="bubble-border-fix-20261216/gate/gate_extended.json",
            notes="surv=null = box không có geometry viền đo được; chỉ đo ghost residual" if not has_rim else "",
        ))
    return out


def main():
    p0 = build_p0()
    census, classes, a_classes = build_census()
    raw = build_raw_trio()
    gate = build_gate()
    entries = p0 + census + raw + gate

    census_primary_sum = sum(p for _, _, p, _ in classes)
    meta = {
        "built": "2026-12-16",
        "sources": {
            "p0": str(P0_CASES), "census": str(CENSUS),
            "raw_trio": str(RAW), "gate": str(GATE_DIR),
        },
        "invariants": {
            "I-M1": "mask ∩ bubble-border = 0 before clean",
            "I-C1": "residual-gated repair only (clean regions untouchable)",
            "I-T2": "no duplicate text on overlapping boxes",
            "I-R3": "fit failure reports blocker instead of restoring source text",
            "I-J1": "finish forbidden while any page clean_revision > render_revision",
        },
        "census_check": {
            "classes_parsed": len(classes) + len(a_classes),
            "primary_sum_3_1_to_3_5": census_primary_sum,
            "plus_A01_chapter_instance": census_primary_sum + 1,
            "census_claimed_total": 139,
        },
        "counts": {
            "total": len(entries),
            "by_source": dict(Counter(e["source"] for e in entries)),
            "by_defect_class": dict(Counter(e["defect_class"] for e in entries)),
            "by_gt_status": dict(Counter(e["gt_status"] for e in entries)),
            "controls": sum(1 for e in entries if e["control"]),
            "by_invariant": dict(Counter(inv for e in entries for inv in e["invariants_expected"])),
            "out_of_scope": sum(1 for e in entries if not e["invariants_expected"]),
        },
    }
    OUT.write_text(json.dumps({"meta": meta, "entries": entries}, ensure_ascii=False, indent=1))
    print(json.dumps(meta["counts"], ensure_ascii=False, indent=1))
    print("census_check:", meta["census_check"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
