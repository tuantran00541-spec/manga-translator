"""CTD ablation AFTER distill — which rescue layers can the student
make removable? (Worker C, 2026-12-14.)

Re-runs the Tier-2 app-stage arm toggles (63 slices: wudang 26 / sm 13 /
ch124 14 / kowloon 10) with the STUDENT CTD as the detector model, plus
the Tier-1 cross-tier arms (multiscale branches, faint, fringe, grow/
reach, plate, edge, line_art) that distill is expected to replace.
Each arm removes ONE layer; the analyzer compares against
baseline_student (all layers on, student CTD) and against the ORIGINAL
ablation verdicts (REPORT-ctd-ablation.md, champion CTD) to classify:

  XOA-DUOC-NHO-DISTILL  was load-bearing with champion, removal now
                        passes every criterion with the student
  VAN-LOAD-BEARING      removal still breaks a criterion
  DA-XOA-TU-TRUOC       already removable before distill (T2-16 halo)
  NO-OP-CHUA-DO         arm does not fire on the 63 slices — no verdict
  CONTRACT              correctness/contract layer — no removal arm;
                        distill does not apply (threshold, dedupe,
                        tighten, GATE60 block-right, ...)
  CANH-BAO-ART          metrics pass but the ghost/halo gain smells
                        like art coverage (mask_px up sharply) — eye
                        decides; never auto-removable

Removal criterion (identical to the original ablation, Worker A §6):
dialogue lost = 0 (Wudang GT covered not worse than baseline_student,
gate6 intact), ghost/blocked/halo/junk not worse (analyzer tolerances:
ghost/halo <= base*1.05+200, blocked/junk not above base), AND cost
drops (leftover regions / lm_calls / mask_px / secs). A layer is only
"removable thanks to distill" if baseline_student itself is sane
(GT >= 25/26, gate6 6/6) — otherwise every verdict is INVALID-BASELINE
and the student must pass eval_distill.py first.

R29 app-stage retention (the deciding R29 measure): with rescue_off,
count rescue29.json boxes that stay alive-covered (IoU>=0.3 alive
match) under the student. Gate >= 28/29, mirroring eval_distill.py's
fixed-box surrogate.

Priority arms (distill targets): rescue_off (T2-13), bridge_off
(T2-10), fringe_off (T1-6), faint_off (T1-3), reach06/outline0/
grow_off (T1-5), prob_10only/prob_025off/prob_15off (T1-1).
Combos run AFTER singles: combo_distill_core, combo_t1_light, and
combo_removed (built from the singles verdicts by the coordinator).

Usage:
  # one arm (GH matrix job per arm, like ctd-ablation-tier2):
  ablation_after_distill.py run --arm baseline_student \
      --ctd-model student.onnx --thr 0.30 --out-dir out/baseline_student
  ablation_after_distill.py run --arm rescue_off ... --out-dir out/rescue_off
  # analyze all arms:
  ablation_after_distill.py analyze out/*/  --rescue29 rescue29.json \
      --out ablation_after_distill.md

Env (GH layout, same as app_stage_ablation.py): CTD_APPCOPY=<pin>,
CTD_EVAL_PKG=<ctd-eval pkg>, CTD_ABLATION_ASSETS=<assets dir>.
"""
from __future__ import annotations
import argparse, json, os, sys, time, types, importlib.util
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
WS = Path.home() / "workspace"
HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("CTD_APPCOPY", HERE / "appcopy-pin"))
PKG = Path(os.environ.get(
    "CTD_EVAL_PKG", WS / "data-phe-20261212/work/ctd-eval-pkg-build"))
_assets_env = os.environ.get("CTD_ABLATION_ASSETS", "")
ASSETS = Path(_assets_env) if _assets_env else None
os.environ.setdefault("MANGA_KIUYHA_MODEL", str(
    ASSETS / "models/k2dark-s2.onnx"
    if ASSETS and (ASSETS / "models/k2dark-s2.onnx").exists()
    else WS / "evidence-opt-round/variants/kiuyha/k2dark-s2.onnx"))
os.environ["MANGA_ORT_INTRA_OP_THREADS"] = "1"
os.environ["MANGA_ORT_CPU_MEM_ARENA"] = "0"
os.environ["MANGA_ORT_MEM_PATTERN"] = "0"

# ------------------------------------------------------------------ arms
# arm -> (layer_id, ops, distill_target?)
ARMS = {
    "baseline_student": ("—", ["noop"], False),
    # distill priority targets
    "rescue_off": ("T2-13", ["rescue_off"], True),
    "bridge_off": ("T2-10", ["bridge_off"], True),
    "fringe_off": ("T1-6", ["fringe_off"], True),
    "faint_off": ("T1-3", ["faint_off"], True),
    "reach06": ("T1-5", ["reach06"], True),
    "reach03": ("T1-5", ["reach03"], True),
    "outline0": ("T1-5", ["outline0"], True),
    "grow_off": ("T1-5", ["grow_off"], True),
    "prune_off": ("T1-5", ["prune_off"], True),
    "prob_10only": ("T1-1", ["prob_10only"], True),
    "prob_025off": ("T1-1", ["prob_025off"], True),
    "prob_15off": ("T1-1", ["prob_15off"], True),
    "prob_max105": ("T1-1", ["prob_max105"], True),
    # remaining T1
    "lineart_off": ("T1-4", ["lineart_off"], False),
    "plate_off": ("T1-8", ["plate_off"], False),
    "edgefrag_off": ("T1-7", ["edgefrag_off"], False),
    "pad0": ("T1-10", ["pad0"], False),
    # T2 (original appstage set)
    "enhanced_off": ("T2-4", ["enhanced_off"], False),
    "opponent_off": ("T2-3", ["opponent_off"], False),
    "rotated_off": ("T2-2", ["rotated_off"], False),
    "chromatic_off": ("T2-5", ["chromatic_off"], False),
    "probes_off": ("T2-2/3/4", ["probes_off"], False),
    "whitebubble_off": ("T2-1", ["whitebubble_off"], False),
    "largetext_off": ("T2-6", ["largetext_off"], False),
    "join_off": ("T2-10", ["join_off"], False),
    "split_off": ("T2-11", ["split_off"], False),
    "waist_off": ("T2-12", ["waist_off"], False),
    "refine_trim_off": ("T2-14", ["refine_trim_off"], False),
    "refine_expand_off": ("T2-14", ["refine_expand_off"], False),
    "refine_merge_off": ("T2-14", ["refine_merge_off"], False),
    "repair_off": ("T2-16", ["repair_off"], False),
    "haloexpand_off": ("T2-16", ["haloexpand_off"], False),
    "dilate_off": ("T2-16", ["dilate_off"], False),
    "leftover1": ("T2-17", ["leftover1"], False),
    "leftover0": ("T2-17", ["leftover0"], False),
    "sweep_off": ("T2-19", ["sweep_off"], False),
    "reclean_off": ("T2-19", ["reclean_off"], False),
    "gate60_revert": ("T2-7/8", ["gate60_revert"], False),
    # combos (run after singles)
    "combo_distill_core": ("T2-13+T2-10+T1-6+T1-3",
                           ["rescue_off", "bridge_off", "fringe_off",
                            "faint_off"], True),
    "combo_t1_light": ("T1-1+T1-5+T1-6",
                       ["prob_025off", "reach06", "fringe_off"], True),
    "combo_dead": ("T2-16+T2-5+T2-12+T2-14",
                   ["haloexpand_off", "chromatic_off", "waist_off",
                    "refine_expand_off"], False),
}

# Original ablation verdicts with champion CTD (REPORT-ctd-ablation.md).
# layer_id -> (verdict, key evidence)
ORIGINAL = {
    "T1-1": ("GIU", "prob_10only +19/+8 seed0, collapse 30 real; "
                    "025off halo+14.3%; 15off collapse 2 real"),
    "T1-2": ("CONTRACT", "threshold defines seed; sweep only"),
    "T1-3": ("GIU", "faint_off collapse SFX 001_72#0"),
    "T1-4": ("GIU", "lineart_off grown +0.5% (screening stop)"),
    "T1-5": ("GIU", "grow/reach/outline: halo +8.9..19.7%, eye borderline"),
    "T1-6": ("GIU", "fringe_off T2: lost 'Nooo!!' 001_24"),
    "T1-7": ("GIU-CHUA-DO", "edgefrag fire 0/604 on rig; needs cut strips"),
    "T1-8": ("GIU", "plate fire 3/60, no gain"),
    "T1-9": ("DA-TAT", "REACH_ROUNDS=0 correct (reach3_on blocks)"),
    "T1-10": ("CONTRACT", "pad/ring/text_size geometry base; pad0 blocks"),
    "T2-1": ("GIU", "whitebubble_off eats character art ch124 001_04"),
    "T2-2": ("GIU", "rotated_off mask collapse sm 019_02"),
    "T2-3": ("GIU", "opponent blocks art-box 001_53; UI unmeasured"),
    "T2-4": ("GIU", "enhanced_off: ghost gain = art flood; loses dark SFX"),
    "T2-5": ("NO-OP-CHUA-DO", "chromatic fire 0/63 slices"),
    "T2-6": ("GIU+RETUNE", "paper saves red display, protect harms white SFX"),
    "T2-7/8": ("CONTRACT", "GATE60 negative control: GT 26->7"),
    "T2-9": ("CONTRACT", "tighten/clamp geometry correctness"),
    "T2-10": ("GIU", "bridge junk gain = credits mega-merge artifact"),
    "T2-11": ("GIU", "split_off halo +9891, lost 8 alive"),
    "T2-12": ("NO-OP-CHUA-DO", "waist fire 0; attach = container contract"),
    "T2-13": ("GIU", "rescue_off: 29 alive lost, all 4 units"),
    "T2-14": ("GIU", "trim_off box bloat kills mask ch124 001_37; "
                     "expand NO-OP; merge blocked+2; punct-skip = product"),
    "T2-15": ("CONTRACT", "logo gate cover/end-card correctness"),
    "T2-16": ("HON-HOP", "haloexpand REMOVABLE (gain~0); repair/dilate GIU"),
    "T2-17": ("GIU", "leftover 0/1 pass: blocked 30->32"),
    "T2-18": ("CONTRACT", "verify = report-only flag"),
    "T2-19": ("GIU", "sweep_off ghost +25800; reclean_off ghost 950k; "
                     "block-right = contract"),
    "T2-20": ("CONTRACT", "manual-edit path, outside chapter flow"),
    "T2-21": ("CONTRACT", "dedupe/NMS correctness; _union_coherent dead"),
}
CONTRACT_LAYERS = {"T1-2", "T1-10", "T2-7/8", "T2-9", "T2-15", "T2-18",
                   "T2-20", "T2-21"}

# Champion baseline reference (63 slices, REPORT-ctd-ablation.md)
CHAMP_BASELINE = {"gt": 26, "gate6": 6, "ghost": 174329, "blocked": 30,
                  "halo": 301539, "junk": 21, "lm": 674,
                  "mask_px": 9753900, "regions": 86}


# ------------------------------------------------------------------ run mode
def _setup_app(ctd_model: str, thr: float):
    os.environ["MANGA_CTD_MODEL"] = ctd_model
    # pin/live compat (same normalisation as eval_distill):
    # the ablation pin lacks V6_CLEAR_CORE_SHARE (live value).
    sys.path.insert(0, str(TREE))
    import app.detector.ctd_mask as _cm
    if not hasattr(_cm, "V6_CLEAR_CORE_SHARE"):
        _cm.V6_CLEAR_CORE_SHARE = 0.015
    if not hasattr(_cm, "REACH_ROUNDS"):
        _cm.REACH_ROUNDS = 0
    sys.path.insert(0, str(TREE))
    if (TREE / "vendor").is_dir():
        sys.path.insert(0, str(TREE / "vendor"))
    if importlib.util.find_spec("loguru") is None:
        stub = types.ModuleType("loguru")

        class _L:
            def __getattr__(self, _):
                return lambda *a, **k: None
        stub.logger = _L()
        sys.modules["loguru"] = stub
    if importlib.util.find_spec("fastapi") is None:
        fa = types.ModuleType("fastapi")

        class H(Exception):
            def __init__(self, status_code=500, detail=None, **k):
                super().__init__(detail)
                self.status_code = status_code
        fa.HTTPException = H
        sys.modules["fastapi"] = fa
    import cv2
    cv2.setNumThreads(1)
    from app.detector import ctd_mask as cm
    from app.detector import mask_builder as mb
    from app.detector import bubble_refine as br
    from app.render import render_gate as rg
    # student decode: app session reads MANGA_CTD_MODEL; seed threshold
    # is the frozen thr from eval_distill (cm.THRESHOLD is read as a
    # module global inside _reach_cut_letters).
    cm.THRESHOLD = thr
    return cv2, cm, mb, br, rg


SHADOW_ARMS = {"gate60_revert": "gate60", "bridge_off": "bridge"}


def _load_kd(arm):
    if arm in SHADOW_ARMS:
        p = HERE / "shadow" / SHADOW_ARMS[arm] / "kiuyha_detector.py"
        assert p.exists(), f"shadow missing: {p} (run make_shadow.py)"
        spec = importlib.util.spec_from_file_location(
            "app.detector.kiuyha_detector", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["app.detector.kiuyha_detector"] = mod
        spec.loader.exec_module(mod)
        return mod
    from app.detector import kiuyha_detector as kd
    return kd


def _make_probability(cm, no025=False, no15=False, max105=False):
    """V6 branch replica with branch toggles (T1-1 ablation). Mirrors
    AppAdapter.components/merged in eval_distill.py; merge threshold is
    cm.THRESHOLD (the frozen student thr)."""
    import numpy as np

    def merged(branch, d):
        if branch in ("strip", "clear"):
            return d["1.0"]
        if branch == "strip15":
            return np.maximum(d["1.0"], d["1.5"])
        if branch == "huge":
            if no025:
                return d["0.5"]
            return cm._merge_coarse_prob(d["0.5"], d["0.25"],
                                         min_coarse=0.45)
        if max105:
            return np.maximum(d["1.0"], d["0.5"])
        p = cm._merge_coarse_prob(d["1.0"], d["0.5"], min_coarse=0.35)
        if branch == "midlarge":
            if no025:
                return p
            return cm._merge_coarse_prob(p, d["0.25"], min_coarse=0.45)
        if branch == "small15":
            return np.maximum(p, d["1.5"])
        return p

    def probability(crop):
        h, w = crop.shape[:2]
        if min(h, w) < 96:
            p1 = cm._prob(crop, 1.0)
            d = {"1.0": p1}
            if not no15 and float((p1 > cm.CORE).mean()) < 0.02 \
                    and max(h, w) <= 1024:
                d["1.5"] = cm._prob(crop, 1.5)
                return merged("strip15", d)
            return p1
        if min(h, w) >= 480 and h * w >= 350_000:
            d = {"0.5": cm._prob(crop, 0.5)}
            if not no025:
                d["0.25"] = cm._prob(crop, 0.25)
            return merged("huge", d)
        p1 = cm._prob(crop, 1.0)
        d = {"1.0": p1}
        mid_large = min(h, w) >= 360 and max(h, w) >= 560
        if not mid_large and float((p1 > cm.CORE).mean()) >= \
                cm.V6_CLEAR_CORE_SHARE:
            return p1
        d["0.5"] = cm._prob(crop, 0.5)
        if mid_large:
            if not no025:
                d["0.25"] = cm._prob(crop, 0.25)
            return merged("midlarge", d)
        p = merged("fuse05", d)
        if not no15 and min(h, w) < 120 and max(h, w) < 320 and \
                float((p > cm.CORE).mean()) < cm.V6_CLEAR_CORE_SHARE:
            d["1.5"] = cm._prob(crop, 1.5)
            return merged("small15", d)
        return p

    return probability


def _grow_no_prune(cm):
    """grow() replica without the prune block (T1-5 prune_off). Copied
    from appcopy-pin ctd_mask.grow minus the further/components prune;
    reads OUTLINE/EDGE and helpers from cm at call time."""
    import cv2
    import numpy as np

    def grow(img, seed, bg, reach):
        reach = min(int(reach), 48)
        if reach < 1 or not seed.any() or len(bg) < 20:
            return seed
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg = bg.astype(np.float32)
        r = max(2, int(reach * cm.OUTLINE))
        start = cv2.dilate(seed.astype(np.uint8),
                           cv2.getStructuringElement(
                               cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
        far = cv2.distanceTransform((~seed).astype(np.uint8),
                                    cv2.DIST_L2, 3) > reach
        extra = lab[far][::7]
        if len(extra) >= 20:
            bg = np.concatenate([bg, extra])
        centers = cm._centres(bg, 6 if len(extra) >= 20 else 4)

        def dist(a):
            return cm._distance(a, centers)

        smooth = np.hypot(
            cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0),
            cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)) < cm.EDGE
        open_ = ((dist(lab.reshape(-1, 3)).reshape(lab.shape[:2])
                  > np.percentile(dist(bg), 90) + 6) & smooth) | seed
        k3 = np.ones((3, 3), np.uint8)
        region = start
        for _ in range(reach):
            nxt = (cv2.dilate(region.astype(np.uint8), k3) > 0) \
                & (open_ | region)
            if (nxt == region).all():
                break
            region = nxt
        return cm._fringe(lab, seed, region, reach)

    return grow


def _grow_outline_only(cm):
    import cv2
    import numpy as np

    def grow_outline(img, seed, bg, reach):
        reach = min(int(reach), 48)
        if reach < 1 or not seed.any():
            return seed
        r = max(2, int(reach * cm.OUTLINE))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        return cv2.dilate(seed.astype(np.uint8), k) > 0

    return grow_outline


CFG = {"leftover_passes": 3, "sweep": True, "reclean": True,
       "repair_ink": True}


def apply_arm(kd, cm, mb, br, ops):
    applied = []
    for op in ops:
        if op == "noop":
            pass
        # T1
        elif op == "faint_off":
            cm._faint_letters = lambda seed, prob: seed
        elif op == "fringe_off":
            cm._fringe = lambda lab, seed, region, reach: region
        elif op == "lineart_off":
            cm._line_art = lambda around, seed, at, prob=None: seed
        elif op == "plate_off":
            cm._plate = lambda *a, **k: None
        elif op == "edgefrag_off":
            cm._edge_fragments = lambda img, seed, grown, size, at_edge: grown
        elif op == "grow_off":
            cm.grow = _grow_outline_only(cm)
        elif op == "prune_off":
            cm.grow = _grow_no_prune(cm)
        elif op == "reach06":
            cm.REACH = 0.6
        elif op == "reach03":
            cm.REACH = 0.3
        elif op == "outline0":
            cm.OUTLINE = 0.0
        elif op == "pad0":
            cm.PAD_SHARE = 0.0
        elif op == "prob_10only":
            cm.probability = lambda img: cm._prob(img, 1.0)
        elif op == "prob_025off":
            cm.probability = _make_probability(cm, no025=True)
        elif op == "prob_15off":
            cm.probability = _make_probability(cm, no15=True)
        elif op == "prob_max105":
            cm.probability = _make_probability(cm, max105=True)
        # T2
        elif op == "enhanced_off":
            kd._enhanced_letter_mask = lambda *a, **k: None
        elif op == "opponent_off":
            kd._opponent_letter_mask = lambda *a, **k: None
        elif op == "rotated_off":
            kd._rotated_letter_mask = lambda *a, **k: None
        elif op == "chromatic_off":
            kd.chromatic_stroke_mask = lambda crop: None
        elif op == "probes_off":
            kd._enhanced_letter_mask = lambda *a, **k: None
            kd._opponent_letter_mask = lambda *a, **k: None
            kd._rotated_letter_mask = lambda *a, **k: None
            kd.chromatic_stroke_mask = lambda crop: None
        elif op == "whitebubble_off":
            kd._white_bubble_display_mask = lambda *a, **k: None
        elif op == "largetext_off":
            kd.isolated_paper_ink = lambda *a, **k: None
            kd.protect_free_text_art = lambda *a, **k: None
        elif op == "rescue_off":
            kd.KiuyhaTextDetector._rescue_boxes = \
                lambda self, img, kept: []
        elif op == "join_off":
            kd._join_grown = lambda boxes, cores=None, image=None: boxes
        elif op == "split_off":
            kd._split_blocks = lambda box, image=None: [box]
            kd._split_sideways = lambda box, image=None: [box]
        elif op == "waist_off":
            kd.split_waist_boxes = lambda boxes, _depth=0: boxes
        elif op == "refine_trim_off":
            br.trim_bubble_merged_with_outside_sfx = \
                lambda image, box: box
        elif op == "refine_expand_off":
            br.expand_truncated_white_bubble = \
                lambda image, box, other_boxes=None: box
        elif op == "refine_merge_off":
            br.merge_same_bubble_boxes = lambda image, boxes: boxes
        elif op == "repair_off":
            CFG["repair_ink"] = False
        elif op == "haloexpand_off":
            mb._expand_bubble_blur_halo = lambda mask, *a, **k: mask
        elif op == "dilate_off":
            mb.adaptive_dilate_mask = lambda mask, *a, **k: mask
        elif op == "leftover1":
            CFG["leftover_passes"] = 1
        elif op == "leftover0":
            CFG["leftover_passes"] = 0
        elif op == "sweep_off":
            CFG["sweep"] = False
        elif op == "reclean_off":
            CFG["reclean"] = False
        elif op in ("gate60_revert", "bridge_off"):
            pass  # shadow module already loaded
        else:
            raise ValueError(op)
        applied.append(op)
    return applied


def run_arm(args):
    import numpy as np
    cv2, cm, mb, br, rg = _setup_app(args.ctd_model, args.thr)
    layer, ops, _tgt = ARMS[args.arm]
    kd = _load_kd(args.arm)

    LM_CALLS = {"n": 0}
    _orig_lm = cm.letter_mask
    _cache = {}

    def _copy_ret(r):
        if isinstance(r, tuple):
            return tuple(a.copy() if isinstance(a, np.ndarray) else a
                         for a in r)
        return r.copy() if isinstance(r, np.ndarray) else r

    def cached_lm(image, box, *, with_letters=False):
        LM_CALLS["n"] += 1
        key = (id(image), tuple(int(v) for v in box), bool(with_letters),
               image.shape)
        if key in _cache:
            return _copy_ret(_cache[key])
        r = _orig_lm(image, box, with_letters=with_letters)
        if len(_cache) < 4000:
            _cache[key] = _copy_ret(r)
        return r

    class LightInpainter:
        def inpaint_mask(self, image, mask, force_lama=False):
            if mask is None or not np.any(mask > 127):
                return image.copy()
            out = image.copy()
            bm = (mask > 127).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(bm, 8)
            for i in range(1, n):
                x, y, w, h, a = (int(v) for v in stats[i])
                if a == 0:
                    continue
                x1, y1 = max(0, x - 28), max(0, y - 28)
                x2, y2 = min(image.shape[1], x + w + 28), \
                    min(image.shape[0], y + h + 28)
                roi = out[y1:y2, x1:x2].copy()
                m = (lab[y1:y2, x1:x2] == i).astype(np.uint8)
                md = cv2.dilate(m, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (7, 7)))
                ring = (cv2.dilate(m, cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (md == 0)
                if np.count_nonzero(ring) > 20:
                    roi[md > 0] = np.median(roi[ring], axis=0).astype(np.uint8)
                roi = cv2.inpaint(roi, md * 255, 3, cv2.INPAINT_TELEA)
                out[y1:y2, x1:x2] = roi
            return out

        def inpaint(self, image, boxes, **kw):
            out = image.copy()
            for b in boxes:
                m = np.zeros(image.shape[:2], np.uint8)
                bm = getattr(b, "mask", None)
                if bm is not None and np.any(bm):
                    y1, x1 = max(0, b.y1), max(0, b.x1)
                    sub = bm[:image.shape[0] - y1, :image.shape[1] - x1]
                    m[y1:y1 + sub.shape[0], x1:x1 + sub.shape[1]] = \
                        (sub > 0).astype(np.uint8) * 255
                out = self.inpaint_mask(out, m)
            return out

    def alive(b):
        return (not getattr(b, "deferred_reason", None)) and \
            bool(getattr(b, "safe_to_inpaint", False)) and \
            int(np.count_nonzero(getattr(b, "letters", []))) > 0

    def halo_px(clean, mask_full):
        if not np.any(mask_full > 127):
            return 0
        m = (mask_full > 127).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        band = (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)
        return int((rg._resid_ink(clean) & band).sum())

    cm.letter_mask = cached_lm
    kd.letter_mask = cached_lm
    applied = apply_arm(kd, cm, mb, br, ops)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    det = kd.KiuyhaTextDetector(os.environ["MANGA_KIUYHA_MODEL"])
    inp = LightInpainter()
    jobs = units_list(args.units.split(","))
    if args.max_slices:
        jobs = jobs[:args.max_slices]
    path = out / "appstage.jsonl"
    done = set()
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["arm"], r["chapter"], r["unit"]))
    print(f"arm={args.arm} layer={layer} ops={applied} cfg={CFG} "
          f"ctd={args.ctd_model} thr={args.thr} slices={len(jobs)} "
          f"done={len(done)}", flush=True)
    with open(path, "a") as f:
        for ch, unit, p in jobs:
            if (args.arm, ch, unit) in done:
                continue
            _cache.clear()
            LM_CALLS["n"] = 0
            img = cv2.imread(str(p))
            if img is None:
                print(f"SKIP missing {p}", flush=True)
                continue
            t0 = time.perf_counter()
            boxes = det.detect(img)
            alive_boxes = [b for b in boxes if alive(b)]
            full_mask = mb.build_mask(img.shape[:2], alive_boxes,
                                      crop_img=img,
                                      repair_ink=CFG["repair_ink"])
            clean = inp.inpaint_mask(img, full_mask)
            regions = 0
            targets = alive_boxes
            for _ in range(CFG["leftover_passes"]):
                leftovers = det.leftover_boxes(clean, targets)
                if not leftovers:
                    break
                regions += len(leftovers)
                clean = inp.inpaint(clean, leftovers)
                targets = leftovers
            recs = []
            for b in boxes:
                rec = {"box": [int(b.x1), int(b.y1), int(b.x2), int(b.y2)],
                       "conf": round(float(getattr(b, "confidence", 0)), 4),
                       "alive": alive(b),
                       "mask_source": getattr(b, "mask_source", None),
                       "deferred_reason": getattr(b, "deferred_reason", None),
                       "safe_to_inpaint": bool(getattr(b, "safe_to_inpaint", False)),
                       "letters_px": int(np.count_nonzero(getattr(b, "letters", []))),
                       "semantic_type": getattr(b, "semantic_type", None)}
                if rec["alive"]:
                    rect = tuple(rec["box"])
                    if CFG["reclean"]:
                        if CFG["sweep"]:
                            clean_b, g, recleaned = rg.gate_and_reclean(
                                img, clean, rect, inp, mask=full_mask)
                        else:
                            clean_b = clean
                            g = rg.ghost_check(img, clean, rect,
                                               mask=full_mask)
                            recleaned = False
                            if not g.ok and g.has_interior and g.real_interior:
                                clean_b = rg.reclean_ghost(clean, g, inp)
                                g = rg.ghost_check(img, clean_b, rect,
                                                   mask=full_mask)
                                recleaned = True
                    else:
                        if CFG["sweep"]:
                            clean_b, _ = rg.sweep_shadow_residue(
                                img, clean, rect, mask=full_mask)
                        else:
                            clean_b = clean
                        g = rg.ghost_check(img, clean_b, rect, mask=full_mask)
                        recleaned = False
                    rec["ghost_px"] = int(g.ghost_px)
                    rec["ghost_ratio"] = round(float(g.ghost_ratio), 4)
                    rec["gate_ok"] = bool(g.ok)
                    rec["blocked"] = not bool(g.ok)
                    rec["recleaned"] = bool(recleaned)
                    bm = np.zeros(img.shape[:2], np.uint8)
                    bmask = getattr(b, "mask", None)
                    if bmask is not None and np.any(bmask):
                        y1, x1 = max(0, b.y1), max(0, b.x1)
                        sub = bmask[:img.shape[0] - y1, :img.shape[1] - x1]
                        bm[y1:y1 + sub.shape[0], x1:x1 + sub.shape[1]] = \
                            (sub > 0).astype(np.uint8) * 255
                    rec["halo_px"] = halo_px(clean_b, bm)
                    rec["mask_px"] = int((bm > 127).sum())
                recs.append(rec)
            r = {"arm": args.arm, "chapter": ch, "unit": unit,
                 "boxes": recs, "leftover_regions": regions,
                 "lm_calls": LM_CALLS["n"],
                 "mask_px_total": int((full_mask > 127).sum()),
                 "secs": round(time.perf_counter() - t0, 1)}
            f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"{ch} {unit}: {len(recs)}b alive={len(alive_boxes)} "
                  f"ghost={sum(x.get('ghost_px', 0) for x in recs)} "
                  f"blocked={sum(1 for x in recs if x.get('blocked'))} "
                  f"{r['secs']}s", flush=True)
    print("ABLATION-AFTER-DISTILL RUN DONE", flush=True)


def units_list(groups):
    jobs = []
    gt_path = (ASSETS / "wudang_instances.json" if ASSETS
               else WS / "data-phe-20261212/kiuyha/wudang_instances.json")
    if "wudang" in groups:
        gt = json.load(open(gt_path))
        slices = sorted({g["slice"] for g in gt} |
                        {"000_00", "001_53", "001_83", "001_100"})
        wu_dir = (ASSETS / "wudang/slices" if ASSETS
                  else WS / "wudang-ch1-diagnostic/slices")
        jobs += [("wudang", s, wu_dir / f"{s}.png") for s in slices]
    if "sm" in groups:
        sm_dir = (ASSETS / "sm/slices" if ASSETS
                  else WS / "pr90-chapter-runs/space-marine-ch1/"
                       "detector-compare-2/scratch/slices")
        for u in ["007_05", "016_00", "023_06", "027_05", "035_01", "036_00",
                  "039_03", "015_02", "019_01", "019_02", "019_03", "023_00",
                  "032_00"]:
            jobs.append(("sm", u, sm_dir / f"{u}.png"))
    if "ch124" in groups:
        man = json.loads((PKG / "manifest.json").read_text())
        seen = {}
        for j in man["ch124"]["jobs"]:
            seen[j["slice"]] = j["img"]
        order = sorted(seen, key=lambda s: (s not in ("001_01.png", "001_37.png"), s))
        jobs += [("ch124", s[:-4], PKG / seen[s]) for s in order[:14]]
    if "kowloon" in groups:
        man = json.loads((PKG / "manifest.json").read_text())
        seen = {}
        for j in man["chapters"]["jobs"]:
            if j.get("chapter") == "kowloon":
                seen[j["slice"]] = j["img"]
        jobs += [("kowloon", s.replace(".json", ""), PKG / seen[s])
                 for s in sorted(seen)[:10]]
    return jobs


# ------------------------------------------------------------------ analyze
def cover_frac(box, others):
    x1, y1, x2, y2 = box[:4]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    rects = []
    for o in others:
        cx1, cy1 = max(o[0], x1), max(o[1], y1)
        cx2, cy2 = min(o[2], x2), min(o[3], y2)
        if cx2 > cx1 and cy2 > cy1:
            rects.append((cx1, cy1, cx2, cy2))
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            continue
        ys = sorted((r[1], r[3]) for r in rects if r[0] <= a and r[2] >= b)
        merged, c0, c1 = 0.0, None, None
        for y0, y1_ in ys:
            if c0 is None:
                c0, c1 = y0, y1_
            elif y0 <= c1:
                c1 = max(c1, y1_)
            else:
                merged += c1 - c0
                c0, c1 = y0, y1_
        if c0 is not None:
            merged += c1 - c0
        total += (b - a) * merged
    return total / area


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def arm_stats(rows_by_key, arm, gt):
    def alive_boxes(ch, unit):
        r = rows_by_key.get((arm, ch, unit))
        return [b["box"] for b in r["boxes"] if b["alive"]] if r else []

    cov = gate = 0
    lost = []
    for g in gt:
        c = cover_frac(g["box"], alive_boxes("wudang", g["slice"]))
        ok = c >= 0.5
        cov += ok
        if g.get("split") == "gate":
            gate += ok
        if not ok:
            lost.append(f"{g['slice']}:{str(g.get('text', ''))[:24]}")
    s = {"gt": cov, "gate6": gate, "lost": lost, "ghost": 0, "halo": 0,
         "blocked": 0, "junk": 0, "regions": 0, "lm": 0, "mask_px": 0,
         "secs": 0.0, "alive": {}, "n_slices": 0}
    for (a, ch, unit), r in rows_by_key.items():
        if a != arm:
            continue
        s["n_slices"] += 1
        s["alive"][ch] = s["alive"].get(ch, 0) + sum(
            1 for b in r["boxes"] if b["alive"])
        s["ghost"] += sum(b.get("ghost_px", 0) for b in r["boxes"])
        s["halo"] += sum(b.get("halo_px", 0) for b in r["boxes"])
        s["blocked"] += sum(1 for b in r["boxes"] if b.get("blocked"))
        s["regions"] += r.get("leftover_regions", 0)
        s["lm"] += r.get("lm_calls", 0)
        s["mask_px"] += r.get("mask_px_total", 0)
        s["secs"] += r.get("secs", 0)
        if unit in ("000_00", "001_53", "001_83", "001_100"):
            s["junk"] += sum(1 for b in r["boxes"] if b["alive"])
    return s


def fire_count(rows_by_key, arm, base_arm="baseline_student"):
    """Boxes whose alive/mask/ghost state changed vs baseline (Worker F
    proxy). fire=0 (modulo +-1px noise) => NO-OP verdict."""
    changed = 0
    for (a, ch, unit), r in rows_by_key.items():
        if a != arm:
            continue
        rb = rows_by_key.get((base_arm, ch, unit))
        if rb is None:
            continue
        base_alive = [b for b in rb["boxes"] if b["alive"]]
        arm_alive = [b for b in r["boxes"] if b["alive"]]
        matched = set()
        for b in arm_alive:
            hit = None
            for j, bb in enumerate(base_alive):
                if j not in matched and iou(b["box"], bb["box"]) >= 0.3:
                    hit = j
                    break
            if hit is None:
                changed += 1
            else:
                matched.add(hit)
                bb = base_alive[hit]
                if (abs(b.get("mask_px", 0) - bb.get("mask_px", 0)) > 50
                        or abs(b.get("ghost_px", 0) - bb.get("ghost_px", 0)) > 50
                        or abs(b.get("halo_px", 0) - bb.get("halo_px", 0)) > 50
                        or b.get("mask_source") != bb.get("mask_source")):
                    changed += 1
        changed += len(base_alive) - len(matched)
        # build_mask-level arms (haloexpand) change the slice mask
        # without changing per-box masks
        if abs(r.get("mask_px_total", 0) - rb.get("mask_px_total", 0)) > 1000:
            changed += 1
    return changed


def removal_fails(s, b, r29_kept=None, arm=None):
    """Original ablation removal criterion vs baseline_student, plus
    the two criteria the original verdicts actually used beyond the
    analyzer table: per-unit alive loss (rescue_off kept on 29 alive
    lost while Wudang GT stayed 26/26) and R29 retention."""
    fails = []
    if s["gt"] < b["gt"]:
        fails.append(f"dialogue_lost={b['gt'] - s['gt']}")
    if s["gate6"] < b["gate6"]:
        fails.append("gate6_worse")
    alive_drop = sum(b["alive"].values()) - sum(s["alive"].values())
    if alive_drop > 3:
        fails.append(f"alive_lost={alive_drop}")
    if arm == "rescue_off" and r29_kept is not None and r29_kept < 28:
        fails.append(f"r29_retention={r29_kept}/29")
    if s["ghost"] > b["ghost"] * 1.05 + 200:
        fails.append("ghost_worse")
    if s["blocked"] > b["blocked"]:
        fails.append("blocked_worse")
    if s["halo"] > b["halo"] * 1.05 + 200:
        fails.append("halo_worse")
    if s["junk"] > b["junk"]:
        fails.append("junk_worse")
    cost = (s["regions"] < b["regions"] or s["lm"] < b["lm"]
            or s["mask_px"] < b["mask_px"] * 0.995
            or s["secs"] < b["secs"] * 0.9)
    if not cost:
        fails.append("no_cost_drop")
    return fails


def classify(arm, s, b, fire, baseline_sane, r29_kept=None):
    layer, _ops, target = ARMS[arm]
    orig = ORIGINAL.get(layer, ("?", ""))[0]
    if arm == "baseline_student":
        return "baseline"
    if layer in CONTRACT_LAYERS:
        return "CONTRACT — khong thuoc distill"
    if not baseline_sane:
        return "INVALID-BASELINE (student baseline chua dat GT>=25/gate6=6)"
    if fire == 0:
        return "NO-OP-CHUA-DO (arm khong fire tren 63 slice)"
    fails = removal_fails(s, b, r29_kept=r29_kept, arm=arm)
    if fails:
        return "VAN-LOAD-BEARING: " + ",".join(fails)
    # metrics pass — guard against the art-flood artifact (enhanced/
    # largetext lesson: ghost improves by covering art)
    if s["mask_px"] > b["mask_px"] * 1.05 and s["ghost"] < b["ghost"]:
        return "CANH-BAO-ART (ghost tot nho mask phinh — eye quyet)"
    if arm == "haloexpand_off":
        return "DA-XOA-TU-TRUOC (removable ca voi champion; gain ~0)"
    if orig.startswith("GIU") or orig.startswith("HON-HOP"):
        return "XOA-DUOC-NHO-DISTILL (pending eye)"
    if orig.startswith("NO-OP"):
        return "XOA-DUOC (fire that, metric qua; truoc day chua do)"
    return "XOA-DUOC (pending eye)"


def r29_retention(rows_by_key, rescue29, arm="rescue_off"):
    """App-stage R29 retention: R29 boxes alive-covered (IoU>=0.3 alive
    match) in the given arm. Deciding measure for retention_R29."""
    kept, lost = 0, []
    for rb in rescue29:
        r = rows_by_key.get((arm, rb["chapter"], rb["unit"]))
        alive = [b["box"] for b in r["boxes"] if b["alive"]] if r else []
        if any(iou(rb["box"], o) >= 0.3 for o in alive):
            kept += 1
        else:
            lost.append(f"{rb['chapter']}/{rb['unit']}#{rb['box']}")
    return kept, lost


def analyze(args):
    rows = []
    for d in args.dirs:
        p = Path(d) / "appstage.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        by[(r["arm"], r["chapter"], r["unit"])] = r
    arms = sorted({r["arm"] for r in rows},
                  key=lambda a: (a != "baseline_student", a))
    gt_path = (ASSETS / "wudang_instances.json" if ASSETS
               else WS / "data-phe-20261212/kiuyha/wudang_instances.json")
    gt = json.load(open(args.gt_lines or gt_path))
    rescue29 = []
    r29_path = Path(args.rescue29) if args.rescue29 else HERE / "rescue29.json"
    if r29_path.exists():
        rescue29 = json.loads(r29_path.read_text())["boxes"]

    stats = {a: arm_stats(by, a, gt) for a in arms}
    b = stats.get("baseline_student")
    baseline_sane = bool(b and b["gt"] >= 25 and b["gate6"] == 6)
    fires = {a: (0 if a == "baseline_student" else fire_count(by, a))
             for a in arms}
    r29_kept, r29_lost = (r29_retention(by, rescue29)
                          if rescue29 and "rescue_off" in arms
                          else (None, []))
    verdicts = {}
    for a in arms:
        verdicts[a] = classify(a, stats[a], b, fires[a], baseline_sane,
                               r29_kept=r29_kept) \
            if b else "NO-BASELINE"
    r29_base_kept, _ = (r29_retention(by, rescue29, "baseline_student")
                        if rescue29 and b else (None, []))

    L = ["# Ablation sau distill — bang lop nao xoa duoc nho distill", ""]
    if b:
        L.append(f"Baseline student: GT {b['gt']}/{len(gt)}, gate6 "
                 f"{b['gate6']}/6, ghost {b['ghost']}, blocked "
                 f"{b['blocked']}, halo {b['halo']}, junk {b['junk']}, "
                 f"regions {b['regions']}, lm {b['lm']}, mask "
                 f"{b['mask_px']:,}. Champion baseline (ablation goc): "
                 f"GT {CHAMP_BASELINE['gt']}/26, ghost "
                 f"{CHAMP_BASELINE['ghost']}, blocked "
                 f"{CHAMP_BASELINE['blocked']}, halo "
                 f"{CHAMP_BASELINE['halo']}, junk {CHAMP_BASELINE['junk']}, "
                 f"lm {CHAMP_BASELINE['lm']}, mask "
                 f"{CHAMP_BASELINE['mask_px']:,}. Baseline sane: "
                 f"{baseline_sane}.")
    if r29_kept is not None:
        L.append(f"R29 app-stage retention (rescue_off, student): "
                 f"**{r29_kept}/29** (baseline_student alive-cover "
                 f"{r29_base_kept}/29; gate >=28). Lost: {r29_lost}")
    L.append("")
    L.append("| arm | lop | muc tieu distill | GT | gate6 | ghost | "
             "blocked | halo | junk | regions | lm | mask_px | fire | "
             "verdict goc (champion) | verdict sau distill |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = stats[a]
        layer, _ops, target = ARMS.get(a, ("?", [], False))
        orig = ORIGINAL.get(layer, ("?", ""))[0]
        L.append(f"| {a} | {layer} | {'CO' if target else ''} | "
                 f"{s['gt']}/{len(gt)} | {s['gate6']}/6 | {s['ghost']} | "
                 f"{s['blocked']} | {s['halo']} | {s['junk']} | "
                 f"{s['regions']} | {s['lm']} | {s['mask_px']:,} | "
                 f"{fires[a]} | {orig} | {verdicts[a]} |")
        if s["lost"]:
            L.append(f"  lost GT: {s['lost']}")
    L.append("")
    L.append("## Lop contract — khong thuoc distill (khong arm go)")
    for layer in sorted(CONTRACT_LAYERS):
        L.append(f"- {layer}: {ORIGINAL[layer][1]}")
    L.append("- T2-12 attach/waist-container, T2-14 punct-skip, T2-19 "
             "quyen chan render: contract (arm waist/trim/merge/sweep "
             "do phan cuu, khong do quyen chan).")
    L.append("")
    L.append("## Cach doc")
    L.append("- XOA-DUOC-NHO-DISTILL chi khi: baseline_student sane, arm "
             "fire>0, moi tieu chi go qua (dialogue lost=0, ghost/blocked/"
             "halo/junk khong do, cost giam), va eye-check xac nhan "
             "(ghost tot nho phu art = CANH-BAO-ART, khong tu dong xoa).")
    L.append("- Lop xoa duoc o singles phai qua combo (combo_removed: "
             "tat tat ca lop xoa duoc cung luc) truoc khi de xuat xoa "
             "khoi code — bai hoc ablation goc: cum 7 lop vo du tung "
             "lop qua.")
    L.append("- NO-OP-CHUA-DO khong phai bang chung xoa: can mau ngoai "
             "63 slice (chromatic: text mau bao hoa/UI; waist: bubble "
             "2-lobe; refine_expand: bubble truncated; edgefrag: strip "
             "cat mep).")
    text = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    payload = {"baseline_sane": baseline_sane,
               "r29_kept": r29_kept, "r29_lost": r29_lost,
               "stats": {a: {k: v for k, v in s.items() if k != "lost"}
                         for a, s in stats.items()},
               "lost": {a: s["lost"] for a, s in stats.items()},
               "fire": fires, "verdicts": verdicts}
    if args.out:
        Path(args.out).with_suffix(".json").write_text(
            json.dumps(payload, indent=1, default=str))
    print("ABLATION-AFTER-DISTILL ANALYZE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--arm", required=True, choices=sorted(ARMS))
    rp.add_argument("--ctd-model", required=True, help="student ONNX")
    rp.add_argument("--thr", type=float, default=0.30,
                    help="frozen student thr from eval_distill run_meta")
    rp.add_argument("--out-dir", required=True)
    rp.add_argument("--units", default="wudang,sm,ch124,kowloon")
    rp.add_argument("--max-slices", type=int, default=0)
    an = sub.add_parser("analyze")
    an.add_argument("dirs", nargs="+")
    an.add_argument("--rescue29", default="")
    an.add_argument("--gt-lines", default="")
    an.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "run":
        run_arm(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
