"""Kiuyha S4 gate ablation harness (worker B rig, 2026-12-13).

Runs the 371-GT audit rig (S0=_raw_slice_boxes, S4=detect, conf 0.45) and the
6-instance Wudang gate (detect_slice, conf 0.25; GT v1 letters + v2 body) for
ONE model + ONE gate configuration, with S4 gates disabled by monkeypatch /
module-constant overrides / knob overrides. App source files are never edited;
the app runs from a pinned copy (main@2d160589 == e36930a62 for app/+models/,
the exact code that produced S0 241 -> S4 123 for dm5-s2).

Gate names follow worker A's inventory (gates-inventory.md, G1-G22):
  dedupe(G1) white_display(G2) lineart(G3) rotated_mask/opponent_mask(G4)
  coverage(G6) aux_strict(G7) glyph(G8) largetext(G9) tighten(G10/G17)
  clamp(G11) enhanced_ctd/maskless_score(G12) antijunk(G13) bridge(G14-sub)
  join(G14) split_blocks/split_sideways/split(G15/G16) paper_nms(G18+G22)
  rescue(G19) refine/refine_trim/refine_expand(G20) bubble_masks(G21, geom-neutral)
  braille (adder, context) + S0-stage: overview native_aux packed_rotated
  page_boxes rotated_fallback halves. `aux` in --disable == --aux off.

Usage:
  run_ablation.py --onnx MODEL.onnx --label dm5-s2 [--disable coverage,bridge]
                  [--aux on|off] [--knob mask.reach_rounds=3]
                  [--const kd.MASKLESS_MIN_SCORE=0.25] [--pages cha-000,surv-000]
                  [--skip-gate] [--dump-boxes out/boxes.jsonl] [--out out/x.json]
Env: KIUYHA_ABLATION_DISABLE=a,b  KIUYHA_APP_COPY=path  MANGA_ORT_PROVIDER=cpu
Output JSON: S0/S4 matched+covered+n_pred+precision+by_type, S4_no_proposals
variant, S4 box meta (source_role/mask_source counts), gate v1+v2 per-instance
IoU, stage probe counters (funnel), versions + md5s. One config per process.
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PACK = HERE.parent / "kiuyha-retrain-a" / "pack" / "kiuyha-eval-v1"
GATE_V2 = HERE.parent / "relabel-b" / "wudang_gate_gt_v2.json"
APP_COMMIT = "2d160589df8ce20ea2963470598486ea6ded05e2 (app/ == e36930a62)"


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_embedded_eval(app_copy):
    p = Path(app_copy) / "tools" / "kiuyha-retrain" / "embedded_eval.py"
    spec = importlib.util.spec_from_file_location("embedded_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------- gates
class Gates:
    """Apply gate disables by monkeypatch. Single-config process: no restore."""

    def __init__(self, kd, cm, br, boxes_mod):
        self.kd, self.cm, self.br, self.boxes = kd, cm, br, boxes_mod
        self.applied = []

    def _set(self, obj, name, value, gate):
        assert hasattr(obj, name), f"gate {gate}: {obj.__name__}.{name} missing (API drift?)"
        setattr(obj, name, value)
        self.applied.append(gate)

    def apply(self, name):
        kd, cm, br = self.kd, self.cm, self.br
        det = kd.KiuyhaTextDetector
        if name == "dedupe":  # G1
            self._set(kd, "_dedupe_raw_boxes", lambda boxes, *a, **k: list(boxes), name)
        elif name == "white_display":  # G2
            self._set(kd, "_white_bubble_display_mask", lambda *a, **k: None, name)
        elif name == "lineart":  # G3 sub-gate: CTD outline seed deletion
            self._set(cm, "_line_art", lambda around, seed, at, prob=None: seed, name)
        elif name == "rotated_mask":  # G4
            self._set(kd, "_rotated_letter_mask", lambda *a, **k: None, name)
        elif name == "opponent_mask":  # G4
            self._set(kd, "_opponent_letter_mask", lambda *a, **k: None, name)
        elif name == "mask_swap":  # G4 both
            self.apply("rotated_mask"); self.apply("opponent_mask")
        elif name == "coverage":  # G6: area-diluted coverage gate -> 0
            self._set(kd, "MASKLESS_MIN_COVERAGE", 0.0, name)
        elif name == "aux_strict":  # G7
            self._set(kd, "NATIVE_AUX_STRICT_CONF", 0.0, name)
        elif name == "glyph":  # G8
            self._set(kd, "_passes_glyph_plausibility", lambda *a, **k: True, name)
        elif name == "largetext":  # G9: never enter LARGE_TEXT branch
            self._set(kd, "LARGE_TEXT_MASK_AREA", 10 ** 18, name)
        elif name == "tighten":  # G10/G17
            self._set(kd, "_tighten_box", lambda box, **k: box, name)
        elif name == "clamp":  # G11
            self._set(kd, "_clamp_to_core", lambda box, core: box, name)
        elif name == "enhanced_ctd":  # G12 sub
            self._set(kd, "_enhanced_letter_mask", lambda *a, **k: None, name)
        elif name == "maskless_score":  # G12 sub: 0.5 -> 0.25 (worker A)
            self._set(kd, "MASKLESS_MIN_SCORE", 0.25, name)
        elif name == "antijunk":  # G13
            self._set(kd, "_passes_anti_junk", lambda *a, **k: True, name)
        elif name == "bridge":  # G14 sub: drop bridge suppression, keep spike union
            kd._jigsaw_16spike_join = make_jigsaw(kd, bridge=False)
            self.applied.append(name)
        elif name == "join":  # G14 whole
            self._set(kd, "_join_grown", lambda boxes, *a, **k: list(boxes), name)
        elif name == "split_blocks":  # G15
            self._set(kd, "_split_blocks", lambda box, image=None: [box], name)
        elif name == "split_sideways":  # G16
            self._set(kd, "_split_sideways", lambda box, image=None: [box], name)
        elif name == "split":  # G15+G16
            self.apply("split_blocks"); self.apply("split_sideways")
        elif name == "paper_nms":  # G18+G22 final NMS -> identity
            self._set(kd, "apply_final_nms", lambda boxes, *a, **k: list(boxes), name)
        elif name == "rescue":  # G19 (adder; disabling can only remove boxes)
            self._set(det, "_rescue_boxes", lambda self, image, kept: [], name)
        elif name == "refine":  # G20 whole
            self._set(br, "refine_bubble_boxes", lambda image, boxes: list(boxes), name)
        elif name == "refine_trim":  # G20 trim only
            self._set(br, "trim_bubble_merged_with_outside_sfx", lambda image, box: box, name)
        elif name == "refine_expand":  # G20 expand only
            self._set(br, "expand_truncated_white_bubble", lambda image, box, **k: box, name)
        elif name == "bubble_masks":  # G21 geometry-neutral (speed only)
            self._set(kd, "_attach_bubble_masks", lambda image, boxes: None, name)
        elif name == "braille":  # adder before G1
            self._set(det, "_braille_ui_boxes", lambda self, image, raw: ([], None), name)
        elif name == "overview":  # S0-stage aux pass
            self._set(det, "_overview_boxes", lambda self, image, existing, medium_out=None: [], name)
        elif name == "native_aux":  # S0-stage aux pass
            self._set(det, "_native_aux_boxes", lambda self, image, existing, medium_out=None: [], name)
        elif name == "packed_rotated":  # S0-stage aux pass
            self._set(det, "_packed_rotated_aux_boxes", lambda self, image, existing, medium_out=None: [], name)
        elif name == "page_boxes":  # S0-stage
            self._set(det, "page_boxes", lambda self, image, low_out=None: [], name)
        elif name == "rotated_fallback":  # S0-stage
            self._set(det, "_rotated_boxes", lambda self, image: [], name)
        elif name == "halves":  # S0-stage: force single raw pass in _coarse_boxes
            self._set(det, "halves_plan", lambda self, h, w: None, name)
        elif name == "ctd_gate":  # composite: G6+G8+G13+G12-score+G7 off
            for g in ("coverage", "glyph", "antijunk", "maskless_score", "aux_strict"):
                self.apply(g)
        elif name.startswith("aj"):  # G13 sub-gates: aj1..aj6 disable one sub-gate
            kd._passes_anti_junk = make_antijunk(kd, disable={name})
            self.applied.append(name)
        elif name.startswith("gl_"):  # G8 sub-gates: gl_area/gl_tiny/gl_periodic
            kd._passes_glyph_plausibility = make_glyph(kd, disable={name})
            self.applied.append(name)
        elif name.startswith("nms"):  # G18/G22 final-NMS IoU threshold override (nms10/nms20/nms50)
            thr = int(name[3:]) / 100.0
            orig_nms = self.boxes.apply_final_nms
            kd.apply_final_nms = lambda boxes, iou_threshold=None, _o=orig_nms, _t=thr: _o(boxes, _t)
            self.applied.append(name)
        elif name.startswith("allnms") and "x" in name:  # cross-group plain NMS on all S4 boxes (allnms35x / allnms35xov / allnms35xov35)
            thr = int(name[6:8]) / 100.0
            ovthr = 0.35 if name.endswith("ov35") else (0.5 if name.endswith("ov") else None)
            orig_detect = det.detect
            def _detectx(self_, image, _o=orig_detect, _t=thr, _ov=ovthr):
                out = _o(self_, image)
                kept = []
                for b in sorted(out, key=lambda b: -float(b.confidence)):
                    ba = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
                    kill = False
                    for k in kept:
                        ix = max(0, min(b.x2, k.x2) - max(b.x1, k.x1))
                        iy = max(0, min(b.y2, k.y2) - max(b.y1, k.y1))
                        inter = ix * iy
                        ka = max(1, (k.x2 - k.x1) * (k.y2 - k.y1))
                        if inter / max(1, ba + ka - inter) >= _t:
                            kill = True; break
                        if _ov is not None and inter >= _ov * min(ba, ka):
                            kill = True; break
                    if not kill:
                        kept.append(b)
                return kept
            det.detect = _detectx
            self.applied.append(name)
        elif name.startswith("allnms"):  # apply final NMS to ALL S4 boxes (app applies it only to paper/proposals)
            thr = int(name[6:8]) / 100.0
            ov = name.endswith("ov")
            orig_detect = det.detect
            nms_fn = self.boxes.apply_final_nms
            def _detect(self_, image, _o=orig_detect, _n=nms_fn, _t=thr, _ov=ov):
                out = _n(_o(self_, image), _t)
                if _ov:  # + overlap-share>=0.5 kill vs kept (paper-merge rule, all boxes)
                    kept = []
                    for b in sorted(out, key=lambda b: -float(b.confidence)):
                        ba = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
                        kill = False
                        for k in kept:
                            ix = max(0, min(b.x2, k.x2) - max(b.x1, k.x1))
                            iy = max(0, min(b.y2, k.y2) - max(b.y1, k.y1))
                            ka = max(1, (k.x2 - k.x1) * (k.y2 - k.y1))
                            if ix * iy >= 0.5 * min(ba, ka):
                                kill = True; break
                        if not kill:
                            kept.append(b)
                    out = kept
                return out
            det.detect = _detect
            self.applied.append(name)
        else:
            raise SystemExit(f"unknown gate: {name} (see module docstring)")



_AJ_MARKERS = {
    "aj1": [("if score < 0.66 and fill_box < 0.105", "if False and score < 0.66 and fill_box < 0.105")],
    "aj2": [("if score < 0.85 and _is_periodic_pattern_texture(arr):",
             "if False and score < 0.85 and _is_periodic_pattern_texture(arr):"),
            ("if _is_periodic_circular_ornament(arr, score",
             "if False and _is_periodic_circular_ornament(arr, score")],
    "aj3": [("if max(lbw, lbh) <= 44", "if False and max(lbw, lbh) <= 44")],
    "aj4": [("if score < 0.45 and fill_tight > 0.56", "if False and score < 0.45 and fill_tight > 0.56")],
    "aj5": [('if getattr(box, "mask_source", "") == LOCAL_INK_MASK',
             'if False and getattr(box, "mask_source", "") == LOCAL_INK_MASK')],
    "aj6": [("if score < 0.52 and lbw > 3.2 * lbh", "if False and score < 0.52 and lbw > 3.2 * lbh")],
}
_GL_MARKERS = {
    "gl_area": [("if box_area > DETECTOR_MAX_BOX_AREA_RATIO * img_area and score < 0.75:",
                 "if False and box_area > DETECTOR_MAX_BOX_AREA_RATIO * img_area and score < 0.75:")],
    "gl_tiny": [("if letter_px < 12:", "if False and letter_px < 12:")],
    "gl_periodic": [("if score < 0.85 and _is_periodic_pattern_texture(letters):",
                     "if False and score < 0.85 and _is_periodic_pattern_texture(letters):")],
}


def _rebuild(kd, fn_name, markers_by_gate, disable):
    cache_attr = f"_abl_orig_src_{fn_name}"
    if not hasattr(kd, cache_attr):
        setattr(kd, cache_attr, textwrap.dedent(inspect.getsource(getattr(kd, fn_name))))
    src = getattr(kd, cache_attr)
    done_attr = f"_abl_disabled_subs_{fn_name}"
    done = getattr(kd, done_attr, set()) | set(disable)
    setattr(kd, done_attr, done)
    for g in done:
        assert g in markers_by_gate, f"unknown sub-gate {g}"
        for old_s, new_s in markers_by_gate[g]:
            assert old_s in src, f"sub-gate marker drift: {g}: {old_s[:50]}"
            src = src.replace(old_s, new_s)
    ns = dict(kd.__dict__)
    exec(compile(src, f"<ablation-{fn_name}>", "exec"), ns)
    return ns[fn_name]


def make_antijunk(kd, disable):
    return _rebuild(kd, "_passes_anti_junk", _AJ_MARKERS, disable)


def make_glyph(kd, disable):
    return _rebuild(kd, "_passes_glyph_plausibility", _GL_MARKERS, disable)

def make_jigsaw(kd, bridge=True, probe=None):
    """Rebuild _jigsaw_16spike_join from app-copy source, optionally without
    the bridge-suppression block and/or with a bridge-drop probe counter.
    Fails loud if the pinned source markers drift."""
    src = textwrap.dedent(inspect.getsource(kd._jigsaw_16spike_join))
    start = src.index("    # Superset bridge-box suppression")
    end = src.index("    parent = list(range(n))")
    block = src[start:end]
    assert "drop_bridge" in block and "0.65 * area_j" in block, "bridge block drift"
    if not bridge:
        src = src[:start] + src[end:]
    elif probe is not None:
        src = src.replace("drop_bridge.add(i)",
                          "drop_bridge.add(i); _abl_probe['bridge_drops'] += 1")
        assert "_abl_probe" in src
    ns = dict(kd.__dict__)
    if probe is not None:
        ns["_abl_probe"] = probe
    exec(compile(src, "<ablation-jigsaw>", "exec"), ns)
    return ns["_jigsaw_16spike_join"]


# ------------------------------------------------------------------- probe
def install_probe(kd, cm, br, probe, bridge_enabled):
    def wrap(mod, name, key, count_out=True):
        orig = getattr(mod, name)
        def fn(*a, **k):
            r = orig(*a, **k)
            probe[key + "_calls"] = probe.get(key + "_calls", 0) + 1
            if count_out:
                try:
                    probe[key + "_out"] = probe.get(key + "_out", 0) + len(r)
                except TypeError:
                    pass
            return r
        setattr(mod, name, fn)

    wrap(kd, "_dedupe_raw_boxes", "dedupe")
    wrap(kd, "_join_grown", "join")
    wrap(kd, "_split_blocks", "split_blocks")
    wrap(kd, "_split_sideways", "split_sideways")
    wrap(br, "refine_bubble_boxes", "refine")
    orig_lm = kd.letter_mask
    def lm(*a, **k):
        r = orig_lm(*a, **k)
        probe["letter_mask_calls"] = probe.get("letter_mask_calls", 0) + 1
        mask = r[1]
        if getattr(mask, "size", 0) == 0 or not mask.any():
            probe["letter_mask_empty"] = probe.get("letter_mask_empty", 0) + 1
        return r
    kd.letter_mask = lm
    for name, key in (("_passes_glyph_plausibility", "glyph"), ("_passes_anti_junk", "antijunk")):
        orig = getattr(kd, name)
        def mk(orig, key):
            def fn(*a, **k):
                r = orig(*a, **k)
                probe[key + "_calls"] = probe.get(key + "_calls", 0) + 1
                if r:
                    probe[key + "_pass"] = probe.get(key + "_pass", 0) + 1
                return r
            return fn
        setattr(kd, name, mk(orig, key))
    orig_tb = kd._tighten_box
    def tb(box, **k):
        r = orig_tb(box, **k)
        probe["tighten_calls"] = probe.get("tighten_calls", 0) + 1
        a0 = max(1, (box.x2 - box.x1) * (box.y2 - box.y1))
        a1 = max(1, (r.x2 - r.x1) * (r.y2 - r.y1))
        if a1 < a0:
            probe["tighten_shrunk"] = probe.get("tighten_shrunk", 0) + 1
            probe["tighten_area_ratio_sum"] = probe.get("tighten_area_ratio_sum", 0.0) + a1 / a0
        return r
    kd._tighten_box = tb
    if bridge_enabled:
        probe.setdefault("bridge_drops", 0)
        kd._jigsaw_16spike_join = make_jigsaw(kd, bridge=True, probe=probe)


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--pack", default=str(DEFAULT_PACK))
    ap.add_argument("--app-copy", default=os.environ.get("KIUYHA_APP_COPY", ""))
    ap.add_argument("--aux", choices=("on", "off", "auto"), default="on")
    ap.add_argument("--disable", default=os.environ.get("KIUYHA_ABLATION_DISABLE", ""))
    ap.add_argument("--knob", action="append", default=[], help="name=value, e.g. mask.reach_rounds=3")
    ap.add_argument("--const", action="append", default=[], help="kd|cm|br|boxes.NAME=value")
    ap.add_argument("--conf-audit", type=float, default=0.45)
    ap.add_argument("--conf-gate", type=float, default=0.25)
    ap.add_argument("--pages", default="", help="comma list subset of audit pages (smoke)")
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--s0-only", action="store_true", help="audit S0 only (skip detect/CTD; env diagnostics)")
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--reuse-s0", action="store_true",
                    help="cache _raw_slice_boxes per page so detect() replays it instead of "
                         "re-running raw inference (numerically identical; ~35%% faster)")
    ap.add_argument("--dump-boxes", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    app_copy = args.app_copy or (str(HERE / "app-copy") if (HERE / "app-copy").exists() else "/tmp/abl-app")
    assert (Path(app_copy) / "app" / "detector" / "kiuyha_detector.py").exists(), f"app copy missing: {app_copy}"
    disabled = [g.strip() for g in args.disable.split(",") if g.strip()]
    aux = args.aux
    if "aux" in disabled:
        aux = "off"; disabled.remove("aux")
    os.environ.setdefault("MANGA_ORT_PROVIDER", "cpu")
    if aux == "on":
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(Path(app_copy) / "models" / "kiuyha-tuned-new5.onnx")
    elif aux == "off":
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = "0"
    sys.path.insert(0, str(Path(app_copy).resolve()))

    # knob overrides must land before detector modules read knob() at import
    knobs_applied = {}
    if args.knob:
        import app.knobs as knobs_mod
        for kv in args.knob:
            k, v = kv.split("=", 1)
            assert k in knobs_mod.KNOBS, f"unknown knob {k}"
            old = knobs_mod.KNOBS[k]
            val = type(old.default)(float(v)) if isinstance(old.default, float) else int(float(v))
            knobs_mod.KNOBS[k] = dataclasses.replace(old, default=val)
            knobs_applied[k] = val

    import cv2
    import numpy as np
    import onnxruntime as ort
    import app.detector.kiuyha_detector as kd
    import app.detector.ctd_mask as cm
    import app.detector.bubble_refine as br
    import app.detector.boxes as boxes_mod
    ee = load_embedded_eval(app_copy)

    gates = Gates(kd, cm, br, boxes_mod)
    for g in disabled:
        gates.apply(g)
    consts_applied = {}
    modmap = {"kd": kd, "cm": cm, "br": br, "boxes": boxes_mod}
    for cv_ in args.const:
        lhs, v = cv_.split("=", 1)
        mname, cname = lhs.split(".", 1)
        mod = modmap[mname]
        assert hasattr(mod, cname), f"const {lhs} missing"
        cur = getattr(mod, cname)
        val = type(cur)(float(v)) if isinstance(cur, (int, float)) else v
        setattr(mod, cname, val)
        consts_applied[lhs] = val

    probe = {}
    if not args.no_probe:
        install_probe(kd, cm, br, probe, bridge_enabled="bridge" not in disabled and "join" not in disabled)

    label = args.label or Path(args.onnx).stem
    det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf_audit)
    if args.reuse_s0:
        _orig_raw = det._raw_slice_boxes
        _cache = {}
        def _cached_raw(image, _orig=_orig_raw, _cache=_cache, _det=det):
            # content-hash key: id(image) is reused after gc and collided across
            # same-shape pages (surv-010 replayed surv-000 boxes, round-1 bug)
            key = (image.shape, hashlib.blake2b(image.tobytes(), digest_size=16).digest())
            if key in _cache:
                boxes, low, medium = _cache[key]
                _det._low_cache.value = list(low)
                _det._medium_aux_cache.value = set(medium)
                return list(boxes)
            boxes = _orig(image)
            _cache[key] = (list(boxes),
                           list(getattr(_det._low_cache, "value", []) or []),
                           set(getattr(_det._medium_aux_cache, "value", set()) or set()))
            return boxes
        det._raw_slice_boxes = _cached_raw
    aux_on = getattr(det, "_aux_session", None) is not None
    print(f"[{label}] aux={aux_on} disabled={disabled} knobs={knobs_applied} consts={consts_applied}", flush=True)

    result = {
        "label": label, "onnx": str(args.onnx), "onnx_md5": md5_of(args.onnx),
        "app_copy": str(app_copy), "app_commit": APP_COMMIT,
        "ctd_md5": md5_of(Path(app_copy) / "models" / "ctd_seg.onnx"),
        "aux_model_md5": md5_of(Path(app_copy) / "models" / "kiuyha-tuned-new5.onnx"),
        "aux_on": aux_on, "gates_disabled": disabled, "knobs": knobs_applied,
        "reuse_s0": bool(args.reuse_s0), "s0_only": bool(args.s0_only),
        "consts": consts_applied, "conf_audit": args.conf_audit, "conf_gate": args.conf_gate,
        "versions": {"python": sys.version.split()[0], "cv2": cv2.__version__,
                     "ort": ort.__version__, "numpy": np.__version__},
    }
    t_all = time.perf_counter()
    dump = open(args.dump_boxes, "w") if args.dump_boxes else None

    if not args.skip_audit:
        gt_pages = ee.load_audit_gt(args.pack)
        pages = sorted(gt_pages)
        if args.pages:
            want = [p.strip() for p in args.pages.split(",") if p.strip()]
            pages = [p for p in pages if p in want]
            assert pages, "no audit pages matched --pages"
        per_page, per_page_np, meta_tot = {}, {}, {"by_source_role": {}, "by_mask_source": {}, "n_proposals": 0}
        rows = []
        for page in pages:
            img = cv2.imread(str(Path(args.pack) / "audit" / "pages" / f"{page}.webp"))
            assert img is not None, page
            t0 = time.perf_counter()
            s0 = [tuple(b) for b in det._raw_slice_boxes(img)]
            s4b = [] if args.s0_only else det.detect(img)
            s4 = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in s4b]
            s4_np = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in s4b
                     if getattr(b, "source_role", "") != "text_proposal"]
            for b in s4b:
                r = getattr(b, "source_role", "?"); m = getattr(b, "mask_source", "?")
                meta_tot["by_source_role"][r] = meta_tot["by_source_role"].get(r, 0) + 1
                meta_tot["by_mask_source"][m] = meta_tot["by_mask_source"].get(m, 0) + 1
                if r == "text_proposal":
                    meta_tot["n_proposals"] += 1
            gts = gt_pages[page]
            per_page[page] = {"S0": ee.audit_stage_metrics(s0, gts), "S4": ee.audit_stage_metrics(s4, gts)}
            per_page_np[page] = {"S0": per_page[page]["S0"], "S4": ee.audit_stage_metrics(s4_np, gts)}
            secs = round(time.perf_counter() - t0, 1)
            rows.append({"page": page, "secs": secs,
                         "S0_matched": per_page[page]["S0"]["matched"],
                         "S4_matched": per_page[page]["S4"]["matched"]})
            if dump:
                dump.write(json.dumps({"page": page, "S0": s0, "S4": s4,
                                       "S4_meta": [{"source_role": getattr(b, "source_role", None),
                                                    "mask_source": getattr(b, "mask_source", None),
                                                    "deferred_reason": getattr(b, "deferred_reason", None)}
                                                   for b in s4b]}) + "\n")
            print(f"  {page}: S0 {rows[-1]['S0_matched']} S4 {rows[-1]['S4_matched']} ({secs}s)", flush=True)
        audit = ee.combine_audit(per_page)
        audit_np = ee.combine_audit(per_page_np)
        result["audit"] = audit
        result["audit_S4_no_proposals"] = audit_np["S4"]
        result["s4_box_meta"] = meta_tot
        result["per_page"] = rows
        print(f"[{label}] S0 matched {audit['S0']['matched']} covered {audit['S0']['covered']} | "
              f"S4 matched {audit['S4']['matched']} covered {audit['S4']['covered']} "
              f"prec {audit['S4']['precision']} n_pred {audit['S4']['n_pred']}", flush=True)

    if not args.skip_gate:
        gate_det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf_gate)
        instances_v1 = ee.load_gate_instances(args.pack)
        boxes_by_slice = {}
        for sl in sorted({g["slice"] for g in instances_v1}):
            img = cv2.imread(str(Path(args.pack) / "wudang" / "slices" / f"{sl}.png"))
            assert img is not None, sl
            boxes_by_slice[sl] = [tuple(b) for b in gate_det.detect_slice(img)]
            if dump:
                dump.write(json.dumps({"gate_slice": sl, "boxes": boxes_by_slice[sl]}) + "\n")
        result["gate_v1"] = ee.gate_metrics(boxes_by_slice, instances_v1)
        if GATE_V2.exists():
            v2 = json.loads(GATE_V2.read_text())
            result["gate_v2"] = ee.gate_metrics(boxes_by_slice, v2)
        print(f"[{label}] gate v1 {result['gate_v1']['gate_iou_pass']}/6 "
              f"v2 {result.get('gate_v2', {}).get('gate_iou_pass', '-')}/6", flush=True)

    if dump:
        dump.close()
    if probe.get("tighten_shrunk"):
        probe["tighten_mean_area_ratio"] = round(
            probe["tighten_area_ratio_sum"] / probe["tighten_shrunk"], 4)
    result["probe"] = probe
    result["secs_total"] = round(time.perf_counter() - t_all, 1)
    out = args.out or str(HERE / "out" / f"{label}__{'-'.join(disabled) if disabled else 'baseline'}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"WROTE {out} ({result['secs_total']}s)", flush=True)


if __name__ == "__main__":
    main()
