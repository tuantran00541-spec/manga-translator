#!/usr/bin/env python3
"""Shared harness setup for the Shape A fused-post e2e gate (BB ch.2, 146 slices).

Runs on a fresh runner checkout: all paths derive from this file's location.
Production functions exercised (no app/** edits; monkeypatches are harness-side):
- app.dependencies.pipeline.process_pages (full production clean path)
  -> Pipeline._process_page -> detector.detect (Kiuyha text_boxes ->
     ctd_mask.letter_mask / probability, fallbacks, gates)
  -> Inpainter.inpaint (LaMa + smart fill) + leftover/residual passes
- Kiuyha raw boxes: detector._raw_slice_boxes + _braille_ui_boxes run ONCE,
  cached by image hash, replayed identically in both arms.
Arms: P = MANGA_CTD_RS_POST=0 (Python post, bit-exact kernels on);
      R = fused native post on. Kill switches read per-call in ctd_native.
"""
import hashlib, json, os, resource, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
OUT = Path(os.environ.get("SHAPE_A_E2E_OUT", HERE / "out")).resolve()
CID = {"P": "5a11a001", "R": "5a11a002"}


def setup_env():
    (OUT / "config").mkdir(parents=True, exist_ok=True)
    (OUT / "tmpdir").mkdir(parents=True, exist_ok=True)
    (OUT / "ov-cache").mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "worst").mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CONFIG_HOME"] = str(OUT / "config")
    os.environ["TMPDIR"] = str(OUT / "tmpdir")
    os.environ["MANGA_ORT_OPENVINO_CACHE_DIR"] = str(OUT / "ov-cache")
    os.environ.setdefault("MANGA_KIUYHA_MODEL", "kiuyha-tuned-nextleg.onnx")
    os.environ.setdefault("MANGA_CTD_MODEL", "ctd_seg.onnx")
    os.environ.setdefault("MANGA_LAMA_DYNAMIC_MODEL", "lama-winner-a125-opset18.onnx")
    os.environ["MANGA_LAMA_DM10G"] = "1"
    os.environ["MANGA_ORT_CPU_MEM_ARENA"] = "0"
    os.environ["MANGA_ORT_MEM_PATTERN"] = "0"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def hwm_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def ru_maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def img_key(image):
    h = hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest()
    return f"{image.shape[0]}x{image.shape[1]}:{h}"


def ep_info():
    import onnxruntime as ort
    return {"ort_version": ort.__version__,
            "available_providers": ort.get_available_providers()}


class Timers:
    def __init__(self):
        self.t = {}
        self.n = {}
        self.extra = {}

    def wrap(self, obj, name, key=None, count_none_as=None):
        key = key or name
        orig = getattr(obj, name)
        self.t.setdefault(key, 0.0)
        self.n.setdefault(key, 0)

        def fn(*a, **kw):
            t0 = time.perf_counter()
            r = orig(*a, **kw)
            self.t[key] += time.perf_counter() - t0
            self.n[key] += 1
            if count_none_as and r is None:
                self.extra[count_none_as] = self.extra.get(count_none_as, 0) + 1
            return r

        setattr(obj, name, fn)
        return orig

    def snapshot(self):
        return {"t": {k: round(v, 3) for k, v in self.t.items()},
                "n": dict(self.n), "extra": dict(self.extra)}


def install_timers():
    """Patch timers on letter_mask/probability/post/inpaint/png paths."""
    from app.detector import ctd_mask, ctd_native, kiuyha_detector
    from app.inpaint.lama_inpainter import Inpainter
    from app import image_io, page_processing, pipeline as pipeline_mod, pipeline_masks

    tm = Timers()
    state = {"lm_depth": 0}
    tm.t["ctd_probability_in_lm"] = 0.0
    tm.t["ctd_probability_out_lm"] = 0.0
    orig_prob = ctd_mask.probability
    tm.t["ctd_probability"] = 0.0
    tm.n["ctd_probability"] = 0

    def prob(*a, **kw):
        t0 = time.perf_counter()
        r = orig_prob(*a, **kw)
        dt = time.perf_counter() - t0
        tm.t["ctd_probability"] += dt
        tm.n["ctd_probability"] += 1
        tm.t["ctd_probability_in_lm" if state["lm_depth"] else "ctd_probability_out_lm"] += dt
        return r

    ctd_mask.probability = prob
    kiuyha_detector.probability = prob
    tm.wrap(ctd_native, "post", "ctd_post_native", count_none_as="post_fallback_none")
    tm.wrap(ctd_native, "blob_pack", "blob_pack", count_none_as="blob_none")
    tm.wrap(ctd_native, "merge_coarse", "merge_coarse", count_none_as="merge_none")
    tm.wrap(ctd_native, "distance", "distance", count_none_as="distance_none")
    tm.wrap(ctd_native, "png_bytes", "png_bytes_native", count_none_as="png_none")
    orig_lm = ctd_mask.letter_mask
    tm.t["letter_mask"] = 0.0
    tm.n["letter_mask"] = 0

    def lm(*a, **kw):
        state["lm_depth"] += 1
        t0 = time.perf_counter()
        try:
            r = orig_lm(*a, **kw)
        finally:
            state["lm_depth"] -= 1
        tm.t["letter_mask"] += time.perf_counter() - t0
        tm.n["letter_mask"] += 1
        return r

    ctd_mask.letter_mask = lm
    kiuyha_detector.letter_mask = lm
    tm.wrap(Inpainter, "inpaint", "inpainter_inpaint")
    tm.wrap(image_io, "write_image", "write_image")
    page_processing.write_image = image_io.write_image
    pipeline_masks.write_image = image_io.write_image
    tm.wrap(image_io, "encode_mask", "encode_mask")
    page_processing.encode_mask = image_io.encode_mask
    pipeline_mod._encode_mask = image_io.encode_mask
    return tm


def install_box_cache(detector, cache):
    """Replay cached Kiuyha raw boxes by image hash; live-call on miss (seam strips)."""
    stats = {"hits": 0, "misses": 0}
    orig_raw = detector._raw_slice_boxes
    orig_braille = detector._braille_ui_boxes

    def raw(image):
        k = img_key(image)
        ent = cache.get(k)
        if ent is None:
            stats["misses"] += 1
            found = orig_raw(image)
            cache[k] = {
                "raw": [list(b) for b in found],
                "low": [list(b) for b in (getattr(detector._low_cache, "value", None) or [])],
                "medium_aux": [list(b) for b in (getattr(detector._medium_aux_cache, "value", None) or set())],
                "braille": None,
            }
            return found
        stats["hits"] += 1
        detector._low_cache.value = [tuple(b) for b in ent["low"]]
        detector._medium_aux_cache.value = {tuple(b) for b in ent["medium_aux"]}
        return [tuple(b) for b in ent["raw"]]

    def braille(image, existing):
        k = img_key(image)
        ent = cache.get(k)
        if ent is not None and ent.get("braille") is not None:
            return [tuple(b) for b in ent["braille"]], None
        rec, canvas = orig_braille(image, existing)
        if ent is not None:
            ent["braille"] = [list(b) for b in rec]
        return rec, canvas

    detector._raw_slice_boxes = raw
    detector._braille_ui_boxes = braille
    return stats


def load_cache():
    p = OUT / "results" / "boxes_cache.json"
    if p.exists():
        return json.load(open(p))
    return {}


def save_cache(cache):
    json.dump(cache, open(OUT / "results" / "boxes_cache.json", "w"))
