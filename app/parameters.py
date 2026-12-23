from __future__ import annotations

import os

from app.knobs import knob
from app.runtime_responsiveness import recommended_workers


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return bool(default)
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return bool(default)


def _env_raw(name: str, aliases: tuple[str, ...] = ()) -> str:
    raw = os.getenv(name, "").strip()
    if raw:
        return raw
    for alias in aliases:
        raw = os.getenv(alias, "").strip()
        if raw:
            return raw
    return ""


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    odd: bool = False,
    aliases: tuple[str, ...] = (),
) -> int:
    raw = _env_raw(name, aliases)
    try:
        value = int(raw) if raw else int(default)
    except ValueError:
        value = int(default)
    if minimum is not None:
        value = max(int(minimum), value)
    if maximum is not None:
        value = min(int(maximum), value)
    if odd and value % 2 == 0:
        candidate = value + 1
        if maximum is not None and candidate > maximum:
            candidate = value - 1
        value = max(int(minimum or 1), candidate)
    return int(value)


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    aliases: tuple[str, ...] = (),
) -> float:
    raw = _env_raw(name, aliases)
    try:
        value = float(raw) if raw else float(default)
    except ValueError:
        value = float(default)
    if minimum is not None:
        value = max(float(minimum), value)
    if maximum is not None:
        value = min(float(maximum), value)
    return float(value)


USE_DYNAMIC_LAMA = _env_bool("MANGA_USE_DYNAMIC_LAMA", True)
INPAINT_PRELOAD_ENABLED = _env_bool("MANGA_INPAINT_PRELOAD", True)
INPAINT_PRELOAD_WARMUP_ENABLED = _env_bool(
    "MANGA_INPAINT_PRELOAD_WARMUP", True
)
# Top-5 WHA LaMa canvas shapes (also the first five distinct shapes seen).
INPAINT_PRELOAD_WARM_SHAPES = (
    (160, 192),
    (192, 192),
    (224, 288),
    (224, 224),
    (288, 288),
)
# Each warmed OV shape stays resident (~0.2 GB); cap warm shapes by RAM tier.
INPAINT_PRELOAD_WARM_SHAPES_8GB = 2
INPAINT_PRELOAD_WARM_SHAPES_16GB = 3


def preload_warm_shape_count(memory_gb: float | None) -> int:
    total = len(INPAINT_PRELOAD_WARM_SHAPES)
    if memory_gb is None:
        return total
    if memory_gb <= 8:
        return min(total, INPAINT_PRELOAD_WARM_SHAPES_8GB)
    if memory_gb < 16:
        return min(total, INPAINT_PRELOAD_WARM_SHAPES_16GB)
    return total
FIXED_LAMA_CONCURRENT_INFERENCE = _env_bool(
    "MANGA_FIXED_LAMA_CONCURRENT_INFERENCE", False
)

PIPELINE_DEFAULT_WORKERS = _env_int(
    "MANGA_PIPELINE_DEFAULT_WORKERS", recommended_workers(), minimum=1, maximum=32
)
DOWNLOAD_WORKER_LIMIT = _env_int(
    "MANGA_DOWNLOAD_WORKERS", 4, minimum=1, maximum=8
)
OCR_IMAGE_CACHE_MB = _env_int(
    "MANGA_OCR_IMAGE_CACHE_MB", 128, minimum=0, maximum=1024
)
OCR_JOB_CONCURRENCY_LIMIT = _env_int(
    "MANGA_OCR_JOB_CONCURRENCY_LIMIT", 2, minimum=1, maximum=8
)
OCR_JOB_ACTIVE_LIMIT = _env_int(
    "MANGA_OCR_JOB_ACTIVE_LIMIT", 2, minimum=1, maximum=8
)
FIXED_LAMA_RECYCLE_MEMORY_LIMIT_BYTES = _env_int(
    "MANGA_FIXED_LAMA_RECYCLE_MEMORY_LIMIT_BYTES",
    6 * 1024**3,
    minimum=256 * 1024**2,
    maximum=1024**4,
)

TRANSLATION_CONNECT_TIMEOUT_SECONDS = _env_float(
    "MANGA_TRANSLATION_CONNECT_TIMEOUT_SECONDS", 10.0, minimum=1.0, maximum=300.0
)
TRANSLATION_READ_TIMEOUT_SECONDS = _env_float(
    "MANGA_TRANSLATION_READ_TIMEOUT_SECONDS", 600.0, minimum=1.0, maximum=1800.0
)
REMOTE_CONNECT_TIMEOUT_SECONDS = _env_float(
    "MANGA_REMOTE_CONNECT_TIMEOUT_SECONDS", 30.0, minimum=1.0, maximum=300.0
)
DOWNLOAD_JS_NAVIGATION_TIMEOUT_MS = _env_int(
    "MANGA_DOWNLOAD_JS_NAVIGATION_TIMEOUT_MS", 60000, minimum=1000, maximum=300000
)


DETECTOR_FINAL_NMS_IOU = 0.35
DETECTOR_STABLE_ID_IOU_MIN = 0.50
DETECTOR_MAX_BOX_AREA_RATIO = 0.35

# Cross-group NMS over all S4 detector boxes (replaces legacy dedupe/join/final-NMS).
KIUYHA_F2_ALLNMS_IOU = _env_float(
    "MANGA_KIUYHA_F2_ALLNMS_IOU", 0.35, minimum=0.0, maximum=1.0
)
KIUYHA_F2_ALLNMS_OVERLAP_SHARE = _env_float(
    "MANGA_KIUYHA_F2_ALLNMS_OVERLAP_SHARE", 0.5, minimum=0.0, maximum=1.0
)
DETECTOR_CONFIDENCE_MAX = 0.999998
MANGA_MAX_PAGE_WIDTH = _env_int("MANGA_MAX_PAGE_WIDTH", 2800, minimum=800, maximum=6000, aliases=("MANGA_MANGA_MAX_WIDTH",))
MANGA_DETECTOR_CONFIDENCE = _env_float("MANGA_CONFIDENCE", 0.25, minimum=0.05, maximum=0.95, aliases=("MANGA_MANGA_CONFIDENCE",))
EDITORIAL_STORY_CANDIDATE_CONFIDENCE = 0.70
DETECTOR_NMS_SCORE_FLOOR = 0.05
DETECTION_CONTENT_STD_MIN = 24.0

MASK_DILATE_KERNEL_SIZE = 7
MASK_ADAPTIVE_DILATE_KERNEL_SIZE = 9
MASK_ADAPTIVE_BORDER_STD_THRESHOLD = 18.0
MASK_EXPAND = 8
MANUAL_MASK_THRESHOLD = 10
MANUAL_CONFIDENCE_SENTINEL = 1.0

SLICE_TARGET_HEIGHT = 2400
SLICE_SEARCH_WINDOW = 360
SLICE_MIN_HEIGHT = 800
SLICE_MAX_HEIGHT = 4096
SLICE_SAFE_CUT_BAND = 12
SLICE_FALLBACK_BAND = 18
SLICE_OVERLAP_CONTEXT = 768
SLICE_CONTENT_CANNY_LOW = 30
SLICE_CONTENT_CANNY_HIGH = 120
SLICE_BACKGROUND_DISTANCE = 18
SLICE_CONTENT_SCORE_WEIGHT = 2.0
SLICE_CLOSE_KERNEL_SIZE = 31
SLICE_CONTOUR_MIN_WIDTH = 15
SLICE_CONTOUR_MIN_HEIGHT = 15
SLICE_CONTOUR_PAD_Y = 40
SLICE_FALLBACK_TOLERANCE_RATIO = 0.08

INPAINT_SIZE = 512
DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM = knob("fill.lama_side")
DYNAMIC_LAMA_MAX_SINGLE_CROP_PIXELS = DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM ** 2
DYNAMIC_LAMA_TILE = 512
DYNAMIC_LAMA_TILE_OVERLAP = 128
INPAINT_NATIVE_TILE_ENABLED = True
INPAINT_NATIVE_TILE_EDGE_DENSITY_MIN = 0.055
INPAINT_NATIVE_TILE_MASK_AREA_MIN = 256
INPAINT_CLUSTER_PADDING = knob("fill.cluster_padding")
INPAINT_CROP_PADDING = knob("fill.crop_padding")
INPAINT_CLUSTER_MAX_DIM = knob("fill.cluster_max_dim")
INPAINT_CLUSTER_SPLIT_COUNT = 3
INPAINT_CLUSTER_SPLIT_HEIGHT_FACTOR = 4.0
INPAINT_CLUSTER_LINE_OVERLAP_MIN = 0.5
INPAINT_CLUSTER_GROUP_HEIGHT_FACTOR = 3.0
MANUAL_CROP_PADDING = 72
MANUAL_MIN_DILATION = 9
MANUAL_MAX_DILATION = 15
MANUAL_DILATION_SCALE = 0.025
LAMA_MASK_DILATE_MAX = 25
MANUAL_FEATHER_RADIUS = 3
MANUAL_TILE_OVERLAP = 64
FIXED_LAMA_TILE_ASPECT = 2.0
SMART_FILL_CLEAN_RING_MARGIN = knob("fill.ring_margin")
SMART_FILL_CONTEXT_MARGIN_FACTOR = 3
SMART_FILL_RING_PIXELS_MIN = 32
SMART_FILL_CANNY_LOW = 64
SMART_FILL_CANNY_HIGH = 128
SMART_FILL_WHITE_LEVEL = 215
SMART_FILL_BLACK_LEVEL = 35
SMART_FILL_WHITE_RATIO_MIN = 0.97
SMART_FILL_BLACK_RATIO_MIN = 0.995
SMART_FILL_WHITE_STD_MAX = knob("fill.white_std_max")
SMART_FILL_BLACK_STD_MAX = 2.5
SMART_FILL_MIDTONE_STD_MAX = 5.0
SMART_FILL_FULL_STD_MAX = knob("fill.full_std_max")
SMART_FILL_EDGE_DENSITY_MAX = knob("fill.edge_density_max")
SMART_FILL_BLACK_EDGE_DENSITY_MAX = 0.002
SMART_FILL_CHROMA_STD_MAX = knob("fill.chroma_std_max")
SMART_FILL_MIDTONE_MIN = 30.0
SMART_FILL_MIDTONE_MAX = 220.0
SMART_FILL_SURFACE_SEED_TOL = 24.0
SMART_FILL_SURFACE_RESIDUAL_MAX = 3.0
SMART_FILL_SURFACE_MIN_RANGE = 1.5
SMART_FILL_RING_NEAR_PX = knob("fill.ring_near_px")
SMART_FILL_RING_AGREE = knob("fill.ring_agree")
SMART_FILL_RING_TOLERANCE = knob("fill.ring_tolerance")
FIXED_LAMA_SESSION_MAX_RUNS = 4

MANIFEST_LOCK_TIMEOUT_SECONDS = 90.0
PAGE_LOCK_TIMEOUT_SECONDS = 60.0
STALE_TEMP_MAX_AGE_SECONDS = 3600.0
ORT_INTER_OP_THREADS = 1

OCR_MASK_CROP_PADDING = 12
OCR_MASK_PAGE_CONTEXT_PADDING = 20
OCR_MASK_EDGE_CONTEXT_TRIGGER = 3
OCR_BOX_CROP_PADDING = 20
OCR_REJECT_CONFIDENCE = 0.35
OCR_REVIEW_CONFIDENCE = 0.55
OCR_EN_SCRIPT_MISMATCH_RATIO = 0.50
OCR_UNEXPECTED_LATIN_RATIO = 0.85
OCR_SYMBOL_NOISE_RATIO = 0.45
OCR_PADDLE_MIN_SIDE = 32
OCR_PADDLE_MAX_UPSCALE = 4.0
OCR_CENTERED_SINGLE_LINE_ASPECT = 3.0
OCR_COMPLETENESS_MIN_COVERAGE = 0.70
OCR_COMPLETENESS_EDGE_MARGIN = 3
OCR_SELECTIVE_RETRY = True
OCR_RETRY_CONFIDENCE = 0.80
OCR_RETRY_MAX_PIXELS = 1_500_000
OCR_RETRY_UPSCALE = 1.35
OCR_CENTER_ANCHOR_DISTANCE_MAX = 0.22
OCR_CENTER_BAND_OVERLAP_MIN = 0.30
OCR_CENTER_AXIS_FACTOR = 0.55
OCR_CENTER_DISTANCE_MARGIN = 0.08
OCR_READING_HORIZONTAL_ASPECT = 1.20
OCR_READING_VERTICAL_ASPECT = 0.90
OCR_RUBY_SIZE_FACTOR = 0.72
OCR_MAIN_SIZE_FACTOR = 0.80
OCR_MAIN_SIZE_QUANTILE = 0.75
OCR_MAIN_LINE_ASPECT_MIN = 1.80
OCR_RUBY_OVERLAP_MIN = 0.25
OCR_RUBY_MIN_SIDE = 8.0
OCR_RUBY_DISTANCE_MIN_FACTOR = 0.20
OCR_HORIZONTAL_RUBY_DISTANCE_MAX_FACTOR = 1.20
OCR_VERTICAL_RUBY_DISTANCE_MAX_FACTOR = 1.35
OCR_RUBY_FILTER_MIN_KEEP_DIVISOR = 3
OCR_ROW_TOLERANCE_FACTOR = 0.65
OCR_ROW_SIZE_QUANTILE = 0.60
OCR_ROW_TOLERANCE_MIN = 8.0
OCR_COLUMN_TOLERANCE_FACTOR = 0.85
OCR_COLUMN_TOLERANCE_MIN = 10.0

MIN_FONT_SIZE = 6
RENDER_MIN_READABLE_FONT_SIZE = 12
RENDER_SAFE_CAPTION_EXPANSION = True
RENDER_SAFE_CAPTION_EXPANSION_RATIO = 0.20
MAX_FONT_SIZE = 48
FONT_CACHE_SIZE = 256
RENDER_AUTO_TEXT_DARK_BG_THRESHOLD = 135.0
RENDER_LINE_HEIGHT_FACTOR = 1.18
RENDER_DEFAULT_PADDING = 6
RENDER_PADDING_RATIO_MAX = 0.08
RENDER_AUTO_STROKE_WIDTH = 2
RENDER_STROKE_WIDTH_MAX = 12

# Built-in token prices (USD per 1M tokens), verified 2026-12-21. Single
# source for client-side budget accounting; MANGA_MODEL_PRICES_JSON
# overrides per model. Keys are "provider:model-substring"; the longest
# matching model substring wins. "cache_read" bills cached prompt tokens.
MODEL_PRICE_TABLE = {
    # DeepSeek direct API (api.deepseek.com) published rates.
    "deepseek:deepseek": {"input": 0.14, "output": 0.28, "cache_read": 0.0028},
    # MiniRouter DeepSeek V4.1 Flash builds (verified 2026-12-15 / 2026-12-21).
    "minirouter:deepseek-v4.1-flash-1214": {"input": 0.105, "output": 0.42, "cache_read": 0.0021},
    "minirouter:deepseek-v4.1-flash-1017": {"input": 0.07875, "output": 0.315, "cache_read": 0.001575},
}

REMOTE_CHUNK_BYTES = 64 * 1024
DOWNLOAD_RETRY_ATTEMPTS = 4
DOWNLOAD_RETRY_BACKOFF_SECONDS = 1.0
DOWNLOAD_STATIC_MIN_DECLARED_WIDTH = 240
DOWNLOAD_JS_MIN_IMAGE_WIDTH = 300
DOWNLOAD_JS_MAX_SCROLL_ROUNDS = 30
DOWNLOAD_JS_STABLE_ROUNDS = 3
DOWNLOAD_JS_SCROLL_WAIT_MS = 400

# AI-mode postprocess + visual QC operational limits (single source;
# previously duplicated as literals in postprocess_tools,
# postprocess_audit_routing, and visual_qc).
POSTPROCESS_MAX_TOKENS = _env_int("MANGA_POSTPROCESS_MAX_TOKENS", 8192, minimum=256, maximum=262144)
POSTPROCESS_MAX_TURNS = _env_int("MANGA_POSTPROCESS_MAX_TURNS", 3, minimum=1, maximum=32)
POSTPROCESS_MAX_INSPECT_TURNS = _env_int("MANGA_POSTPROCESS_MAX_INSPECT_TURNS", 2, minimum=0, maximum=16)
POSTPROCESS_MAX_PAGES = _env_int("MANGA_POSTPROCESS_MAX_PAGES", 999, minimum=1, maximum=10000)
POSTPROCESS_READ_TIMEOUT_S = _env_int("MANGA_POSTPROCESS_READ_TIMEOUT_S", 600, minimum=30, maximum=7200)
QC_MAX_SIDE = _env_int("MANGA_QC_MAX_SIDE", 2048, minimum=256, maximum=8192)

# Agent harness step ceiling (single source; profile defaults and the
# session loop both read this).
AGENT_MAX_STEPS = _env_int("MANGA_AGENT_MAX_STEPS", 300, minimum=1, maximum=10000)
