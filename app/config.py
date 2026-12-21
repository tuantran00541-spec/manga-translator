import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "output"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
CACHE_DIR = BASE_DIR / "data" / "cache"


def cache_dir() -> Path:
    """Shared persistent-cache root (P2 caches survive job completion).

    ``MANGA_CACHE_DIR`` overrides the default ``data/cache`` so tests and
    deployments can relocate or isolate the cache without code changes.
    Resolved on every call: the value is read at store-construction time,
    never frozen at import.
    """
    override = os.getenv("MANGA_CACHE_DIR", "").strip()
    return Path(override) if override else CACHE_DIR


def persistent_cache_enabled() -> bool:
    """Kill switch for the P2 persistent caches (default on)."""
    return os.getenv("MANGA_PERSISTENT_CACHE", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def cache_env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, "") or default))
    except ValueError:
        return default


def cache_env_float(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, "") or default))
    except ValueError:
        return default

def _model_path(env_var: str, default_name: str) -> Path:
    override = os.getenv(env_var, "").strip()
    if not override:
        return MODELS_DIR / default_name
    p = Path(override)
    return p if p.is_absolute() else MODELS_DIR / p


KIUYHA_TEXT_MODELS = (
    "kiuyha-tuned-nextleg.onnx",
    "kiuyha-tuned-dm5s2.onnx",
    "kiuyha-tuned-new5.onnx",
)
KIUYHA_TEXT_MODEL = _model_path("MANGA_KIUYHA_MODEL", KIUYHA_TEXT_MODELS[0])
MANGA_TEXT_MODEL = _model_path("MANGA_MANGA_MODEL", "kiuyha-manga-yolo26s.onnx")
MANGA_TEXT_MODEL_URL = os.getenv(
    "MANGA_MANGA_MODEL_URL",
    "https://huggingface.co/Kiuyha/Manga-Bubble-YOLO/resolve/main/onnx/yolo26s.onnx",
).strip()
LAMA_MODEL = _model_path("MANGA_LAMA_MODEL", "lama.onnx")
# Winner step4500 (alpha 1.25 + B-combo baked into the export, opset18 MatMul;
# s40 24.33 parity vs torch, deployed 2026-12-14). The previous dynamic model
# stays as fallback; rollback: MANGA_LAMA_DYNAMIC_MODEL=lama-manga-dynamic.onnx.
LAMA_DYNAMIC_MODEL = _model_path("MANGA_LAMA_DYNAMIC_MODEL", "lama-winner-a125-opset18.onnx")
LAMA_DYNAMIC_FALLBACK_MODEL = _model_path(
    "MANGA_LAMA_DYNAMIC_FALLBACK_MODEL", "lama-manga-dynamic.onnx"
)
CTD_MODEL = _model_path("MANGA_CTD_MODEL", "ctd_seg.onnx")

REQUIRED_MODELS = [KIUYHA_TEXT_MODEL, CTD_MODEL]

DEFAULT_FONT = BASE_DIR / "app" / "static" / "fonts" / "default.ttf"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
RELOAD = os.getenv("RELOAD", "0") == "1"
WORKERS = int(os.getenv("WORKERS", "1"))


def ensure_directories() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, MODELS_DIR, LOGS_DIR, cache_dir()):
        d.mkdir(parents=True, exist_ok=True)


def check_models(comic_format: str | None = None) -> list[str]:
    missing = []
    for path in REQUIRED_MODELS:
        if not path.is_file():
            missing.append(path.name)
    if (
        not LAMA_DYNAMIC_MODEL.is_file()
        and not LAMA_DYNAMIC_FALLBACK_MODEL.is_file()
        and not LAMA_MODEL.is_file()
    ):
        missing.append(LAMA_DYNAMIC_MODEL.name)
    # The manga pipeline refuses the webtoon detector fallback, so a
    # manga-format chapter cannot run without its own detector weights.
    if str(comic_format or "").strip().lower() == "manga" and not MANGA_TEXT_MODEL.is_file():
        missing.append(MANGA_TEXT_MODEL.name)
    return missing
