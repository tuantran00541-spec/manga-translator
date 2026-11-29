from __future__ import annotations

from functools import lru_cache
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
from typing import Any

from app.env_utils import env_choice, env_enabled

OCR_PIPELINE_VERSION = "phase45-v8-live-weights"
OCR_CACHE_FIELDS = (
    "ocr_text",
    "ocr_lang",
    "ocr_source",
    "ocr_engine",
    "ocr_source_revision",
    "ocr_file_revision",
    "ocr_geometry",
    "ocr_crop_signature",
    "ocr_confidence",
    "ocr_model",
    "ocr_orientation",
    "ocr_region_count",
    "ocr_quality",
    "ocr_quality_reason",
    "ocr_coverage",
    "ocr_target_mode",
    "ocr_retry_applied",
)


def file_revision(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


def geometry_signature(box: dict) -> tuple[int, int, int, int]:
    return tuple(int(box.get(key, 0)) for key in ("x1", "y1", "x2", "y2"))


def ocr_crop_signature(box: dict) -> str:
    mask_value = box.get("mask")
    mask_revision = None
    if (
        isinstance(mask_value, str)
        and mask_value
        and not mask_value.startswith(("data:", "@mask:"))
        and len(mask_value) < 512
        and "\n" not in mask_value
    ):
        try:
            mask_revision = file_revision(Path(mask_value))
        except OSError:
            mask_revision = None
    payload = {
        "geometry": geometry_signature(box),
        "mask": mask_value,
        "mask_revision": mask_revision,
        "crop_policy": "mask-page-context-v2",
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@lru_cache(maxsize=8)
def _package_version(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _model_weights_revision(*model_names: str) -> tuple:
    """Identity of the model weight files actually on disk.

    The engine string only pinned the package version, the tier name and the
    environment flags: replacing a model's weights while keeping the same
    name and package version left every cached OCR result valid.
    """
    home = Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or str(Path.home()))
    custom = os.environ.get("PADDLE_PDX_CACHE_HOME")
    roots = tuple(dict.fromkeys((
        *((Path(custom) / "official_models",) if custom else ()),
        home / ".paddlex" / "official_models", home / ".paddleocr",
    )))
    revisions: list[tuple] = []
    for name in model_names:
        for root in roots:
            directory = root / name
            if not directory.is_dir():
                continue
            for child in sorted(directory.rglob("*")):
                if child.is_file():
                    try:
                        revisions.append((name, str(child.resolve()), *file_revision(child)))
                    except OSError:
                        continue
            break
    return tuple(revisions)


def _weights_tag(*model_names: str) -> str:
    weights = _model_weights_revision(*model_names)
    if not weights:
        return "no-local-weights"
    encoded = json.dumps([list(item) for item in weights]).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def engine_identity(lang: str, *, tier: str | None = None, orientation_enabled: bool | None = None,
                    target_mode: str | None = None) -> str:
    normalized = (lang or "").strip().lower()
    tier = (tier or os.getenv("MANGA_PPOCRV6_TIER", "small")).strip().lower()
    if tier not in {"small", "medium"}:
        tier = "small"

    paddle_version = _package_version("paddleocr")
    orientation = "ori-on" if (orientation_enabled if orientation_enabled is not None else env_enabled(
        "MANGA_PPOCRV6_TEXTLINE_ORIENTATION", False
    )) else "ori-off"
    target_mode = target_mode or env_choice(
        "MANGA_OCR_TARGET_SELECTION",
        default="all",
        allowed={"all", "centered"},
    )
    if normalized in {"ko", "korean"}:
        recognition_name = "korean_PP-OCRv5_mobile_rec"
        backend = (
            f"paddleocr:{paddle_version}:ppocrv6-{tier}-det:"
            f"korean-ppocrv5-mobile-rec:{orientation}:target-{target_mode}:"
            "complete-v2:retry-selective"
        )
    else:
        recognition_name = f"PP-OCRv6_{tier}_rec"
        backend = (
            f"paddleocr:{paddle_version}:ppocrv6-{tier}:"
            f"{orientation}:target-{target_mode}:complete-v2:retry-selective"
        )
    weights = _weights_tag(f"PP-OCRv6_{tier}_det", recognition_name)
    return f"{OCR_PIPELINE_VERSION}:{backend}:weights-{weights}"


def clear_ocr_cache(record: dict) -> None:
    for key in OCR_CACHE_FIELDS:
        record.pop(key, None)


def machine_cache_valid(
    box: dict,
    *,
    lang: str,
    engine: str,
    source_revision: int,
    original_revision: tuple[int, int, int],
) -> bool:
    if box.get("ocr_source") != "machine":
        return False
    if box.get("ocr_lang") != lang or box.get("ocr_engine") != engine:
        return False
    try:
        cached_source_revision = int(box.get("ocr_source_revision"))
    except (TypeError, ValueError):
        return False
    if cached_source_revision != int(source_revision):
        return False
    try:
        cached_file_revision = tuple(int(value) for value in box.get("ocr_file_revision", ()))
    except (TypeError, ValueError):
        return False
    if cached_file_revision != tuple(original_revision):
        return False
    try:
        cached_geometry = tuple(int(value) for value in box.get("ocr_geometry", ()))
    except (TypeError, ValueError):
        return False
    return (
        cached_geometry == geometry_signature(box)
        and box.get("ocr_crop_signature") == ocr_crop_signature(box)
    )


def _metadata_value(metadata: Any, key: str, default=None):
    if metadata is None:
        return default
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def stamp_machine_cache(
    box: dict,
    *,
    text: str,
    lang: str,
    engine: str,
    source_revision: int,
    original_revision: tuple[int, int, int],
    metadata: Any = None,
) -> None:
    box["ocr_text"] = text or ""
    box["ocr_lang"] = lang
    box["ocr_source"] = "machine"
    box["ocr_engine"] = engine
    box["ocr_source_revision"] = int(source_revision)
    box["ocr_file_revision"] = [int(value) for value in original_revision]
    box["ocr_geometry"] = list(geometry_signature(box))
    box["ocr_crop_signature"] = ocr_crop_signature(box)

    confidence = _metadata_value(metadata, "confidence")
    if confidence is None:
        box.pop("ocr_confidence", None)
    else:
        try:
            box["ocr_confidence"] = float(confidence)
        except (TypeError, ValueError):
            box.pop("ocr_confidence", None)

    model = str(_metadata_value(metadata, "model", "") or "").strip()
    if model:
        box["ocr_model"] = model
    else:
        box.pop("ocr_model", None)

    orientation = str(_metadata_value(metadata, "orientation", "") or "").strip()
    if orientation:
        box["ocr_orientation"] = orientation
    else:
        box.pop("ocr_orientation", None)

    try:
        region_count = int(_metadata_value(metadata, "region_count", 0) or 0)
    except (TypeError, ValueError):
        region_count = 0
    box["ocr_region_count"] = max(0, region_count)

    quality = str(_metadata_value(metadata, "quality", "unknown") or "unknown").strip().lower()
    box["ocr_quality"] = quality if quality in {"good", "review", "reject"} else "unknown"

    reason = str(_metadata_value(metadata, "quality_reason", "") or "").strip()
    if reason:
        box["ocr_quality_reason"] = reason
    else:
        box.pop("ocr_quality_reason", None)

    coverage = _metadata_value(metadata, "coverage")
    if coverage is None:
        box.pop("ocr_coverage", None)
    else:
        try:
            box["ocr_coverage"] = max(0.0, min(1.0, float(coverage)))
        except (TypeError, ValueError):
            box.pop("ocr_coverage", None)

    target_mode = str(_metadata_value(metadata, "target_mode", "") or "").strip()
    if target_mode in {"all", "centered"}:
        box["ocr_target_mode"] = target_mode
    else:
        box.pop("ocr_target_mode", None)
    box["ocr_retry_applied"] = bool(_metadata_value(metadata, "retry_applied", False))

    text_color = str(_metadata_value(metadata, "text_color", "") or "").strip()
    from app.ocr.visual_metadata import has_raw_color_profile, normalize_color_profile, set_source_color

    color_profile = normalize_color_profile(_metadata_value(metadata, "color_profile"))
    existing_profile = normalize_color_profile(box.get("ocr_color_profile"))
    if has_raw_color_profile(color_profile):
        set_source_color(box, color_profile)
    elif not has_raw_color_profile(existing_profile):
        def _profile_rank(p: dict | None) -> tuple:
            if not p:
                return (0, 0, 0, 0.0)
            return (
                1 if "gradient" in p else 0,
                1 if "glow_color" in p else 0,
                1 if "stroke_color" in p else 0,
                float(p.get("lab_span") or 0.0),
            )
        if text_color:
            box["ocr_text_color"] = text_color
        if color_profile and _profile_rank(color_profile) >= _profile_rank(existing_profile):
            box["ocr_color_profile"] = color_profile
            if not text_color:
                box["ocr_text_color"] = color_profile["fill"]

    font_size = _metadata_value(metadata, "font_size")
    try:
        parsed_font_size = int(round(float(font_size))) if font_size is not None else 0
    except (TypeError, ValueError):
        parsed_font_size = 0
    if parsed_font_size > 0:
        box["ocr_font_size"] = parsed_font_size
    else:
        box.pop("ocr_font_size", None)

    text_region = _metadata_value(metadata, "text_region")
    if isinstance(text_region, dict):
        try:
            x1 = int(text_region["x1"])
            y1 = int(text_region["y1"])
            x2 = int(text_region["x2"])
            y2 = int(text_region["y2"])
        except (KeyError, TypeError, ValueError):
            box.pop("ocr_text_region", None)
        else:
            if x1 < x2 and y1 < y2:
                box["ocr_text_region"] = {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            else:
                box.pop("ocr_text_region", None)
    else:
        box.pop("ocr_text_region", None)
