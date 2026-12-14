"""Format-isolated translation pipelines and configuration contracts.

Each comic format (`manhwa` webtoon vs future `manga` single/spread RTL)
owns an explicit `PipelineProfile` and `DetectorProfile` so changes to one
pipeline cannot leak into or regress another.
"""
from __future__ import annotations

from app.pipelines.manga import (
    MANGA_DETECTOR_PROFILE,
    MANGA_PROFILE,
    MangaTextDetector,
    detect_comic_format_from_images,
    ingest_manga_pages,
    resolve_manga_model_path,
)
from app.pipelines.manhwa import MANHWA_DETECTOR_PROFILE, MANHWA_PROFILE
from app.pipelines.spec import (
    ALLOWED_COMIC_FORMATS,
    COMIC_FORMAT_AUTO,
    COMIC_FORMAT_MANGA,
    COMIC_FORMAT_MANHWA,
    DEFAULT_COMIC_FORMAT,
    DetectorProfile,
    PipelineProfile,
    normalize_comic_format,
)

PIPELINE_PROFILES: dict[str, PipelineProfile] = {
    COMIC_FORMAT_MANHWA: MANHWA_PROFILE,
    COMIC_FORMAT_MANGA: MANGA_PROFILE,
}


def resolve_pipeline_profile(manifest_or_format: dict | str | None = None) -> PipelineProfile:
    """Resolve the active PipelineProfile from a chapter manifest or format string.

    Legacy manifests without ``comic_format`` always map to ``MANHWA_PROFILE``.
    Unregistered or unresolved formats safely fall back to ``MANHWA_PROFILE``.
    """
    raw = (
        manifest_or_format.get("comic_format")
        if isinstance(manifest_or_format, dict)
        else manifest_or_format
    )
    fmt = normalize_comic_format(raw)
    return PIPELINE_PROFILES.get(fmt, MANHWA_PROFILE)


__all__ = [
    "ALLOWED_COMIC_FORMATS",
    "COMIC_FORMAT_AUTO",
    "COMIC_FORMAT_MANGA",
    "COMIC_FORMAT_MANHWA",
    "DEFAULT_COMIC_FORMAT",
    "DetectorProfile",
    "MANGA_DETECTOR_PROFILE",
    "MANGA_PROFILE",
    "MANHWA_DETECTOR_PROFILE",
    "MANHWA_PROFILE",
    "MangaTextDetector",
    "PIPELINE_PROFILES",
    "PipelineProfile",
    "detect_comic_format_from_images",
    "ingest_manga_pages",
    "normalize_comic_format",
    "resolve_manga_model_path",
    "resolve_pipeline_profile",
]
