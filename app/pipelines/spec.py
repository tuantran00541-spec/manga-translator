"""Immutable format-isolation specifications for comic translation pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

COMIC_FORMAT_AUTO = "auto"
COMIC_FORMAT_MANHWA = "manhwa"
COMIC_FORMAT_MANGA = "manga"
DEFAULT_COMIC_FORMAT = COMIC_FORMAT_MANHWA
ALLOWED_COMIC_FORMATS = (COMIC_FORMAT_AUTO, COMIC_FORMAT_MANHWA, COMIC_FORMAT_MANGA)

SliceMode = Literal["webtoon", "page"]
ReadingOrderMode = Literal["ltr_ttb", "rtl_ttb"]
InpaintMode = Literal["webtoon_lama_x3", "manga_hybrid"]


def normalize_comic_format(value: object, *, default: str = DEFAULT_COMIC_FORMAT) -> str:
    """Normalize a user/manifest comic_format value into a supported canonical key."""
    cleaned = str(value or "").strip().lower()
    if cleaned in ALLOWED_COMIC_FORMATS:
        return cleaned
    return default


@dataclass(frozen=True)
class DetectorProfile:
    """Per-format detector model and S4 post-processing isolation settings."""

    key: str = COMIC_FORMAT_MANHWA
    model_path: Path | None = None
    conf_threshold: float | None = None
    max_detect_width: int | None = None
    allow_end2end_contract: bool = False
    use_global_s4_env: bool = True


@dataclass(frozen=True)
class PipelineProfile:
    """Contract freezing ingest, detect, clean, reading order, and render behavior."""

    key: str = COMIC_FORMAT_MANHWA
    slice_mode: SliceMode = "webtoon"
    use_shared_seam: bool = True
    use_global_seam: bool = True
    allow_multi_box_balloon_merge: bool = False
    clamp_compact_bubble_masks: bool = False
    fill_flat_bubble_interiors: bool = False
    reconstruct_broken_bubble_rims: bool = False
    allow_mask_dilation_escalation: bool = True
    prioritize_screentone: bool = False
    mask_dilate_kernel_size: int = 7
    dm10g_dilation: bool = False
    mask_l1_sibling_regions: bool = False
    patterned_bg_halo: bool = False
    compact_word_floor: bool = False
    reading_order: ReadingOrderMode = "ltr_ttb"
    inpaint_mode: InpaintMode = "webtoon_lama_x3"
    detector: DetectorProfile = field(default_factory=DetectorProfile)

    def inpaint_kwargs(self) -> dict[str, bool | int]:
        """Keyword flags passed to ``Inpainter.inpaint`` for this comic format."""
        return {
            "clamp_compact_bubbles": self.clamp_compact_bubble_masks,
            "fill_flat_bubbles": self.fill_flat_bubble_interiors,
            "reconstruct_broken_rims": self.reconstruct_broken_bubble_rims,
            "allow_mask_dilation_escalation": self.allow_mask_dilation_escalation,
            "prioritize_screentone": self.prioritize_screentone,
            "mask_dilate_kernel_size": self.mask_dilate_kernel_size,
            "dm10g_dilation": self.dm10g_dilation,
        }

    def render_kwargs(self) -> dict[str, bool]:
        """Keyword flags passed to ``render_text_objects`` for this comic format."""
        return {
            "allow_multi_box_merge": self.allow_multi_box_balloon_merge,
            "patterned_bg_halo": self.patterned_bg_halo,
            "compact_word_floor": self.compact_word_floor,
        }
