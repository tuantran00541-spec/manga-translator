"""I-R3: fit failure reports a blocker instead of restoring source text."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from app.image_io import write_image
from app.manifest_utils import clear_render_fit_blockers, record_render_fit_blockers
from app.optimized_pipeline import OptimizedChapterPipeline


def test_r3_blocker_recording_marks_page_and_object_without_restore():
    page = {
        "preserve_regions": [],
        "text_objects": [{
            "id": "tiny",
            "region": {"x1": 10, "y1": 10, "x2": 30, "y2": 20},
            "translation": "Một câu dịch rất dài.",
        }],
    }
    recorded = record_render_fit_blockers(
        page,
        [{"object_id": "tiny", "reason": "below_readable_floor"}],
        page_index=0,
    )
    assert recorded == [{
        "object_id": "tiny",
        "reason": "below_readable_floor",
        "kind": "render_fit",
        "page_index": 0,
        "region": {"x1": 10, "y1": 10, "x2": 30, "y2": 20},
    }]
    assert page["render_blockers"] == recorded
    assert page["needs_review"] is True
    assert page["text_objects"][0]["render_blocker"] == "below_readable_floor"
    assert page["text_objects"][0]["needs_review"] is True
    # No source restore is arranged: preserve regions stay empty.
    assert page["preserve_regions"] == []

    clear_render_fit_blockers(page, ["tiny"])
    assert "render_blockers" not in page
    assert "render_blocker" not in page["text_objects"][0]


class _FakeInpainter:
    def inpaint(self, image, boxes, **_kwargs):
        return np.full_like(image, 240)

    def inpaint_mask(self, image, mask, **_kwargs):
        return image


def _setup_chapter(tmp_path: Path, monkeypatch, chapter: str):
    import app.config as config
    import app.dependencies as deps
    import app.manifest_utils as manifests
    import app.pipeline_editing as editing
    import app.routers.export as export_router
    import app.routers.image as image_router
    import app.routers.render_commit as render_commit

    processed, output, raw = tmp_path / "processed", tmp_path / "output", tmp_path / "raw"
    (processed / chapter).mkdir(parents=True)
    (raw / chapter).mkdir(parents=True)
    for module, name, value in (
        (editing, "PROCESSED_DIR", processed), (manifests, "PROCESSED_DIR", processed),
        (config, "PROCESSED_DIR", processed), (config, "OUTPUT_DIR", output), (config, "RAW_DIR", raw),
        (render_commit, "OUTPUT_DIR", output), (export_router, "OUTPUT_DIR", output),
        (image_router, "OUTPUT_DIR", output), (image_router, "PROCESSED_DIR", processed), (image_router, "RAW_DIR", raw),
    ):
        monkeypatch.setattr(module, name, value)
    original = np.full((200, 300, 3), 30, dtype=np.uint8)
    img_path = raw / chapter / "page.png"
    write_image(img_path, original)
    boxes = [{"id": "b1", "x1": 10, "y1": 10, "x2": 30, "y2": 20, "confidence": 1.0, "manual": True,
              "origin": "manual", "ocr_eligible": True}]
    pipeline = OptimizedChapterPipeline.__new__(OptimizedChapterPipeline)
    pipeline._inpainter = _FakeInpainter()
    clean = pipeline._do_reinpaint(processed / chapter, img_path, original, boxes,
                                   manual_mask_posix=None, manual_lama_mask_posix=None, preserve_regions=[])
    long_line = "Một câu dịch rất dài không thể nào vừa trong một ô nhỏ như thế này được " * 6
    manifests.save_manifest_raw(chapter, {"chapter_id": chapter, "pages": [{
        "original": img_path.as_posix(), "clean": clean, "boxes": boxes,
        "text_objects": [{"id": "tiny", "region": {"x1": 10, "y1": 10, "x2": 30, "y2": 20},
                          "translation": long_line, "auto_translation": long_line,
                          "source_boxes": ["b1"], "style": {},
                          "auto_generated": True, "auto_geometry": {"x1": 10, "y1": 10, "x2": 30, "y2": 20}}],
        "preserve_regions": [], "skipped": False, "process_required": False, "source_page": 0, "slice_index": 0,
        "source_revision": 1, "clean_revision": 1, "render_revision": 0, "rendered": False,
    }]})
    monkeypatch.setattr(deps, "pipeline", pipeline)
    return manifests, export_router, output, long_line


