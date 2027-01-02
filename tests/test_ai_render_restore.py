from pathlib import Path

import asyncio
import numpy as np

from app.image_io import write_image
from app.optimized_pipeline import OptimizedChapterPipeline


class _FakeInpainter:
    def inpaint(self, image, boxes, **_kwargs):
        return np.full_like(image, 240)

    def inpaint_mask(self, image, mask, **_kwargs):
        return image


def test_render_stage_leaves_a_slice_rendered_before_the_chapter_finishes_alone(tmp_path: Path, monkeypatch):
    import app.config as config
    import app.dependencies as deps
    import app.manifest_utils as manifests
    import app.pipeline_editing as editing
    import app.routers.export as export_router
    import app.routers.image as image_router
    import app.routers.render_commit as render_commit
    from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
    from app.ai_providers import PROVIDERS
    from app.schemas import RenderRequest
    from PIL import Image

    chapter = "e7c3b2a2"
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

    orig = raw / chapter / "orig.png"
    clean = processed / chapter / "clean.png"
    Image.new("RGB", (900, 1000), "white").save(orig)
    Image.new("RGB", (900, 1000), "white").save(clean)
    page0 = {
        "original": orig.as_posix(), "clean": clean.as_posix(), "boxes": [],
        "text_objects": [{
            "id": f"d{i}", "region": {"x1": 100, "y1": 100 + i * 100, "x2": 500, "y2": 180 + i * 100},
            "translation": "", "typography_role": "dialogue", "container": "bubble",
            "style": {"font": "dialogue.mac-dinh-3"},
        } for i in range(8)],
        "preserve_regions": [], "skipped": False, "process_required": False, "source_page": 0, "slice_index": 0,
        "source_revision": 1, "clean_revision": 1, "render_revision": 0, "rendered": False,
    }
    dots = {"id": "dots", "region": {"x1": 100, "y1": 100, "x2": 282, "y2": 205},
            "translation": ".......", "source_cap_px": 8, "typography_role": "dialogue",
            "container": "bubble", "style": {"font": "dialogue.mac-dinh-3"}}
    page1 = {
        "original": orig.as_posix(), "clean": clean.as_posix(), "boxes": [],
        "text_objects": [dots],
        "preserve_regions": [], "skipped": False, "process_required": False, "source_page": 1, "slice_index": 1,
        "source_revision": 1, "clean_revision": 1, "render_revision": 0, "rendered": False,
    }
    manifests.save_manifest_raw(chapter, {"chapter_id": chapter, "pages": [page0, page1]})
    render_commit.render_page(RenderRequest(chapter_id=chapter, page_index=1, translations={}))

    def dots_ink() -> int:
        with Image.open(output / chapter / "page_001.png") as image:
            grey = image.convert("L").crop((100, 100, 282, 205))
        data_fn = getattr(grey, "get_flattened_data", grey.getdata)
        return sum(1 for px in data_fn() if px < 128)

    small = dots_ink()
    manifest = manifests.load_manifest_raw(chapter)
    assert image_router._current_rendered_path(chapter, 1, manifest) is not None, "setup: slice 1 must be current"
    with manifests.get_manifest_lock(chapter):
        manifest = manifests.load_manifest_raw(chapter)
        for obj in manifest["pages"][0]["text_objects"]:
            obj["translation"] = "Lời thoại."
            obj["source_cap_px"] = 38
        manifests.save_manifest_raw(chapter, manifest)
    manifest = manifests.load_manifest_raw(chapter)
    assert image_router._current_rendered_path(chapter, 1, manifest) is not None, (
        "finishing the chapter must not stale slice 1: its own objects did not change")

    rendered_pages: list[int] = []
    real_render_page = render_commit.render_page

    def counting_render_page(req):
        rendered_pages.append(req.page_index)
        return real_render_page(req)

    monkeypatch.setattr(render_commit, "render_page", counting_render_page)
    job = AIModeJob(job_id="j", settings=AIModeSettings(url="https://x", provider="openai", model="m"),
                    chapter_id=chapter, stage="render", stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    asyncio.run(runner.render())

    assert 1 not in rendered_pages, "the render stage re-lettered a slice that was still current"
    assert dots_ink() == small, "the dots must render identically"


