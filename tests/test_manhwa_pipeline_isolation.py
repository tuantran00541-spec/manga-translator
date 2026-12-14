from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import parameters
from app.ai_mode.job import AIModeSettings
from app.main import app
from app.pipeline import ChapterPipeline
from app.pipelines import (
    COMIC_FORMAT_AUTO,
    COMIC_FORMAT_MANGA,
    COMIC_FORMAT_MANHWA,
    DEFAULT_COMIC_FORMAT,
    MANGA_PROFILE,
    MANHWA_DETECTOR_PROFILE,
    MANHWA_PROFILE,
    DetectorProfile,
    normalize_comic_format,
    resolve_pipeline_profile,
)


def test_manhwa_profile_defaults_and_legacy_fallback():
    assert DEFAULT_COMIC_FORMAT == COMIC_FORMAT_MANHWA
    assert resolve_pipeline_profile(None) is MANHWA_PROFILE
    assert resolve_pipeline_profile({}) is MANHWA_PROFILE
    assert resolve_pipeline_profile({"pages": []}) is MANHWA_PROFILE
    assert resolve_pipeline_profile("manhwa") is MANHWA_PROFILE
    assert resolve_pipeline_profile("UNKNOWN") is MANHWA_PROFILE
    assert resolve_pipeline_profile({"comic_format": "auto"}) is MANHWA_PROFILE
    assert resolve_pipeline_profile({"comic_format": "manga"}) is MANGA_PROFILE

    assert normalize_comic_format(None) == COMIC_FORMAT_MANHWA
    assert normalize_comic_format("  MANGA ") == COMIC_FORMAT_MANGA
    assert normalize_comic_format("auto") == COMIC_FORMAT_AUTO
    assert normalize_comic_format("bogus") == COMIC_FORMAT_MANHWA

    assert MANHWA_PROFILE.slice_mode == "webtoon"
    assert MANHWA_PROFILE.use_shared_seam is True
    assert MANHWA_PROFILE.use_global_seam is True
    assert MANHWA_PROFILE.reading_order == "ltr_ttb"
    assert MANHWA_PROFILE.inpaint_mode == "webtoon_lama_x3"


def test_detector_for_profile_keeps_manhwa_detector_and_globals_isolated(monkeypatch, tmp_path):
    pipeline = ChapterPipeline()
    sentinel_manhwa = SimpleNamespace(tag="manhwa-detector")
    pipeline._detector = sentinel_manhwa

    assert pipeline.detector_for_profile(None) is sentinel_manhwa
    assert pipeline.detector_for_profile(MANHWA_DETECTOR_PROFILE) is sentinel_manhwa

    created: list[tuple[str, object]] = []

    class FakeMangaDetector:
        def __init__(self, model_path, conf_threshold=0.25, session=None):
            self.model_path = model_path
            self.conf_threshold = conf_threshold
            created.append((str(model_path), conf_threshold))

    import app.pipeline as pipeline_mod
    monkeypatch.setattr(pipeline_mod, "MangaTextDetector", FakeMangaDetector)

    before_f2 = (
        parameters.KIUYHA_F2_PROFILE,
        parameters.KIUYHA_F2_DEDUPE,
        parameters.KIUYHA_F2_REFINE,
        parameters.KIUYHA_F2_AJ1,
        parameters.KIUYHA_F2_ALLNMS,
    )
    alt_model = tmp_path / "alt-detector.onnx"
    alt_model.write_bytes(b"fake")
    alt_profile = DetectorProfile(
        key="manga",
        model_path=alt_model,
        conf_threshold=0.33,
        max_detect_width=1280,
        allow_end2end_contract=True,
        use_global_s4_env=False,
    )

    alt_det = pipeline.detector_for_profile(alt_profile)
    assert alt_det is not sentinel_manhwa
    assert pipeline.detector is sentinel_manhwa
    assert pipeline._detector is sentinel_manhwa
    assert created == [(str(alt_model), 0.33)]
    assert pipeline.detector_for_profile(alt_profile) is alt_det
    assert (
        parameters.KIUYHA_F2_PROFILE,
        parameters.KIUYHA_F2_DEDUPE,
        parameters.KIUYHA_F2_REFINE,
        parameters.KIUYHA_F2_AJ1,
        parameters.KIUYHA_F2_ALLNMS,
    ) == before_f2


def test_build_manhwa_chapter_persists_format_and_webtoon_slices(monkeypatch, tmp_path):
    import app.config as cfg
    import app.manifest_utils as manifests
    import app.pipeline as pipeline_mod

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    proc_dir.mkdir()
    monkeypatch.setattr(cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(pipeline_mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(pipeline_mod, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(pipeline_mod, "KIUYHA_TEXT_MODEL", tmp_path / "missing.onnx")

    chapter_id = "aa11bb22"
    chap_raw = raw_dir / chapter_id
    chap_raw.mkdir()
    raw_img = chap_raw / "000.png"
    Image.new("RGB", (600, 900), color=(255, 255, 255)).save(raw_img)

    pipeline = ChapterPipeline()
    manifest = pipeline._build_chapter_from_raw_paths(
        chapter_id,
        [raw_img],
        source_url="https://example.com/ch1",
        workers=1,
    )
    assert manifest["comic_format"] == COMIC_FORMAT_MANHWA
    assert len(manifest["pages"]) >= 1
    assert "stitch_core" in manifest["pages"][0]


def test_chapters_and_ai_mode_endpoints_propagate_comic_format(monkeypatch, tmp_path):
    import app.config as cfg
    import app.manifest_utils as manifests
    import app.pipeline as pipeline_mod
    import app.routers.chapters as chapters_router
    import app.routers.ai_mode as ai_mode_router

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "output"
    raw_dir.mkdir()
    proc_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(cfg, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(pipeline_mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(pipeline_mod, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(chapters_router, "RAW_DIR", raw_dir)
    monkeypatch.setattr(chapters_router, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(chapters_router, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(manifests, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(pipeline_mod, "KIUYHA_TEXT_MODEL", tmp_path / "missing.onnx")
    chapters_router._CHAPTER_LIST_CACHE.clear()

    from fastapi import FastAPI

    buf = io.BytesIO()
    Image.new("RGB", (400, 500), color=(240, 240, 240)).save(buf, format="PNG")
    test_app = FastAPI()
    test_app.include_router(chapters_router.router)
    client = TestClient(test_app)

    resp = client.post(
        "/api/chapter/upload",
        data={"workers": "1", "comic_format": "manhwa"},
        files={"files": ("page1.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["comic_format"] == "manhwa"

    listed = client.get("/api/chapters")
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 1
    assert items[0]["comic_format"] == "manhwa"

    # AI mode settings carries comic_format cleanly
    req = ai_mode_router.AIModeStartRequest(url="https://example.com/ch1", comic_format="manhwa")
    assert req.comic_format == "manhwa"
    settings = AIModeSettings(url=req.url, provider="deepseek", model="x", comic_format=req.comic_format)
    assert settings.comic_format == "manhwa"


def test_render_identity_skips_global_seam_when_profile_disables_it(monkeypatch, tmp_path):
    import app.pipelines as pipelines_mod
    from app.render import identity as render_identity

    clean = tmp_path / "clean.png"
    Image.new("RGB", (100, 120), color=(255, 255, 255)).save(clean)
    manifest = {
        "chapter_id": "deadbeef",
        "comic_format": "manhwa",
        "pages": [
            {
                "original": clean.as_posix(),
                "clean": clean.as_posix(),
                "source_page": 0,
                "stitch_core": {
                    "source_y1": 0,
                    "source_y2": 120,
                    "core_y1": 0,
                    "core_y2": 100,
                    "core_source_y1": 0,
                    "core_source_y2": 100,
                    "source_height": 220,
                },
                "text_objects": [
                    {
                        "id": "obj1",
                        "region": {"x1": 10, "y1": 10, "x2": 60, "y2": 115},
                        "translation": "Xin chào",
                    }
                ],
            },
            {
                "original": clean.as_posix(),
                "clean": clean.as_posix(),
                "source_page": 0,
                "stitch_core": {
                    "source_y1": 100,
                    "source_y2": 220,
                    "core_y1": 20,
                    "core_y2": 120,
                    "core_source_y1": 120,
                    "core_source_y2": 220,
                    "source_height": 220,
                },
                "text_objects": [],
            },
        ],
    }

    calls = 0
    orig_group_indices = render_identity.group_indices

    def spy_group_indices(pages, page_index):
        nonlocal calls
        calls += 1
        return orig_group_indices(pages, page_index)

    monkeypatch.setattr(render_identity, "group_indices", spy_group_indices)
    render_identity.render_input_signature(manifest, 0)
    assert calls == 1

    calls = 0
    monkeypatch.setattr(
        render_identity,
        "resolve_pipeline_profile",
        lambda _m: MANHWA_PROFILE if False else pipelines_mod.PipelineProfile(key="manga", use_global_seam=False),
    )
    render_identity.render_input_signature(manifest, 0)
    assert calls == 0
