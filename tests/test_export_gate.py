from __future__ import annotations

import pytest
from fastapi import HTTPException

import app.routers.export as export_router


def _blocked(manifest, **_):
    kinds = ["untranslated_story_object"] * 2 + ["story_object_missing_ocr", "unresolved_cleanup_review"]
    return {"ok": False, "blocker_count": len(kinds), "blockers": [{"kind": k, "page_index": 0} for k in kinds]}


def test_unfinished_text_is_summed_up_in_vietnamese(monkeypatch):
    monkeypatch.setattr(export_router, "editorial_preflight", _blocked)
    with pytest.raises(HTTPException) as blocked:
        export_router._editorial_gate_or_409({})
    assert blocked.value.status_code == 409
    assert blocked.value.detail["code"] == "editorial_preflight"
    assert blocked.value.detail["blocker_count"] == 4
    assert blocked.value.detail["message"] == (
        "Chương còn 2 vùng chưa dịch, 1 vùng chưa có chữ gốc, 1 vùng cần xem lại."
    )


def test_a_confirmed_export_goes_through_unfinished_text(monkeypatch):
    monkeypatch.setattr(export_router, "editorial_preflight", _blocked)
    assert export_router._editorial_gate_or_409({}, force=True)["blocker_count"] == 4


def test_export_source_page_accepts_a_numeric_string_and_rejects_a_bool():
    assert export_router._export_source_page({"source_page": "3"}, 0) == 3
    assert export_router._export_source_page({"source_page": 3}, 0) == 3
    assert export_router._export_source_page({"source_page": True}, 0) == -1
    assert export_router._export_source_page({"source_page": "abc"}, 0) == -1
    assert export_router._export_source_page({}, 5) == -6


def test_a_malformed_stitch_core_is_rejected_not_accepted_as_legacy():
    items = [{"slice_index": 0, "page_index": 0, "stitch_malformed": True,
              "source_core_range": None, "source_height": None}]
    with pytest.raises(HTTPException) as blocked:
        export_router._validate_stitch_group(0, items)
    assert "malformed stitch metadata" in blocked.value.detail
    assert "slice 1" in blocked.value.detail


def test_a_legacy_single_slice_without_stitch_metadata_still_exports():
    items = [{"slice_index": 0, "page_index": 0,
              "source_core_range": None, "source_height": None}]
    export_router._validate_stitch_group(0, items)


def test_stitch_validation_errors_name_the_affected_slices():
    items = [{"slice_index": 0, "page_index": 0, "source_core_range": (0, 100), "source_height": 1000},
             {"slice_index": 1, "page_index": 1, "source_core_range": None, "source_height": 1000}]
    with pytest.raises(HTTPException) as blocked:
        export_router._validate_stitch_group(0, items)
    assert "slices [2]" in blocked.value.detail


def test_partition_stitch_items_splits_strips_over_60000_pixels():
    items = [
        {"page_index": 0, "core_range": (0, 25000)},
        {"page_index": 1, "core_range": (0, 25000)},
        {"page_index": 2, "core_range": (0, 25000)},
    ]
    chunks = export_router._partition_stitch_items(items, max_height=60000)
    assert [[c["page_index"] for c in chunk] for chunk in chunks] == [[0, 1], [2]]


def test_export_auto_rerenders_stale_signature_pages(tmp_path, monkeypatch):
    import zipfile
    from PIL import Image
    import app.manifest_utils as manifests

    cid = "exp_b11_1"
    proc = tmp_path / "processed" / cid
    out = tmp_path / "output"
    proc.mkdir(parents=True)
    out.mkdir(parents=True)
    clean_p = proc / "clean_0.png"
    rendered_p = proc / "rendered_0.png"
    Image.new("RGB", (60, 60), "white").save(clean_p)
    Image.new("RGB", (60, 60), "white").save(rendered_p)

    manifest = {
        "chapter_id": cid,
        "pages": [{
            "clean": str(clean_p),
            "rendered_image": str(rendered_p),
            "rendered": True,
            "clean_revision": 2,
            "render_revision": 2,
            "rendered_clean_revision": 2,
            "render_input_signature": "stale_sig",
            "text_objects": [],
        }],
    }
    monkeypatch.setattr(export_router, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(export_router, "OUTPUT_DIR", out)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(export_router, "get_manifest_lock", manifests.get_manifest_lock)
    monkeypatch.setattr(export_router, "load_manifest_raw", lambda _c: manifest)

    is_stale = True
    rerender_calls = []

    def fake_current(_cid, _pi, m, **_kw):
        return None if is_stale else rendered_p

    def fake_render(req):
        nonlocal is_stale
        rerender_calls.append(req.page_index)
        is_stale = False
        manifest["pages"][0]["render_input_signature"] = "fresh_sig"
        return {}

    monkeypatch.setattr(export_router, "_current_rendered_path", fake_current)
    monkeypatch.setattr(export_router, "render_page", fake_render)
    monkeypatch.setattr(export_router, "_editorial_gate_or_409", lambda *a, **k: {})

    archive_path = export_router.write_chapter_archive(cid)
    assert rerender_calls == [0]
    with zipfile.ZipFile(archive_path) as zf:
        assert zf.namelist() == ["page_001.png"]


def _fake_archive_env(tmp_path, monkeypatch, image_size):
    """One rendered slice of image_size, manifest/snapshot faked at the seams."""
    import contextlib
    from PIL import Image

    cid = "exp_dig5_1"
    proc = tmp_path / "processed" / cid
    out = tmp_path / "output"
    proc.mkdir(parents=True)
    out.mkdir(parents=True)
    page_p = proc / "rendered_0.png"
    Image.new("RGB", image_size, "white").save(page_p)
    item = {"path": page_p, "source_page": 0, "slice_index": 0, "page_index": 0,
            "core_range": None, "source_core_range": None, "source_height": None}
    monkeypatch.setattr(export_router, "OUTPUT_DIR", out)
    monkeypatch.setattr(export_router, "_refresh_stale_export_renders", lambda _c: None)
    monkeypatch.setattr(export_router, "_snapshot_export_inputs", lambda _c, _f=False: [dict(item)])
    monkeypatch.setattr(export_router, "_export_snapshot_is_current", lambda _c, _s: True)
    monkeypatch.setattr(export_router, "_editorial_gate_or_409", lambda *a, **k: {})
    monkeypatch.setattr(export_router, "get_manifest_lock", lambda _c: contextlib.nullcontext())
    monkeypatch.setattr(export_router, "load_manifest_raw", lambda _c: {"pages": [{}]})
    return cid


def test_default_archive_splits_a_strip_over_60000_and_keeps_short_names(tmp_path, monkeypatch):
    import io
    import zipfile
    from PIL import Image

    cid = _fake_archive_env(tmp_path, monkeypatch, (100, 62000))
    archive_path = export_router.write_chapter_archive(cid)
    with zipfile.ZipFile(archive_path) as zf:
        assert zf.namelist() == ["page_001.png", "page_002.png"]
        heights = [Image.open(io.BytesIO(zf.read(n))).height for n in zf.namelist()]
    assert sum(heights) == 62000 and all(h <= 60000 for h in heights)


def test_default_archive_short_page_keeps_single_page_name(tmp_path, monkeypatch):
    import zipfile

    cid = _fake_archive_env(tmp_path, monkeypatch, (100, 4000))
    archive_path = export_router.write_chapter_archive(cid)
    with zipfile.ZipFile(archive_path) as zf:
        assert zf.namelist() == ["page_001.png"]


def test_partition_stitch_items_respects_pixel_budget():
    items = [
        {"page_index": i, "core_range": (0, 25000), "width": 4000} for i in range(3)
    ]
    # 4000x25000 = 100M px per slice: one slice per chunk under a 100M budget.
    chunks = export_router._partition_stitch_items(items, max_height=60000, max_pixels=100_000_000)
    assert [[c["page_index"] for c in chunk] for chunk in chunks] == [[0], [1], [2]]
    narrow = [dict(item, width=1000) for item in items]
    chunks = export_router._partition_stitch_items(narrow, max_height=60000, max_pixels=100_000_000)
    assert [[c["page_index"] for c in chunk] for chunk in chunks] == [[0, 1], [2]]


def test_finish_page_width_overflow_surfaces_as_409_not_500(tmp_path, monkeypatch):
    from app.export_pages import ExportOptions

    cid = _fake_archive_env(tmp_path, monkeypatch, (66000, 10))
    with pytest.raises(HTTPException) as blocked:
        export_router.write_chapter_archive(cid, options=ExportOptions.parse("jpg"))
    assert blocked.value.status_code == 409
    assert "66000" in str(blocked.value.detail) and "jpg" in str(blocked.value.detail)


def test_finish_page_pixel_reject_surfaces_as_413(tmp_path, monkeypatch):
    import app.export_pages as export_pages
    from app.export_pages import ExportOptions

    monkeypatch.setattr(export_pages, "MAX_IMAGE_PIXELS", 1_000_000)
    cid = _fake_archive_env(tmp_path, monkeypatch, (100, 5000))
    with pytest.raises(HTTPException) as blocked:
        export_router.write_chapter_archive(cid, options=ExportOptions.parse("png", 90, 640))
    assert blocked.value.status_code == 413
    assert "pixel" in str(blocked.value.detail)
