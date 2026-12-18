"""I-J1: finish forbidden while stale; manifest writes retry + checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.manifest_utils as manifests
from app.manifest_utils import (
    bump_page_revision,
    enforce_finish_gate,
    finish_blockers,
    invalidate_page_render,
    stamp_render_revision,
)


def _page(**overrides):
    page = {
        "skipped": False,
        "process_required": False,
        "rendered": True,
        "clean_revision": 1,
        "render_revision": 1,
        "rendered_clean_revision": 1,
        "text_objects": [],
    }
    page.update(overrides)
    return page


def test_j1_clean_page_has_no_finish_blockers():
    manifest = {"pages": [_page(), _page(skipped=True, rendered=False)]}
    assert finish_blockers(manifest) == []


def test_j1_reclean_after_render_blocks_finish():
    page = _page()
    manifest = {"pages": [page]}
    assert finish_blockers(manifest) == []
    # Re-clean after render: clean revision advances, render invalidated.
    bump_page_revision(page, "clean_revision")
    invalidate_page_render(manifest, 0)
    blockers = finish_blockers(manifest)
    assert [b["kind"] for b in blockers] == ["render_stale"]
    assert blockers[0]["reason"] == "rendered_false"
    assert blockers[0]["page_index"] == 0


def test_j1_clean_newer_than_render_blocks_even_when_rendered_flag_set():
    page = _page(clean_revision=3, render_revision=1, rendered_clean_revision=1)
    blockers = finish_blockers({"pages": [page]})
    assert blockers[0]["reason"] == "clean_newer_than_render"
    assert blockers[0]["clean_revision"] == 3


def test_j1_stage_count_mismatch_and_fit_blockers_block_finish():
    page = _page(render_blockers=[{"object_id": "tiny", "reason": "below_readable_floor"}])
    blockers = finish_blockers({"pages": [page]}, expected_page_count=2)
    kinds = [b["kind"] for b in blockers]
    assert "stage_count_mismatch" in kinds
    assert "render_fit" in kinds


def test_j1_finish_gate_rerenders_stale_page_once():
    page = _page(clean_revision=2, render_revision=1, rendered_clean_revision=1, rendered=False)
    manifest = {"pages": [page]}
    calls = []

    def rerender(page_index):
        calls.append(page_index)
        page["rendered"] = True
        stamp_render_revision(page)

    enforce_finish_gate(manifest, rerender=rerender)
    assert calls == [0]
    assert finish_blockers(manifest) == []
    assert page["render_revision"] >= page["clean_revision"]
    assert page["rendered_clean_revision"] == page["clean_revision"]


def test_j1_finish_gate_still_blocks_when_rerender_fails():
    page = _page(rendered=False, clean_revision=2, render_revision=1)
    manifest = {"pages": [page]}

    def rerender(_page_index):
        raise RuntimeError("render exploded")

    enforce_finish_gate(manifest, rerender=rerender)
    blockers = finish_blockers(manifest)
    assert blockers and blockers[0]["kind"] == "render_stale"


def _manifest_with_translation(chapter: str):
    return {"chapter_id": chapter, "pages": [{
        "original": "page.png", "clean": "clean.png", "boxes": [],
        "text_objects": [{
            "id": "o1",
            "region": {"x1": 1, "y1": 1, "x2": 9, "y2": 9},
            "translation": "Bản dịch quý giá không được mất.",
        }],
        "skipped": False, "source_page": 0, "slice_index": 0,
    }]}


def test_j1_manifest_write_retries_transient_errno122(tmp_path: Path, monkeypatch):
    chapter = "aa110001"
    processed = tmp_path / "processed"
    (processed / chapter).mkdir(parents=True)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", processed)
    real_replace = manifests.atomic_replace
    calls = {"n": 0}

    def flaky_replace(src, dst, **kwargs):
        if str(dst).endswith("manifest.json") and calls["n"] < 2:
            calls["n"] += 1
            raise OSError(122, "Disk quota exceeded")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(manifests, "atomic_replace", flaky_replace)
    manifests.save_manifest_raw(chapter, _manifest_with_translation(chapter))
    loaded = manifests.load_manifest_raw(chapter)
    assert loaded["pages"][0]["text_objects"][0]["translation"].startswith("Bản dịch")


def test_j1_manifest_write_failure_preserves_translations_checkpoint(tmp_path: Path, monkeypatch):
    chapter = "aa110002"
    processed = tmp_path / "processed"
    (processed / chapter).mkdir(parents=True)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", processed)
    manifests.save_manifest_raw(chapter, _manifest_with_translation(chapter))

    real_replace = manifests.atomic_replace

    def quota_replace(src, dst, **kwargs):
        if str(dst).endswith("manifest.json"):
            raise OSError(122, "Disk quota exceeded")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(manifests, "atomic_replace", quota_replace)
    updated = _manifest_with_translation(chapter)
    updated["pages"][0]["text_objects"][0]["translation"] = "Bản dịch mới sau khi hết quota."
    with pytest.raises(OSError) as excinfo:
        manifests.save_manifest_raw(chapter, updated)
    assert excinfo.value.errno == 122

    checkpoint = processed / chapter / "translations_checkpoint.json"
    assert checkpoint.is_file()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    saved = payload["pages"][0]["text_objects"][0]
    assert saved["translation"] == "Bản dịch mới sau khi hết quota."

    # Recovery: manifest.json is the pre-failure copy; corrupting it falls
    # back to .bak and merges the checkpoint translation back in.
    (processed / chapter / "manifest.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(manifests, "atomic_replace", real_replace)
    loaded = manifests.load_manifest_raw(chapter)
    assert loaded["pages"][0]["text_objects"][0]["translation"] == "Bản dịch mới sau khi hết quota."


def test_j1_valid_manifest_merges_newer_checkpoint_and_cleans_after_save(tmp_path: Path, monkeypatch):
    chapter = "aa110003"
    processed = tmp_path / "processed"
    (processed / chapter).mkdir(parents=True)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", processed)
    manifests.save_manifest_raw(chapter, _manifest_with_translation(chapter))

    real_replace = manifests.atomic_replace

    def quota_replace(src, dst, **kwargs):
        if str(dst).endswith("manifest.json"):
            raise OSError(28, "No space left on device")
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(manifests, "atomic_replace", quota_replace)
    updated = _manifest_with_translation(chapter)
    updated["pages"][0]["text_objects"][0]["translation"] = "Bản dịch mới không bị mất."
    with pytest.raises(OSError):
        manifests.save_manifest_raw(chapter, updated)

    # Even when manifest.json on disk is STILL valid (pre-failure copy),
    # load_manifest_raw must merge the newer checkpoint automatically!
    monkeypatch.setattr(manifests, "atomic_replace", real_replace)
    loaded = manifests.load_manifest_raw(chapter)
    assert loaded["pages"][0]["text_objects"][0]["translation"] == "Bản dịch mới không bị mất."

    # Once saved cleanly, the obsolete checkpoint is removed.
    manifests.save_manifest_raw(chapter, loaded)
    assert not (processed / chapter / "translations_checkpoint.json").exists()


def test_j1_finish_blockers_accepts_active_count_when_pages_are_skipped():
    manifest = {
        "pages": [
            {"skipped": True, "clean": None, "rendered": False},
            {"skipped": False, "clean": "c1.png", "clean_revision": 1, "rendered": True, "render_revision": 1, "rendered_image": "r1.png"},
        ]
    }
    blockers = manifests.finish_blockers(manifest, expected_page_count=1, rendered_current=lambda _p, _idx: True)
    assert blockers == []
    mismatch = manifests.finish_blockers(manifest, expected_page_count=3, rendered_current=lambda _p, _idx: True)
    assert [b["kind"] for b in mismatch] == ["stage_count_mismatch"]


def test_j1_detects_stale_signature_via_rendered_current():
    manifest = {"pages": [_page(clean_revision=3, render_revision=4, rendered_clean_revision=3)]}
    assert finish_blockers(manifest) == []
    blockers = finish_blockers(manifest, rendered_current=lambda _idx, _p: False)
    assert [b["kind"] for b in blockers] == ["render_stale"]
    assert blockers[0]["reason"] == "render_signature_stale"


def test_it3_blocks_untranslated_dialogue_bubble_with_source_ink():
    manifest = {
        "pages": [
            _page(
                text_objects=[{
                    "id": "t_lost",
                    "container": "bubble",
                    "verified_balloon": True,
                    "vision_kind": "fragment",
                    "typography_role": "sfx",
                    "ocr_text": "APPARENTLY THEY HEAR...",
                    "source_stroke_cov": 0.08,
                    "translation": "",
                }]
            )
        ]
    }
    blockers = finish_blockers(manifest)
    assert [b["kind"] for b in blockers] == ["dialogue_missing_translation"]
    assert blockers[0]["object_id"] == "t_lost"


def test_it3_blocks_empty_verified_balloon_with_no_ocr_or_cap():
    manifest = {
        "pages": [
            _page(
                text_objects=[{
                    "id": "t_empty_bubble",
                    "container": "bubble",
                    "verified_balloon": True,
                    "ocr_text": "",
                    "translation": "",
                }]
            )
        ]
    }
    blockers = finish_blockers(manifest)
    assert [b["kind"] for b in blockers] == ["dialogue_missing_translation"]
    assert blockers[0]["object_id"] == "t_empty_bubble"
