from __future__ import annotations

import pytest
from fastapi import HTTPException

import app.manifest_utils as mu
from app.text_objects import invalidate_stale_machine_translation


def test_r10_missing_translation_input_text_never_deletes_matching_or_unrecorded_translation():
    # Case 1: Contact Sheet / Waterfall saved translation without translation_input_text, OCR matches
    obj1 = {
        "translation": "…cộp.",
        "auto_translation": "…cộp.",
        "translation_source": "minirouter",
        "translation_model": "deepseek",
        "ocr_text": "저벅.",
        "auto_ocr_text": "저벅.",
        "translation_input_text": "",
    }
    assert invalidate_stale_machine_translation(obj1, "저벅.") is False
    assert obj1["translation"] == "…cộp."
    assert "previous_machine_translation" not in obj1

    # Case 2: translation_input_text was empty and OCR drifted slightly -> retain text & flag conflict instead of deleting
    obj2 = {
        "translation": "Tôi không nghĩ cậu thật sự quay lại đấy.",
        "auto_translation": "Tôi không nghĩ cậu thật sự quay lại đấy.",
        "translation_source": "minirouter",
        "ocr_text": "",
        "auto_ocr_text": "",
        "translation_input_text": "",
    }
    assert invalidate_stale_machine_translation(obj2, "I didn't think you'd really come back.") is True
    assert obj2["translation"] == "Tôi không nghĩ cậu thật sự quay lại đấy."
    assert obj2["needs_review"] is True
    assert obj2["source_read_conflict"] == "I didn't think you'd really come back."


def test_manifest_backup_creation_and_corruption_recovery(tmp_path, monkeypatch):
    proc_dir = tmp_path / "processed"
    monkeypatch.setattr(mu, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(mu, "OUTPUT_DIR", tmp_path / "output")
    cid = "deadbeef"

    # Reject invalid manifest
    with pytest.raises(ValueError, match="pages"):
        mu.save_manifest_raw(cid, {"broken": True})

    # First save creates manifest.json; second save creates manifest.json.bak from prior valid state
    mu.save_manifest_raw(cid, {"chapter_id": cid, "pages": [{"original": "a.png", "v": 1}]})
    assert (proc_dir / cid / "manifest.json").is_file()
    mu.save_manifest_raw(cid, {"chapter_id": cid, "pages": [{"original": "a.png", "v": 2}]})
    bak = proc_dir / cid / "manifest.json.bak"
    assert bak.is_file()

    # Corrupt primary manifest.json -> load_manifest_raw recovers cleanly from manifest.json.bak
    (proc_dir / cid / "manifest.json").write_text("{corrupt-json", encoding="utf-8")
    recovered = mu.load_manifest_raw(cid)
    assert recovered["pages"][0]["v"] == 1

    # Both corrupt -> raises clean HTTP 500 instead of uncaught JSONDecodeError
    bak.write_text("{also-corrupt", encoding="utf-8")
    with pytest.raises(HTTPException) as exc:
        mu.load_manifest_raw(cid)
    assert exc.value.status_code == 500


def test_chapter_flow_has_no_duplicate_helper_functions():
    import ast
    from pathlib import Path

    src = Path("app/ai_mode/chapter_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert "_overlaps_any_wf" not in fn_names
    assert "_fast_paste_preserve_wf" not in fn_names
    assert "_inpaint_proposals_wf" not in fn_names
    assert "_region_overlaps_any" in fn_names
    assert "_fast_paste_preserve_page" in fn_names
    assert "_inpaint_proposal_regions" in fn_names
