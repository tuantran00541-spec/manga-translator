from pathlib import Path


def test_partial_download_error_offers_resume_in_ui():
    """Backend keeps partial downloads and its 502 tells the user to resume;
    the manual load flow must actually call resume-download (part 4 audit:
    the endpoint existed with zero UI references)."""
    api = Path("app/static/js/api.js").read_text(encoding="utf-8")
    assert "/resume-download" in api
    assert "Tải tiếp phần còn thiếu ngay?" in api
    # The chapter id comes from the server error, never from user input.
    assert r"/chương ([0-9a-f]{8})\)/" in api

    i18n = Path("app/static/js/i18n.js").read_text(encoding="utf-8")
    assert "Resume downloading the missing pages now?" in i18n
    assert "Resuming the missing pages…" in i18n


def test_memory_chapter_update_has_ui():
    """memory-chapter/update existed backend-only; project chapter rows now
    offer it for chapters that have a translated chapter_id."""
    js = Path("app/static/js/project-mode.js").read_text(encoding="utf-8")
    assert "memory-chapter/update" in js
    assert "project-memory-update" in js
    i18n = Path("app/static/js/i18n.js").read_text(encoding="utf-8")
    assert "Update chapter memory" in i18n
