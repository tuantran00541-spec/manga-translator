import pytest
from pathlib import Path

from PIL import Image

from app.render.identity import render_input_signature
from app.routers.export import _render_request_from_page
from app.routers.render_commit import _request_style_maps, _resolve_snapshot_fonts


def _manifest(tmp_path: Path, pages: list[dict]) -> dict:
    base = tmp_path / "base.png"
    Image.new("RGB", (20, 20), "white").save(base)
    for page in pages:
        page.setdefault("original", str(base))
        page.setdefault("clean", None)
    return {"pages": pages}


def test_signature_covers_the_objects_render_inputs(tmp_path):
    obj = {"id": "t1", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "translation": "Chào"}
    manifest = _manifest(tmp_path, [{"text_objects": [obj]}])
    before = render_input_signature(manifest, 0)
    for field, value in (
        ("font_ai_id", "emphasis.bangers"),
        ("font_selection_mode", "user"),
        ("letter_bounds", {"x1": 1, "y1": 1, "x2": 8, "y2": 8}),
        ("bubble_mask", {"bbox": [0, 0, 10, 10], "cx": 5, "cy": 5,
                        "rows": [[[0, 10]] for _ in range(24)], "kind": "bubble"}),
        ("letters_mask", "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAK"),
        ("source_cap_px", 38),
        ("typography_role", "shout"),
        ("role", "narration"),
        ("container", "spiky"),
        ("origin", "manual"),
        ("ocr_text_region", {"x1": 0, "y1": 0, "x2": 9, "y2": 9}),
    ):
        obj[field] = value
        after = render_input_signature(manifest, 0)
        assert after != before, f"{field} must invalidate the render"
        before = after


def test_moving_the_stitch_core_invalidates_the_render(tmp_path):
    manifest = _manifest(tmp_path, [{"stitch_core": {
        "source_y1": 50, "core_source_y1": 52, "core_source_y2": 68,
    }}])
    before = render_input_signature(manifest, 0)
    manifest["pages"][0]["stitch_core"]["core_source_y1"] = 58
    assert render_input_signature(manifest, 0) != before


def _two_page_chapter() -> list[dict]:
    return [
        {"text_objects": [
            {"id": f"d{i}", "translation": "Lời thoại.", "source_cap_px": 38,
             "typography_role": "dialogue"}
            for i in range(8)
        ]},
        {"text_objects": [
            {"id": "dots", "translation": ".......", "source_cap_px": 8,
             "typography_role": "dialogue"},
        ]},
    ]


def test_finishing_the_chapter_keeps_a_sibling_slice_current(tmp_path):
    pages = _two_page_chapter()
    for obj in pages[0]["text_objects"]:
        obj["translation"] = ""
    manifest = _manifest(tmp_path, pages)
    before = render_input_signature(manifest, 1)
    for obj in pages[0]["text_objects"]:
        obj["translation"] = "Lời thoại."
    assert render_input_signature(manifest, 1) == before, (
        "a sibling's translation is not this page's render input")


def test_sibling_edits_on_another_page_keep_the_render_current(tmp_path):
    manifest = _manifest(tmp_path, _two_page_chapter())
    before = render_input_signature(manifest, 1)
    sibling = manifest["pages"][0]["text_objects"][0]
    sibling["style"] = {"color": "#ffffff"}
    sibling["source_cap_px"] = 40
    assert render_input_signature(manifest, 1) == before


def _font_page() -> dict:
    return {"text_objects": [
        {"id": "auto", "translation": "A", "style": {"font": "dialogue.mac-dinh-3"},
         "font_selection_mode": "auto"},
        {"id": "ai", "translation": "B", "style": {"font": "emphasis.bangers"},
         "font_selection_mode": "ai", "font_ai_id": "emphasis.bangers"},
        {"id": "user", "translation": "C", "style": {"font": "dialogue.roboto"},
         "font_selection_mode": "user"},
        {"id": "plain", "translation": "D", "style": {"font": "default"}},
    ]}


def test_export_request_sends_only_explicit_user_fonts():
    req = _render_request_from_page("abcd1234", 0, _font_page())
    assert req.fonts["auto"] == "auto"
    assert "ai" not in req.fonts, "an AI pick must stay re-resolvable"
    assert req.fonts["user"] == "dialogue.roboto"
    assert "plain" not in req.fonts, "a stored default is not a user pin"


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_chapter_rerender_does_not_turn_auto_or_ai_into_user_pins():
    page = _font_page()
    req = _render_request_from_page("abcd1234", 0, page)
    styles = _request_style_maps(req)
    _resolve_snapshot_fonts(page, styles)
    by_id = {obj["id"]: obj for obj in page["text_objects"]}
    resolved = styles["resolved_fonts"]
    assert by_id["ai"]["font_selection_mode"] == "ai"
    assert resolved["ai"]["font_selection_mode"] == "ai"
    assert resolved["ai"]["font_match"]["reason"] == "ai_selection"
    assert resolved["ai"]["font"] == "emphasis.bangers"
    assert by_id["auto"]["font_selection_mode"] == "auto"
    assert resolved["auto"]["font_match"]["reason"] == "auto_guide"
    assert by_id["user"]["font_selection_mode"] == "user"
    assert resolved["plain"]["font_selection_mode"] == "default"


def test_ocr_reading_invalidates_font_matching_snapshot(tmp_path):
    obj = {"id": "t1", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
           "translation": "Chào", "ocr_text": "HELLO", "auto_generated": True}
    manifest = _manifest(tmp_path, [{"text_objects": [obj]}])
    before = render_input_signature(manifest, 0)
    obj["ocr_text"] = "WORLD"
    assert render_input_signature(manifest, 0) != before


def test_font_match_uses_translation_from_render_request(monkeypatch):
    import numpy as np
    from app.render import visual_font_matcher

    target_text = []
    monkeypatch.setattr(visual_font_matcher, "match_font", lambda raw, obj, target: target_text.append(target))
    page = {"text_objects": [{"id": "t1", "style": {"font": "auto"},
                              "font_selection_mode": "auto", "translation": "previous"}]}
    styles = {"fonts": {}}
    _resolve_snapshot_fonts(page, styles, lambda: np.zeros((10, 10, 3), dtype=np.uint8),
                            translations={"t1": "Chữ mới"})
    assert target_text == ["Chữ mới"]
    assert page["text_objects"][0]["translation"] == "previous"


def test_unrenderable_objects_do_not_join_typography_groups(monkeypatch):
    import numpy as np
    from app.render import typography_groups, visual_font_matcher

    grouped = []
    monkeypatch.setattr(visual_font_matcher, "match_font", lambda *args: None)
    monkeypatch.setattr(typography_groups, "resolve_groups",
                        lambda objects, *args: grouped.extend(obj["id"] for obj in objects))
    page = {"preserve_regions": [{"x1": 20, "y1": 20, "x2": 30, "y2": 30}], "text_objects": [
        {"id": "active", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},
        {"id": "preserved", "region": {"x1": 20, "y1": 20, "x2": 30, "y2": 30}},
        {"id": "missing", "source_missing": True, "region": {"x1": 40, "y1": 40, "x2": 50, "y2": 50}},
    ]}
    _resolve_snapshot_fonts(page, {"fonts": {}}, lambda: np.zeros((60, 60, 3), dtype=np.uint8))
    assert grouped == ["active"]


def test_render_commit_rejects_changed_ocr_during_render(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from app.routers import render_commit
    from app.schemas import RenderRequest

    obj = {"id": "t1", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
           "translation": "Chào", "ocr_text": "HELLO", "auto_generated": True}
    manifest = _manifest(tmp_path, [{"text_objects": [obj]}])
    signature = render_input_signature(manifest, 0)
    obj["ocr_text"] = "WORLD"
    monkeypatch.setattr(render_commit, "get_manifest_lock", lambda _: nullcontext())
    monkeypatch.setattr(render_commit, "load_manifest_raw", lambda _: manifest)
    request = RenderRequest(chapter_id="abcd1234", page_index=0, translations={})
    result = render_commit._commit_render(request, _request_style_maps(request), signature,
                                          tmp_path / "tmp.png", tmp_path / "final.png")
    assert result == (False, None)
    assert not (tmp_path / "final.png").exists()


def test_render_request_translation_resolves_untranslated_state():
    from app.routers.render_commit import _persist_text_object_state
    from app.schemas import RenderRequest

    obj = {"id": "t1", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10},
           "translation": "", "editorial_disposition": "untranslated", "needs_review": True}
    req = RenderRequest(chapter_id="abcd1234", page_index=0, translations={"t1": "Xin chào"})
    _persist_text_object_state({"text_objects": [obj]}, req, _request_style_maps(req))
    assert obj["translation"] == "Xin chào"
    assert "editorial_disposition" not in obj
    assert obj["needs_review"] is True


def _global_group_aliases():
    owner = {"font": "emphasis.anton", "font_selection_mode": "auto",
             "font_match": {"reason": "source_glyph_match"}}
    metadata = {
        "resolved_fonts": {"0:owner": owner},
        "source_colors": {
            "boxes": {"0:b1": {"fill": [12, 12, 12]}, "1:b9": {"fill": [99, 99, 99]}},
            "text_objects": {"0:owner": {"fill": [0, 0, 0]}},
        },
    }
    aliases = (((0, "owner"), "0:owner"), ((1, "mirror"), "0:owner"))
    return owner, metadata, aliases


def test_global_render_metadata_maps_canonical_ids_to_local_owner_page():
    from app.routers.render_commit import _attach_global_metadata

    owner, metadata, aliases = _global_group_aliases()
    styles = {"resolved_fonts": {"local": {"font": "default"}}}
    _attach_global_metadata(styles, metadata, 0, aliases)

    assert styles["resolved_fonts"]["owner"] is owner
    assert styles["resolved_fonts"]["local"]["font"] == "default"
    assert styles["source_colors"] == {
        "boxes": {"b1": metadata["source_colors"]["boxes"]["0:b1"]},
        "text_objects": {"owner": metadata["source_colors"]["text_objects"]["0:owner"]},
    }


def test_global_render_metadata_maps_canonical_ids_to_local_mirror_page():
    from app.routers.render_commit import _attach_global_metadata

    owner, metadata, aliases = _global_group_aliases()
    styles = {}
    _attach_global_metadata(styles, metadata, 1, aliases)

    # The mirror page receives the owner's resolution; page 0's boxes stay on page 0.
    assert styles["resolved_fonts"] == {"mirror": owner}
    assert styles["source_colors"] == {
        "boxes": {"b9": metadata["source_colors"]["boxes"]["1:b9"]},
        "text_objects": {"mirror": metadata["source_colors"]["text_objects"]["0:owner"]},
    }


def test_global_render_metadata_without_changes_keeps_styles_untouched():
    from app.routers.render_commit import _attach_global_metadata

    styles = {"resolved_fonts": {"a": {"font": "default"}}}
    _attach_global_metadata(styles, {}, 0, ())
    assert styles == {"resolved_fonts": {"a": {"font": "default"}}}


def test_identical_byte_rewrite_and_normalized_style_preserve_signature(tmp_path):
    import os
    from app.render.identity import render_artifact_is_current, stamp_render_artifact
    from app.text_objects import DEFAULT_TEXT_OBJECT_STYLE

    base = tmp_path / "clean_000.png"
    out = tmp_path / "page_000.png"
    Image.new("RGB", (32, 32), "white").save(base)
    Image.new("RGB", (32, 32), "white").save(out)
    payload = base.read_bytes()

    obj = {
        "id": "t1",
        "region": {"x1": 0, "y1": 0, "x2": 20, "y2": 20},
        "translation": "Xin chào",
        "style": {"font": "dialogue.mac-dinh-3", "fontSize": "auto"},
        "font_selection_mode": "auto",
    }
    manifest = {"pages": [{"original": str(base), "clean": str(base), "text_objects": [obj]}]}
    sig_before = render_input_signature(manifest, 0)
    stamp_render_artifact(manifest["pages"][0], input_signature=sig_before, output_path=out)

    # Identical-byte rewrite (changed mtime/ctime) + post-commit style normalization must keep current
    base.write_bytes(payload)
    os.utime(base, (1_800_000_000, 1_800_000_000))
    obj["style"] = {**DEFAULT_TEXT_OBJECT_STYLE, "font": "zero-font.auto", "fontSize": "auto", "strokeWidth": "auto", "cornerRadius": 0}
    assert render_input_signature(manifest, 0) == sig_before
    assert render_artifact_is_current(manifest, 0, out) is True


