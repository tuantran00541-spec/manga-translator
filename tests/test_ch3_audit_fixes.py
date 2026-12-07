"""Regression tests for Ch1-Ch3 JSON log audit fixes."""

from __future__ import annotations

from app.ai_providers import PROVIDERS
from app.editorial_gate import editorial_preflight
from app.parameters import MANIFEST_LOCK_TIMEOUT_SECONDS
from app.render.font_catalog import DEFAULT_FONT
from app.render.font_metrics import _system_cjk_fallback_fonts, drawable
from app.translation.contact_sheet import ContactSheetTranslator, build_script_translate_prompt
from app.translation.request_ledger import RequestLedger


def test_multilingual_script_prompt_and_adaptive_split_on_502(monkeypatch):
    # Vietnamese prompt stays intact
    vi_prompt = build_script_translate_prompt("vi", setting="murim")
    assert "Hán Việt" in vi_prompt
    assert '"vi":' in vi_prompt

    # Korean, Japanese, Chinese prompts use target-specific register rules and "tr" field, without Vietnamese hard-coding
    ko_prompt = build_script_translate_prompt("ko", setting="game")
    assert "Korean" in ko_prompt and "반말" in ko_prompt and '"tr":' in ko_prompt and "Vietnamese" not in ko_prompt
    ja_prompt = build_script_translate_prompt("ja", setting="modern")
    assert "Japanese" in ja_prompt and "敬語" in ja_prompt and "Vietnamese" not in ja_prompt
    zh_prompt = build_script_translate_prompt("zh", setting="cultivation")
    assert "Chinese" in zh_prompt and "在下" in zh_prompt and "Vietnamese" not in zh_prompt

    # Stage 2 splits chunk in half on transient HTTP 502 instead of failing the whole chapter
    translator = ContactSheetTranslator(PROVIDERS["openai"], "deepseek/deepseek-v4.1-flash-1017-free")
    calls: list[int] = []

    def fake_post(self, *, messages, **kwargs):
        user_msg = messages[-1]["content"]
        # Count requested IDs in this chunk
        import json
        json_part = user_msg.split("CHAPTER LINES", 1)[-1]
        json_part = json_part[json_part.index("{"):]
        lines = json.loads(json_part)["lines"]
        calls.append(len(lines))
        if len(lines) > 15:
            raise RuntimeError("HTTP 502: Bad Gateway proxy timeout")
        return {
            "setting": "game",
            "person_names_verbatim": [],
            "cast": [],
            "pairs": [],
            "glossary": [],
            "translations": [{"id": r["id"], "sp": "A", "tr": f"한국어 {r['id']}"} for r in lines],
        }, {"prompt_tokens": 100, "cached_tokens": 50}, 0.0

    monkeypatch.setattr(ContactSheetTranslator, "_post_openai_json", fake_post)
    entries = [
        {"id": f"b{i}", "page": 1, "kind": "dialogue", "cue": "boy", "src": f"Line {i}"}
        for i in range(24)
    ]
    res = translator.translate_script(entries, api_key="k", target_lang="ko", chunk_size=24)
    # First call with 24 lines failed 502 -> split into 12 + 12 and succeeded completely
    assert calls == [24, 12, 12]
    assert len(res.translations) == 24
    assert res.translations["b0"] == "한국어 b0"
    assert not res.missing_ids


def test_cjk_system_font_fallback_covers_hangul():
    if not _system_cjk_fallback_fonts():
        return
    spec, out_text = drawable(DEFAULT_FONT, "안녕하세요 테스트")
    assert out_text == "안녕하세요 테스트"
    assert spec is not None


def test_seam_mirror_accounted_when_owner_is_blank_kind_or_preserved():
    manifest = {
        "chapter_id": "testseam",
        "pages": [
            {
                "original": "p0.png",
                "clean": "c0.png",
                "boxes": [{"id": "b0", "x1": 10, "y1": 10, "x2": 100, "y2": 50, "safe_to_inpaint": True}],
                "text_objects": [
                    {
                        "id": "owner_sfx",
                        "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 50},
                        "source_boxes": ["b0"],
                        "translation": "",
                        "translation_attempted": True,
                        "vision_kind": "sfx",
                    }
                ],
            },
            {
                "original": "p1.png",
                "clean": "c1.png",
                "boxes": [{"id": "b1", "x1": 10, "y1": 10, "x2": 100, "y2": 50, "safe_to_inpaint": True}],
                "text_objects": [
                    {
                        "id": "mirror_sfx",
                        "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 50},
                        "source_boxes": ["b1"],
                        "seam_owner": {"page": 0, "id": "owner_sfx"},
                        "translation": "",
                    }
                ],
            },
        ],
    }
    preflight = editorial_preflight(manifest)
    kinds = {b["kind"] for b in preflight["blockers"]}
    assert "seam_mirror_unaccounted" not in kinds


def test_request_ledger_admits_setting_detection_and_lock_timeout_raised():
    assert MANIFEST_LOCK_TIMEOUT_SECONDS >= 90.0
    ledger = RequestLedger()
    ledger.configure_chapter(total_requests=10, budget_usd=0.30, tracks_cost=False, cancel_check=lambda: False)
    assert ledger._denial("ai_mode:setting", "primary") is None
    assert ledger._denial("ai_mode:unknown_task", "primary") == "task_not_in_chapter_plan"
