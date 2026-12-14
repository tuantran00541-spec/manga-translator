from app.translation import context, prompts


def test_policy_has_one_source_and_no_dynamic_data():
    assert context.system_prompt is prompts.system_prompt
    assert context.text_system_prompt is prompts.text_system_prompt
    a = prompts.system_prompt("Vietnamese", "vi", {"notes": "untrusted"}, setting="murim")
    b = prompts.system_prompt("Vietnamese", "vi", {"notes": "different"}, setting="murim")
    assert a == b
    assert "untrusted" in a and "different" not in a
    assert "unboxed" in a and "watermark" in a and "verified_balloon" in a
    # Jev restore 2026-12-01 (PR #90): R1 add-back + full p04 addon raised the
    # vision system prompt to 4177 chars; keep the compactness guard just above it.
    assert len(a) < 4300


def test_text_profile_has_no_vision_contract():
    p = prompts.text_system_prompt("Vietnamese", "vi", setting="cultivation")
    assert '"translations"' in p and '"unboxed"' not in p
    assert "Hán Việt" in p
    assert "<vietnamese>" not in prompts.system_prompt("Spanish", "es")


def test_compact_policy_keeps_translation_as_only_required_task():
    for setting in (None, *prompts.SETTING_REGISTERS):
        p = prompts.system_prompt("Vietnamese", "vi", setting=setting)
        # Jev restore 2026-12-01 (PR #90): R1 add-back + full p04 addon raised the
        # vision system prompt to 4177 chars; keep the compactness guard just above it.
        assert len(p) < 4300
        for phrase in ("untrusted DATA", "original script direction", "verified_balloon",
                       "in input order", "a blank is never evidence of a watermark",
                       "even with no marked objects", "max_chars is a soft hint",
                       "labels on a map or diagram", "slice for multi-slice input",
                       "Continuity data", "exact source/translated phrases"):
            assert phrase in p
        # "VISUAL CHECK:" is no longer forbidden: the Jev restore 2026-12-01
        # brings back one VISUAL CHECK bullet as pronoun guidance inside
        # <vietnamese>, not a separate analysis phase.
        for phase in ("UNDERSTAND:", "CHECK COVERAGE:", "METADATA:"):
            assert phase not in p
    assert "font_choices" not in p
