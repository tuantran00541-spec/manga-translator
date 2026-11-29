import asyncio
import contextlib
import json

import app.ai_mode.job as ai_job
from app.ai_mode import polish
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_mode.vision_json import VisionJSONResult
from app.ai_providers import PROVIDERS


def _obj(obj_id, translation, source="Get out of here now!", role="dialogue"):
    return {"id": obj_id, "translation": translation, "source_read": source, "typography_role": role}


def test_only_translated_speech_with_a_source_and_three_words_is_graded():
    pages = [{"text_objects": [
        _obj("a", "Cút khỏi đây ngay!"),
        _obj("b", "Dám mơ ước", role="title"),
        _obj("c", "Đi thôi"),
        _obj("d", "Không có gì đâu", source=""),
        _obj("e", ""),
    ]}, {"text_objects": [_obj("f", "Tôi sẽ không đi đâu cả.")]}]
    lines = polish.collect_lines(pages, [0, 1])
    assert [(line.page_index, line.id) for line in lines] == [(0, "a"), (1, "f")]
    assert lines[1].before == "Không có gì đâu", "neighbours are the translated lines around it"
    assert "SOURCE: Get out of here now!" in polish.line_state(lines[0])


def test_low_scores_name_the_problem_and_quality_is_one_scale():
    assert polish.problems({"natural": 3.0, "clear": 2.0, "faithful": 2.0}) == []
    assert polish.problems({"natural": 1.0, "clear": 2.0, "faithful": 0.5}) == [
        polish.PROBLEMS["natural"], polish.PROBLEMS["faithful"]]
    assert polish.quality({"natural": 3.0, "clear": 2.0, "faithful": 2.0}) == 1.0


def test_rewrites_keep_only_known_ids_and_text(monkeypatch):
    monkeypatch.setattr(polish, "request_vision_json", lambda *a, **k: VisionJSONResult(
        {"rewrites": [{"id": "a", "text": "Biến khỏi đây ngay…"}, {"id": "zz", "text": "x"}, {"id": "f", "text": " "}]},
        {}, None))
    lines = [polish.Line(0, "a", "s", "t"), polish.Line(0, "f", "s", "t")]
    assert polish.rewrite(PROVIDERS["openai"], "m", "k", lines, {}) == ({"a": "Biến khỏi đây ngay..."}, None)


def test_the_stage_keeps_a_rewrite_only_when_the_judge_grades_it_better(monkeypatch):
    pages = [{"text_objects": [_obj("a", "Ngươi hãy ra khỏi nơi này lập tức!"), _obj("b", "Tôi đi ngay bây giờ.")]}]
    graded = {"Ngươi hãy ra khỏi nơi này lập tức!": {"natural": 1.0, "clear": 2.0, "faithful": 2.0},
              "Tôi đi ngay bây giờ.": {"natural": 1.2, "clear": 2.0, "faithful": 2.0},
              "Cút khỏi đây ngay!": {"natural": 2.8, "clear": 2.0, "faithful": 2.0},
              "Tôi đi luôn đây.": {"natural": 0.5, "clear": 1.0, "faithful": 1.0}}
    monkeypatch.setattr(polish, "judge_batch", lambda provider, key, items, model, cost: [graded[state.split("\n")[1].split(": ", 1)[1]] for state, asked in items])
    monkeypatch.setattr(polish, "rewrite", lambda *a: ({"a": "Cút khỏi đây ngay!", "b": "Tôi đi luôn đây."}, None))
    job = AIModeJob("j", AIModeSettings(url="u", provider="openai", model="m", polish=True))
    job.stages = {"polish": {}}
    job.stage = "polish"
    runner = AIModeRunner(job, PROVIDERS["openai"], "k")
    saved = []
    monkeypatch.setattr(runner, "_manifest", lambda: {"pages": pages})
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_save_polished", lambda lines: saved.extend((line.id, line.text) for line in lines))

    async def no_seams():
        return []

    monkeypatch.setattr(runner, "_sync_seams", no_seams)
    asyncio.run(runner.polish())
    assert saved == [("a", "Cút khỏi đây ngay!")], "the worse rewrite of b is dropped"
    stats = runner.report["polish"]
    assert (stats["judged"], stats["flagged"], stats["rewritten"], stats["still_flagged"]) == (2, 2, 1, 1)


def test_the_stage_does_nothing_when_off():
    job = AIModeJob("j", AIModeSettings(url="u", provider="openai", model="m"))
    job.stages = {"polish": {}}
    job.stage = "polish"
    runner = AIModeRunner(job, PROVIDERS["openai"], "k")
    asyncio.run(runner.polish())
    assert runner.report["polish"]["judged"] == 0 and job.stages["polish"]["detail"] == "Tắt"


def _manifest_runner(monkeypatch, manifest):
    job = AIModeJob("j", AIModeSettings(url="u", provider="openai", model="m", polish=True))
    job.stages = {"polish": {}}
    job.stage = "polish"
    runner = AIModeRunner(job, PROVIDERS["openai"], "k")
    monkeypatch.setattr(ai_job, "get_manifest_lock", lambda chapter_id: contextlib.nullcontext())
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter_id: manifest)
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter_id, data: None)
    import app.dependencies as deps
    monkeypatch.setattr(deps.pipeline, "_sync_output_dir", lambda *a, **k: None)
    return runner


def test_save_polished_gates_rewrites_like_the_translate_commit(monkeypatch):
    manifest = {"pages": [{"text_objects": [
        _obj("a", "Tôi đi đây."),
        _obj("b", "Ngươi hãy ra khỏi nơi này lập tức!"),
        _obj("c", "Không sao đâu."),
    ]}]}
    runner = _manifest_runner(monkeypatch, manifest)
    lines = [
        polish.Line(0, "a", "Get out of here now!", "SENIOR BROTHER!"),
        polish.Line(0, "b", "Get out of here now!", "Cút khỏi đây ngay!\nCút khỏi đây ngay!"),
        polish.Line(0, "c", "It is fine.", "你好世界"),
        polish.Line(0, "zz", "Missing.", "Chạy đi!"),
    ]
    committed, dropped = runner._save_polished(lines)
    assert (committed, dropped) == ({"b"}, 2)
    objs = {obj["id"]: obj for obj in manifest["pages"][0]["text_objects"]}
    assert objs["a"]["translation"] == "Tôi đi đây." and "polished_from" not in objs["a"]
    assert lines[0].text == "Tôi đi đây.", "a dropped rewrite leaves the line on its original text"
    assert objs["b"]["translation"] == "Cút khỏi đây ngay!" and objs["b"]["polished_from"] == (
        "Ngươi hãy ra khỏi nơi này lập tức!")
    assert objs["c"]["translation"] == "Không sao đâu."
    stats = runner.report["polish"]
    assert stats["gate_dropped"] == 2
    assert [(item["id"], item["dropped"]) for item in stats["gate_dropped_samples"]] == [
        ("a", "SENIOR BROTHER!"), ("c", "你好世界")]


def test_save_polished_commits_the_gate_filtered_text_not_the_raw_rewrite(monkeypatch):
    manifest = {"pages": [{"text_objects": [_obj("d", "Đúng vậy.")] }]}
    runner = _manifest_runner(monkeypatch, manifest)
    lines = [polish.Line(0, "d", "That's right!", "Đúng vậy\nSENIOR BROTHER!")]
    committed, dropped = runner._save_polished(lines)
    assert (committed, dropped) == ({"d"}, 0)
    assert manifest["pages"][0]["text_objects"][0]["translation"] == "Đúng vậy"
    assert lines[0].text == "Đúng vậy"


def test_the_stage_drops_a_judge_approved_rewrite_the_script_gate_trips(monkeypatch):
    pages = [{"text_objects": [_obj("a", "Ngươi hãy ra khỏi nơi này lập tức!")]}]
    manifest = {"pages": pages}
    graded = {"Ngươi hãy ra khỏi nơi này lập tức!": {"natural": 1.0, "clear": 2.0, "faithful": 2.0},
              "SENIOR BROTHER!": {"natural": 2.8, "clear": 2.0, "faithful": 2.0}}
    monkeypatch.setattr(polish, "judge_batch", lambda provider, key, items, model, cost: [graded[state.split("\n")[1].split(": ", 1)[1]] for state, asked in items])
    monkeypatch.setattr(polish, "rewrite", lambda *a: ({"a": "SENIOR BROTHER!"}, None))
    runner = _manifest_runner(monkeypatch, manifest)
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])

    async def no_seams():
        return []

    monkeypatch.setattr(runner, "_sync_seams", no_seams)
    asyncio.run(runner.polish())
    assert pages[0]["text_objects"][0]["translation"] == "Ngươi hãy ra khỏi nơi này lập tức!"
    stats = runner.report["polish"]
    assert (stats["judged"], stats["flagged"], stats["rewritten"]) == (1, 1, 0)
    assert stats["gate_dropped"] == 1 and stats["samples"] == []
    assert [(item["id"], item["dropped"]) for item in stats["gate_dropped_samples"]] == [("a", "SENIOR BROTHER!")]


def test_the_judge_reads_each_line_flat_and_ignores_noise_level_gains():
    state = polish.line_state(polish.Line(0, "a", "I HAVE BEEN\nMARKED...", "Mình đã bị\nđánh dấu..."))
    assert "TRANSLATION (Vietnamese): Mình đã bị đánh dấu...\n" in state and "SOURCE: I HAVE BEEN MARKED..." in state
    old = {"natural": 2.51, "clear": 1.78, "faithful": 1.91}
    assert not polish.better({"natural": 2.57, "clear": 1.79, "faithful": 1.93}, old), "adding 'các' is not a rewrite"
    assert polish.better({"natural": 2.83, "clear": 1.9, "faithful": 1.97}, old)


def test_the_judge_sees_the_speakers_settled_address_and_the_glossary_terms_in_the_line():
    memory = {"glossary": {"names": [{"source": "Sunny", "target": "Sunny"}, {"source": "Nephis", "target": "Nephis"}],
                           "terms": [{"source": "Nightmare Spell", "target": "Bùa Chú Ác Mộng"}],
                           "address": [{"from": "Sunny", "to": "Nephis", "self": "tôi", "other": "cô"}]},
              "address": [{"from": "Sunny", "to": "Nephis", "self": "tôi", "other": "cô"},
                          {"from": "Nephis", "to": "Sunny", "self": "tôi", "other": "cậu"}]}
    line = polish.Line(0, "a", "The Nightmare Spell took me, Nephis.", "Bùa chú bắt tôi rồi, Nephis.", speaker="Sunny")
    state = polish.line_state(line, memory=memory)
    assert "SPEAKER: Sunny" in state and 'self "tôi"; to Nephis: "cô"' in state and "cậu" not in state
    assert "Nightmare Spell = Bùa Chú Ác Mộng" in state and "Sunny = Sunny" not in state
    assert "settled" in polish.questions(line, memory)
    assert "settled" not in polish.questions(polish.Line(0, "b", "Run!", "Chạy!"), memory)
    assert polish.problems({"natural": 3.0, "clear": 2.0, "faithful": 2.0, "settled": 0.4}) == [polish.PROBLEMS["settled"]]


def test_address_is_asked_only_when_the_line_names_the_speaker_or_the_listener():
    memory = {"address": [{"from": "Sunny", "to": "Nephis", "self": "tôi", "other": "cô"}]}
    line = lambda source: polish.Line(0, "a", source, "x", speaker="Sunny")  # noqa: E731
    assert polish.settled(line("Madness takes root in human hearts."), memory)[0] == []
    assert polish.settled(line("Are you lost?"), memory)[0] == ['to Nephis: "cô"']
    assert polish.settled(line("I'm lost."), memory)[0] == ['self "tôi"']
    assert polish.settled(line("너 길을 잃었어?"), memory)[0] == ['self "tôi"', 'to Nephis: "cô"'], "other languages are always asked"


def test_address_shows_only_what_holds_for_any_listener_and_a_rewrite_keeps_its_voice():
    memory = {"address": [{"from": "Hero", "to": "Goddess", "self": "ta", "other": "ngươi"},
                          {"from": "Hero", "to": "Maid", "self": "tôi", "other": "cô"}]}
    line = polish.Line(0, "a", "How did I pull that off?", "Sao mình làm được vậy?", speaker="Hero")
    assert polish.settled(line, memory)[0] == [], "two self forms: the listener decides, so nothing is settled"
    old = {"natural": 2.6, "clear": 1.87, "faithful": 1.85, "settled": 0.15}
    assert not polish.better({"natural": 2.35, "clear": 1.87, "faithful": 1.86, "settled": 0.91}, old)
    assert polish.better({"natural": 2.55, "clear": 1.87, "faithful": 1.86, "settled": 0.91}, old)


def test_the_judge_and_the_rewrite_follow_the_target_language():
    line = polish.Line(0, "a", "Run!", "¡Corre ya!")
    assert "TRANSLATION (Spanish): ¡Corre ya!" in polish.line_state(line, language="Spanish")
    asked = polish.questions(line, {}, "Spanish")
    assert "as Spanish" in asked["natural"]["instructions"] and "Vietnamese" not in json.dumps(asked)
    assert polish.questions(line, {}) == polish.QUESTIONS, "Vietnamese keeps the calibrated wording"


def test_batch_judge_rejects_invalid_scores_without_applying_them_to_other_lines(monkeypatch):
    requests = []

    def request(*args, **kwargs):
        requests.append(kwargs)
        return VisionJSONResult({'results': [
            {'id': 1, 'scores': {'clear': 99}},
            {'id': 0, 'scores': {'clear': 2}},
        ]}, {}, 0.001)

    monkeypatch.setattr(polish, 'request_vision_json', request)
    charged = []
    items = [('one', {'clear': polish.QUESTIONS['clear']}), ('two', {'clear': polish.QUESTIONS['clear']})]
    result = polish.judge_batch(PROVIDERS['openai'], 'k', items, 'm', charged.append)
    assert result == [{'clear': 2.0}, None]
    assert charged == [0.001] and len(requests) == 1


def test_polish_waits_for_cost_before_starting_next_batch(monkeypatch):
    from dataclasses import replace

    pages = [{'text_objects': [_obj(str(i), 'Tôi sẽ đi ngay bây giờ.') for i in range(17)]}]
    for provider_id, expected_size in [('openai', 8), ('manga-cloud', 1)]:
        provider = replace(PROVIDERS['openai'], id=provider_id, tracks_cost=True)
        job = AIModeJob('j', AIModeSettings(url='u', provider='openai', model='m', polish=True, budget_usd=0.01))
        job.stages, job.stage = {'polish': {}}, 'polish'
        runner = AIModeRunner(job, provider, 'k')
        monkeypatch.setattr(runner, '_manifest', lambda: {'pages': pages})
        monkeypatch.setattr(runner, '_active_pages', lambda: [0])
        calls = []

        def judge_batch(_provider, _key, items, _model, add_cost):
            calls.append(len(items))
            # Stage 2.6: an unknown cost no longer exhausts the budget
            # (_add_cost skips None), so the gating contract is exercised
            # with a genuine spend that exhausts the 0.01 budget instead.
            add_cost(0.01)
            return [{'natural': 3.0, 'clear': 2.0, 'faithful': 2.0} for _ in items]

        monkeypatch.setattr(polish, 'judge_batch', judge_batch)
        asyncio.run(runner.polish())
        assert calls == [expected_size]
        assert runner._remaining_budget() == 0.0


def test_polish_does_not_overwrite_an_edit_made_during_model_call(monkeypatch):
    manifest = {"pages": [{"text_objects": [
        {"id": "a", "translation": "Tôi tự sửa.", "auto_translation": "Bản cũ."},
    ]}]}
    runner = _manifest_runner(monkeypatch, manifest)
    line = polish.Line(0, "a", "source", "Model viết lại.", original_text="Bản cũ.")

    committed, dropped = runner._save_polished([line])

    assert not committed and dropped == 0
    assert manifest["pages"][0]["text_objects"][0]["translation"] == "Tôi tự sửa."
    assert line.text == "Tôi tự sửa."
