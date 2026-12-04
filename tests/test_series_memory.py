import asyncio

from app import series_memory
from app.ai_mode import job as ai_job
from app.ai_mode.job import AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS
from app.translation.context import ChapterMemory


def test_chapters_of_one_series_share_a_key_and_a_bare_chapter_url_has_none():
    key = series_memory.series_key("https://asurascans.com/comics/solo-swordmaster-3ec3b16f/chapter/12#resume")
    assert key == "asurascans-com-solo-swordmaster"
    assert series_memory.series_key("https://asurascans.com/comics/solo-swordmaster-99aa11bb/chapter/1") == key
    assert series_memory.series_key("https://example.com/manga/one-piece/chapter-1100") == "example-com-one-piece"
    assert series_memory.series_key("https://mangadex.org/chapter/0f3a") is None
    assert series_memory.series_key("not a url") is None


def test_two_sites_sharing_a_first_domain_label_do_not_share_a_memory():
    # foo.com and foo.bar.com used to collapse onto the same "foo-<slug>" key and
    # silently pool two series' characters, terms and address forms.
    a = series_memory.series_key("https://foo.com/solo-leveling/chapter-1")
    b = series_memory.series_key("https://foo.bar.com/solo-leveling/chapter-1")
    assert a == "foo-com-solo-leveling"
    assert b == "foo-bar-com-solo-leveling"
    assert a != b


def test_overlong_slugs_do_not_collide_by_truncation():
    base = "-".join(["very", "long"] * 60)
    a = series_memory.series_key(f"https://example.com/{base}-a/chapter/1")
    b = series_memory.series_key(f"https://example.com/{base}-b/chapter/1")
    assert a and b and a != b and len(a) <= 100


def test_a_later_chapter_correction_wins_over_a_stale_earlier_entry():
    series = {"names": [{"source": "Raon", "target": "Rayn", "note": "misread in chapter 1"}]}
    chapter = {"names": [{"source": "Raon", "target": "Raon"}]}
    learned = series_memory.learn(series, chapter, [], [], "https://foo.com/a/chapter/2")
    assert [entry["target"] for entry in learned["names"]] == ["Raon"]


def test_a_finished_chapter_with_editorial_blockers_does_not_teach_the_series(monkeypatch):
    url = "https://asurascans.com/comics/solo-swordmaster-3ec3b16f/chapter/1"
    key = series_memory.series_key(url)
    job = ai_job.AIModeJob(job_id="j", settings=AIModeSettings(url=url, provider="openai", model="m"), chapter_id="c1",
                           stage="finish", stages={"finish": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    runner._series = series_memory.load(key)
    runner._memory = ChapterMemory("", {})
    runner._memory.update(1, {"characters": [{"name": "Terna", "note": "goddess"}]}, {}, [])
    runner.report["glossary"] = {"terms": [{"source": "Avatar", "target": "Hóa Thân"}]}
    monkeypatch.setattr("app.routers.export._preflight_copy", lambda manifest, **_: {"blocker_count": 2, "blockers": []})
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter_id: {})
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter_id, manifest: None)
    monkeypatch.setattr(ai_job, "OUTPUT_DIR", series_memory.SERIES_DIR / "out")
    asyncio.run(runner.finish())

    saved = series_memory.load(key)
    assert saved["terms"] == [] and saved["characters"] == [] and saved["chapters"] == []
    assert "Chưa học bộ nhớ truyện" in runner.report["series_memory_deferred"]


def test_what_the_series_settled_wins_and_the_chapter_adds_what_is_new():
    series = {"names": [{"source": "Raon", "target": "Raon"}], "terms": [{"source": "Seven Dragons", "target": "Thất Long"}]}
    chapter = {"names": [{"source": "raon", "target": "Ra-ôn"}, {"source": "Terna", "target": "Terna"}],
               "terms": [{"source": "seven dragons", "target": "Bảy Con Rồng"}]}
    merged = series_memory.settled_glossary(series, chapter)
    assert [n["target"] for n in merged["names"]] == ["Raon", "Terna"]
    assert [t["target"] for t in merged["terms"]] == ["Thất Long"]


def test_the_text_form_round_trips_and_keeps_notes_and_chapters():
    data = series_memory.clean({
        "names": [{"source": "Raon", "target": "Raon", "note": "hero"}], "terms": [{"source": "Avatar", "target": "Hóa Thân"}],
        "address": [{"from": "Raon", "to": "Terna", "self": "tôi", "other": "ngài"}],
        "characters": [{"name": "Raon", "note": "tired hero"}], "notes": "fantasy", "chapters": ["u1"]})
    text = series_memory.to_text(data)
    assert "Raon -> Terna: tôi / ngài" in text and "term: Avatar = Hóa Thân" in text
    back = series_memory.from_text(text + "\n# a comment\nnonsense line", data)
    assert back == data


def test_a_finished_chapter_teaches_the_series_and_the_next_chapter_starts_from_it(monkeypatch):
    url = "https://asurascans.com/comics/solo-swordmaster-3ec3b16f/chapter/1"
    key = series_memory.series_key(url)
    series_memory.save(key, {"names": [{"source": "Raon", "target": "Raon"}], "notes": "fantasy"})
    job = ai_job.AIModeJob(job_id="j", settings=AIModeSettings(url=url, provider="openai", model="m"), chapter_id="c1",
                           stage="finish", stages={"finish": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    runner._series = series_memory.load(key)
    runner._memory = ChapterMemory("", {})
    runner._memory.update(1, {"characters": [{"name": "Terna", "note": "goddess"}],
                              "address": [{"from": "Terna", "to": "Raon", "self": "ta", "other": "ngươi"}]}, {}, [])
    runner.report["glossary"] = {"terms": [{"source": "Avatar", "target": "Hóa Thân"}]}
    monkeypatch.setattr("app.routers.export._preflight_copy", lambda manifest, **_: {"blocker_count": 0, "blockers": []})
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter_id: {})
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter_id, manifest: None)
    monkeypatch.setattr(ai_job, "OUTPUT_DIR", series_memory.SERIES_DIR / "out")
    asyncio.run(runner.finish())

    saved = series_memory.load(key)
    assert [t["target"] for t in saved["terms"]] == ["Hóa Thân"] and saved["chapters"] == [url]
    assert saved["address"] == [{"from": "Terna", "to": "Raon", "self": "ta", "other": "ngươi"}]
    assert saved["characters"] == [{"name": "Terna", "note": "goddess"}] and saved["notes"] == "fantasy"


def test_finish_keeps_an_editor_save_made_while_the_job_ran(monkeypatch):
    url = "https://asurascans.com/comics/solo-swordmaster-3ec3b16f/chapter/1"
    key = series_memory.series_key(url)
    series_memory.save(key, {"names": [{"source": "Raon", "target": "Raon"}]})
    job = ai_job.AIModeJob(job_id="j", settings=AIModeSettings(url=url, provider="openai", model="m"), chapter_id="c1",
                           stage="finish", stages={"finish": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    runner._series = series_memory.load(key)
    runner._memory = ChapterMemory("", {})
    runner._memory.update(1, {"characters": [{"name": "Terna", "note": "goddess"}]}, {}, [])
    runner.report["glossary"] = {"terms": [{"source": "Avatar", "target": "Hóa Thân"}]}
    current = series_memory.load(key)
    current["names"].append({"source": "Editor", "target": "Biên Tập"})
    series_memory.save(key, current)
    monkeypatch.setattr("app.routers.export._preflight_copy", lambda manifest, **_: {"blocker_count": 0, "blockers": []})
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter_id: {})
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter_id, manifest: None)
    monkeypatch.setattr(ai_job, "OUTPUT_DIR", series_memory.SERIES_DIR / "out")
    asyncio.run(runner.finish())

    saved = series_memory.load(key)
    assert {"source": "Editor", "target": "Biên Tập"} in saved["names"], "the editor's mid-run save survives"
    assert [t["target"] for t in saved["terms"]] == ["Hóa Thân"], "the chapter still teaches the series"
    assert saved["characters"] == [{"name": "Terna", "note": "goddess"}]


def test_the_user_reads_and_edits_a_series_memory_by_its_chapter_url():
    import pytest
    from fastapi import HTTPException

    from app.routers.ai_mode import SeriesMemoryRequest, read_series_memory, save_series_memory

    url = "https://asurascans.com/comics/the-newbie-civil-servant-hunts-villains-before-goi-11fe7da3/chapter/1"
    assert read_series_memory(SeriesMemoryRequest(url=url))["text"] == ""
    saved = save_series_memory(SeriesMemoryRequest(url=url, text="Han Seo-jun = Han Seo-jun\nSeo-jun -> boss: tôi / anh"))
    assert saved["text"] == "Han Seo-jun = Han Seo-jun\nSeo-jun -> boss: tôi / anh"
    assert read_series_memory(SeriesMemoryRequest(url=url.replace("/1", "/2")))["text"] == saved["text"]
    with pytest.raises(HTTPException):
        read_series_memory(SeriesMemoryRequest(url="https://mangadex.org/chapter/0f3a"))


def test_legacy_series_migration_does_not_share_conflicting_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(series_memory, "SERIES_DIR", tmp_path)
    url_a = "https://foo.com/solo/chapter-1"
    url_b = "https://foo.bar.com/solo/chapter-1"
    series_memory.save("foo-solo", {"chapters": [url_a, url_b],
                                    "names": [{"source": "A", "target": "Wrong"}]})
    a, b = series_memory.series_key(url_a), series_memory.series_key(url_b)
    assert a != b and a != "foo-solo" and b != "foo-solo"
    assert series_memory.load(a)["names"] == series_memory.load(b)["names"] == []
    assert series_memory.load("foo-solo")["names"]
    series_memory.save("foo-solo", {"chapters": [url_a], "names": [{"source": "A", "target": "Correct"}]})
    assert series_memory.series_key(url_a) == a
    assert series_memory.load(a)["names"][0]["target"] == "Correct"
    assert series_memory.load(b)["names"] == []


def test_manual_series_editor_entries_cannot_be_replaced_by_machine_learning():
    series = series_memory.lock_manual_entries({"names": [{"source": "Raon", "target": "Raon"}]})
    learned = series_memory.learn(series, {"names": [{"source": "raon", "target": "Wrong"}]},
                                  [], [], "https://foo.com/a/chapter-2")
    assert learned["names"] == [{"source": "Raon", "target": "Raon"}]
    assert learned["manual_keys"]["names"] == ["raon"]


def test_typography_learns_consensus_but_not_its_own_previous_guesses():
    def obj(i, font="emphasis.anton", reason="source_glyph_match"):
        return {"id": str(i), "translation": "Chào", "font_selection_mode": "auto",
                "region": {"x1": 0, "y1": i*50, "x2": 100, "y2": i*50+40},
                "style": {"font": font}, "font_match": {
                    "reason": reason, "source_profile": [.6, .4, .06, 1.5, .01],
                    "actual_fonts": [font]}}
    def learn(series, objects):
        return series_memory.learn_typography(series, [{"rendered": True, "text_objects": objects}], "vi")
    assert "typography" not in learn({}, [obj(0), obj(1)])
    series = learn({}, [obj(i) for i in range(3)])
    assert series["typography"]["vi:dialogue:bubble"]["font"] == "emphasis.anton"
    assert series_memory.from_text("", series)["typography"] == series["typography"]
    assert "typography" not in learn({}, [obj(i, reason="series_typography_prior") for i in range(3)])
    assert "typography" not in learn(series, [obj(i, font="dialogue.mac-dinh-3") for i in range(3)])
