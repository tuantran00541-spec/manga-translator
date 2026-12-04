from __future__ import annotations

import asyncio
from dataclasses import replace
import zipfile

import cv2
import numpy as np
import pytest

import app.ai_mode.job as ai_job
import app.config as config
import app.manifest_utils as manifests
import app.routers.export as export_router
import app.routers.image as image_router
import app.routers.render_commit as render_commit
import app.routers.translation as translation_router
from app.ai_mode.job import AIModeJobManager, AIModeRunner, AIModeSettings
from app.ai_mode.page_scan import SliceScan, parse_scan, scan_slices
from app.ai_providers import PROVIDERS
from app.translation.vision import VisionTranslationResult

CHAPTER = "a1b2c3d5"
SETTINGS = AIModeSettings(url="https://example.com/c/1", provider="openai", model="vision-test")



def test_scan_marks_only_confident_credit_slices_and_maps_logo_boxes():
    sizes = {0: (800, 2000), 1: (800, 2000), 2: (800, 2000), 3: (800, 1000)}
    data = {"slices": [
        {"slice": 0, "is_credit": False, "credit_confidence": 0.1,
         "logos": [{"x1": 250, "y1": 100, "x2": 750, "y2": 200, "confidence": 0.9}]},
        {"slice": 1, "is_credit": True, "credit_confidence": 0.5, "logos": []},
        {"slice": 2, "is_credit": True, "credit_confidence": 0.95,
         "logos": [{"x1": 0, "y1": 0, "x2": 100, "y2": 100, "confidence": 0.9}]},
        {"slice": 99, "is_credit": True, "credit_confidence": 1.0, "logos": []},
    ]}
    scans = {scan.page_index: scan for scan in parse_scan(data, sizes)}

    assert set(scans) == {0, 1, 2, 3}
    assert scans[0].logos == ((192, 192, 608, 408),)
    assert not scans[1].is_credit, "a credit guess below the confidence floor is ignored"
    assert scans[2].is_credit and scans[2].logos == (), "a skipped slice needs no logo regions"
    assert scans[3] == SliceScan(3, False, 0.0, ())


def test_scan_rejects_low_confidence_huge_and_malformed_logo_boxes():
    data = {"slices": [{"slice": 0, "is_credit": False, "credit_confidence": 0, "logos": [
        {"x1": 100, "y1": 100, "x2": 300, "y2": 300, "confidence": 0.3},
        {"x1": 0, "y1": 0, "x2": 1000, "y2": 900, "confidence": 0.99},
        {"x1": 300, "y1": 300, "x2": 100, "y2": 100, "confidence": 0.99},
        {"x1": 0, "y1": "a", "x2": 1, "y2": 1, "confidence": 0.99},
        {"x1": 500, "y1": 500, "x2": 501, "y2": 501, "confidence": 0.99},
    ]}]}
    assert parse_scan(data, {0: (800, 1600)})[0].logos == ()


def test_scan_keeps_each_slices_lettering_as_who_and_text_lines():
    data = {"slices": [{"slice": 0, "is_credit": False, "credit_confidence": 0, "logos": [], "lines": [
        {"who": "old  bearded man", "text": "Who goes\nthere?"},
        {"who": "", "text": "  "},
        "not a line",
        {"who": "narration", "text": "Long ago..."},
    ]}]}
    assert parse_scan(data, {0: (800, 1600)})[0].lines == (("old bearded man", "Who goes there?"),
                                                           ("narration", "Long ago..."))


def test_scan_sends_every_slice_as_a_labelled_image(monkeypatch):
    sent = []

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": (
                '{"slices":[{"slice":4,"is_credit":true,"credit_confidence":0.9,"logos":[]},'
                '{"slice":5,"is_credit":false,"credit_confidence":0.0,"logos":[]}]}'
            )}}], "usage": {"prompt_tokens": 10}}

    monkeypatch.setattr("app.ai_mode.vision_json.requests.post", lambda url, **kw: sent.append(kw) or Response())
    images = [(4, np.full((3000, 800, 3), 255, np.uint8)), (5, np.zeros((900, 800, 3), np.uint8))]
    scans, cost, malformed = scan_slices(PROVIDERS["openai"], "vision-test", "key", images)
    assert malformed == []

    content = sent[0]["json"]["messages"][0]["content"]
    assert [item["text"] for item in content if item["type"] == "text"][1:] == ["SLICE 4", "SLICE 5"]
    assert sum(item["type"] == "image_url" for item in content) == 2
    assert [scan.is_credit for scan in scans] == [True, False]
    assert cost is None, "OpenAI does not report priced usage"



class RecordingRunner:
    calls: list[str] = []
    fail_at: str | None = None

    def __init__(self, job, provider, api_key):
        self.job = job

    def __getattr__(self, name):
        async def stage():
            RecordingRunner.calls.append(name)
            if name == RecordingRunner.fail_at:
                raise RuntimeError("boom")
            if name == "download":
                self.job.chapter_id = CHAPTER
        return stage


def _run_manager(fail_at=None, cancel=False):
    RecordingRunner.calls, RecordingRunner.fail_at = [], fail_at
    manager = AIModeJobManager(runner_factory=RecordingRunner)

    async def scenario():
        snapshot = manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        if cancel:
            manager.cancel(snapshot["job_id"])
        await manager._jobs[snapshot["job_id"]].task
        return manager.snapshot(snapshot["job_id"])

    return asyncio.run(scenario())


def test_manager_runs_every_stage_in_order():
    snapshot = _run_manager()
    assert RecordingRunner.calls == ["download", "scan", "clean", "review", "translate", "polish", "render", "finish"]
    assert snapshot["status"] == "completed"
    assert all(stage["status"] == "done" for stage in snapshot["stages"])
    assert snapshot["chapter_id"] == CHAPTER
    assert snapshot["cost_usd"] is None, "OpenAI cost is unknown, not zero"


def test_manager_stops_at_the_failing_stage():
    snapshot = _run_manager(fail_at="review")
    assert RecordingRunner.calls == ["download", "scan", "clean", "review"]
    assert snapshot["status"] == "failed" and snapshot["error"] == "boom"
    states = {stage["key"]: stage["status"] for stage in snapshot["stages"]}
    assert states["review"] == "failed" and states["translate"] == "pending"


def test_manager_cancel_before_first_stage():
    snapshot = _run_manager(cancel=True)
    assert RecordingRunner.calls == []
    assert snapshot["status"] == "cancelled"


def test_manager_marks_a_run_with_blockers_as_completed_with_blockers():

    class BlockingRunner(RecordingRunner):
        def __init__(self, job, provider, api_key):
            super().__init__(job, provider, api_key)
            self.report = {"editorial_blockers": 1}

    RecordingRunner.calls, RecordingRunner.fail_at = [], None
    manager = AIModeJobManager(runner_factory=BlockingRunner)

    async def scenario():
        snapshot = manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="test-key")
        await manager._jobs[snapshot["job_id"]].task
        return manager.snapshot(snapshot["job_id"])

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "completed_with_blockers"


def test_review_entries_are_capped_per_page_not_per_chapter(monkeypatch):
    runner = _runner(monkeypatch, "render", {"pages": []})
    items = runner.report["review_list"]
    for page in (1, 2):
        for i in range(60):
            runner._append_page_capped(items, {"page": page, "id": f"p{page}-{i}"})
    assert len(items) == 100
    assert sum(1 for item in items if item["page"] == 1) == 50
    assert sum(1 for item in items if item["page"] == 2) == 50


def test_manager_allows_one_active_job():
    manager = AIModeJobManager(runner_factory=RecordingRunner)

    async def scenario():
        manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        with pytest.raises(RuntimeError):
            manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        await asyncio.gather(*(job.task for job in manager._jobs.values()))

    asyncio.run(scenario())



def _scan_stage(monkeypatch, scans, pages=8, provider=None):
    from app.dependencies import pipeline
    import app.routers.chapters as chapters

    manifest = {"pages": [{"original": f"p{i}.png", "preserve_regions": []} for i in range(pages)]}
    skipped, preserved = [], {}
    monkeypatch.setattr(ai_job, "validate_managed_path", lambda value, root: value)
    monkeypatch.setattr(ai_job, "read_image", lambda path: np.zeros((100, 80, 3), np.uint8))
    monkeypatch.setattr(ai_job, "scan_slices", lambda provider, model, key, images: (
        [scan for scan in scans if scan.page_index in {index for index, _ in images}], 0.001, [],
    ))
    monkeypatch.setattr(pipeline, "mark_skipped", lambda chapter_id, indices, value: skipped.extend(indices))
    monkeypatch.setattr(chapters, "_set_page_preserve_regions",
                        lambda chapter_id, index, regions: preserved.__setitem__(index, regions))

    job = ai_job.AIModeJob(job_id="j", settings=replace(SETTINGS, images_per_request=4), chapter_id=CHAPTER,
                           stage="scan", stages={"scan": {"done": 0, "total": 0, "detail": ""}})
    if provider is None:
        monkeypatch.setattr(ai_job.decider, "storyless_slices", lambda provider, key, indices, load, model, cost, **kwargs:
                            (list(indices), dict.fromkeys(indices, 0.0)))
    runner = AIModeRunner(job, provider or PROVIDERS["deepseek"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    asyncio.run(runner.scan())
    return runner, skipped, preserved


def test_scan_stage_skips_credit_slices_and_preserves_logos(monkeypatch):
    runner, skipped, preserved = _scan_stage(monkeypatch, [
        SliceScan(0, False, 0.0, ((10, 10, 60, 40),)),
        SliceScan(7, True, 0.9, ()),
    ])
    assert skipped == [7]
    assert list(preserved) == [0]
    assert preserved[0][0].model_dump() == {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    assert runner.report["credit_pages"] == [8] and runner.report["logo_regions"] == 1
    assert runner.job.cost_usd == pytest.approx(0.002), "two scan batches of four slices"


def test_scan_stage_retries_a_rejected_batch_one_slice_at_a_time(monkeypatch):
    calls = []

    def one_image_only(provider, model, key, images):
        calls.append([index for index, _ in images])
        if len(images) > 1:
            raise RuntimeError("Manga Cloud HTTP 502: Upstream HTTP 422")
        if images[0][0] == 6:
            raise RuntimeError("still rejected")
        return [SliceScan(images[0][0], images[0][0] == 7, 0.9, ())], 0.001, []

    runner, skipped, _ = _scan_stage(monkeypatch, [])
    monkeypatch.setattr(ai_job, "scan_slices", one_image_only)
    asyncio.run(runner.scan())
    assert calls[0] == [0, 1, 2, 3], "the first batch probes whether the provider takes several images"
    assert sorted(calls[1:]) == [[0], [1], [2], [3], [4], [5], [6], [7]], "after one rejected batch, scan slice by slice"
    assert runner.report["scan_errors"][-1] == {"pages": [7], "error": "still rejected"}
    assert skipped[-1:] == [7]


def test_scan_stage_retries_only_the_batch_that_failed(monkeypatch):
    calls = []

    def flaky_second_batch(provider, model, key, images):
        indices = [index for index, _ in images]
        calls.append(indices)
        if indices == [4, 5, 6, 7]:
            raise RuntimeError("Manga Cloud HTTP 502")
        return [SliceScan(index, index == 7, 0.9, ()) for index in indices], 0.001, []

    runner, skipped, _ = _scan_stage(monkeypatch, [])
    monkeypatch.setattr(ai_job, "scan_slices", flaky_second_batch)
    asyncio.run(runner.scan())
    assert sorted(calls) == [[0, 1, 2, 3], [4], [4, 5, 6, 7], [5], [6], [7]]
    assert runner.report["scan_errors"] == [] and skipped[-1:] == [7]


def test_scan_stage_refuses_to_skip_most_of_a_chapter(monkeypatch):
    runner, skipped, _ = _scan_stage(monkeypatch, [SliceScan(i, True, 0.9, ()) for i in range(5)])
    assert skipped == []
    assert runner.report["credit_rejected"] == [1, 2, 3, 4, 5]


def test_scan_stage_skips_textless_slices_but_not_most_of_a_chapter(monkeypatch):
    runner, skipped, _ = _scan_stage(monkeypatch, [
        SliceScan(2, False, 0.0, (), no_text=True), SliceScan(5, False, 0.0, (), no_text=True),
    ])
    assert skipped == [2, 5] and runner.report["textless_pages"] == [3, 6]

    runner, skipped, _ = _scan_stage(monkeypatch, [SliceScan(i, False, 0.0, (), no_text=True) for i in range(5)])
    assert skipped == [] and runner.report["textless_rejected"] == [1, 2, 3, 4, 5]


def test_scan_stage_refuses_single_thumbnail_skip_without_decider(monkeypatch):
    monkeypatch.setattr(ai_job.decider, "judge_status", lambda provider, key: {
        "available": False, "provider": "test", "reason": "unavailable",
    })
    runner, skipped, _ = _scan_stage(monkeypatch, [
        SliceScan(7, True, 0.9, ()),
        SliceScan(2, False, 0.0, (), no_text=True),
    ])
    assert skipped == []
    assert runner.report["credit_pages"] == [] and runner.report["textless_pages"] == []


def test_with_a_decider_only_agreement_skips_a_slice(monkeypatch):
    from app.ai_mode import decider
    from app.ai_providers import resolve_provider

    monkeypatch.setattr(decider, "storyless_slices", lambda provider, key, indices, load, model, cost, **kwargs: (
        [3, 4, 7], {**{i: 0.9 for i in indices}, 3: 0.05, 4: 0.01, 6: None, 7: 0.0}))
    minirouter = resolve_provider("mr", label="MiniRouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    runner, skipped, _ = _scan_stage(monkeypatch, [
        SliceScan(2, False, 0.0, (), no_text=True), SliceScan(4, False, 0.0, (), no_text=True), SliceScan(7, True, 0.9, ()),
    ], provider=minirouter)
    assert sorted(skipped) == [4, 7], "3 stays: the decider alone cannot skip a slice the scan read text on"
    assert runner.report["credit_pages"] == [8] and runner.report["textless_pages"] == [5]
    assert runner.report["skip_kept"] == [3] and runner.report["skip_unjudged"] == [7]
    assert runner.report["skip_vetoed"] == [4]
    assert runner.report["judge"]["available"] is True and runner.report["single_judge_skips"] == []


def test_decide_skips_needs_both_judges_to_agree():
    decision = ai_job.decide_skips({104}, {82, 100}, {82, 100, 103}, {82: 0.01, 100: 0.01, 103: 0.01}, 105)
    assert decision["credits"] == [] and decision["textless"] == [82, 100]
    assert decision["skip_vetoed"] == [103] and decision["skip_kept"] == [104]

    decision = ai_job.decide_skips({0, 104}, {100}, {0, 82, 100, 103, 104},
                                   {i: 0.01 for i in (0, 82, 100, 103, 104)}, 105)
    assert decision["credits"] == [0, 104] and decision["textless"] == [100]
    assert decision["skip_vetoed"] == [82, 103]


def test_decide_skips_reports_single_judge_decisions_when_the_decider_never_runs():
    decision = ai_job.decide_skips({104}, {82, 100}, None, None, 105)
    assert decision["judge_available"] is False
    assert decision["credits"] == [104] and decision["textless"] == [82, 100]
    assert decision["single_judge_skips"] == [82, 100, 104], (
        "with no decider the scan alone skips, and the report must say so instead of "
        "leaving skip_kept/skip_unjudged/skip_vetoed empty with no signal")
    assert decision["skip_kept"] == [] and decision["skip_unjudged"] == [] and decision["skip_vetoed"] == []

    decision = ai_job.decide_skips({104}, {82, 100}, {82, 100, 103}, {82: 0.01, 100: 0.01, 103: 0.01}, 105)
    assert decision["judge_available"] is True and decision["single_judge_skips"] == []


def test_scan_stage_reports_second_judge_on_deepseek(monkeypatch):
    runner, skipped, _ = _scan_stage(monkeypatch, [
        SliceScan(2, False, 0.0, (), no_text=True), SliceScan(5, False, 0.0, (), no_text=True),
    ])
    assert skipped == [2, 5]
    assert runner.report["judge"]["available"] is True
    assert runner.report["judge"]["provider"] == "api.deepseek.com"
    assert runner.report["single_judge_skips"] == []


def test_scan_parse_requires_a_confident_textless_answer():
    sizes = {0: (800, 1000), 1: (800, 1000), 2: (800, 1000)}
    scans = parse_scan({"slices": [
        {"slice": 0, "is_credit": False, "credit_confidence": 0, "no_text": True, "no_text_confidence": 0.9, "logos": []},
        {"slice": 1, "is_credit": False, "credit_confidence": 0, "no_text": True, "no_text_confidence": 0.7, "logos": []},
        {"slice": 2, "is_credit": False, "credit_confidence": 0, "no_text": True, "no_text_confidence": 0.95,
         "logos": [{"x1": 100, "y1": 100, "x2": 500, "y2": 300, "confidence": 0.9}]},
    ]}, sizes)
    assert [scan.no_text for scan in scans] == [True, False, False], "a slice with a logo has lettering"


def _runner(monkeypatch, stage, manifest):
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage=stage, cost_usd=None,
                           stages={stage: {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)

    async def no_seams():
        return []

    monkeypatch.setattr(runner, "_sync_seams", no_seams)
    monkeypatch.setattr(runner, "_join_stacked_lines", lambda indices: None)
    monkeypatch.setattr(runner, "_still_reading", lambda page_index, rects: [])
    return runner


def test_glossary_reads_the_scan_transcripts_and_only_unread_slices_as_images(monkeypatch):
    from app.ai_mode import glossary

    runner = _runner(monkeypatch, "clean", {"pages": [{"original": f"/raw/{i}.png"} for i in range(4)]})
    runner._transcripts = {0: (("old man", "I am Sunny."),), 1: (), 3: (("girl", "Sunny!"),)}
    text_reads, image_reads = [], []
    monkeypatch.setattr(glossary, "read_glossary_text", lambda provider, model, key, target, lang, lines: (
        text_reads.append(dict(lines)) or {"names": [{"source": "Sunny", "target": "Sunny"}]}, 0.001))
    monkeypatch.setattr(glossary, "read_glossary", lambda provider, model, key, target, lang, images: (
        image_reads.append([index for index, _ in images]) or {}, 0.002))
    monkeypatch.setattr(ai_job, "validate_managed_path", lambda path, root: path)
    monkeypatch.setattr(ai_job, "read_image", lambda path: np.zeros((10, 10, 3), np.uint8))

    result = asyncio.run(runner._read_glossary([0, 1, 2, 3]))
    assert text_reads == [{0: (("old man", "I am Sunny."),), 1: (), 3: (("girl", "Sunny!"),)}]
    assert image_reads == [[2]], "only the slice the scan could not read is sent as an image"
    assert result["names"] == [{"source": "Sunny", "target": "Sunny"}]
    assert runner.report["glossary_text_slices"] == 3 and runner.report["glossary_image_slices"] == 1


def test_glossary_transcript_lists_who_says_what_slice_by_slice():
    from app.ai_mode.glossary import transcript

    assert transcript({4: (("narration", "Long ago"),), 2: (), 1: (("", "Hm?"), ("boy", "Run!"))}) == (
        "SLICE 2\n[unknown] Hm?\n[boy] Run!\nSLICE 5\n[narration] Long ago")


def test_review_sends_crops_on_sheets_and_erases_the_flagged_ones_again(monkeypatch):
    from app.ai_mode import clean_review

    box_a, box_b = {"x1": 100, "y1": 100, "x2": 200, "y2": 160}, {"x1": 10, "y1": 300, "x2": 90, "y2": 340}
    runner = _runner(monkeypatch, "review", {"pages": [{"boxes": [box_a, box_b]}, {"boxes": [box_a]}]})
    monkeypatch.setattr(runner, "_active_pages", lambda: [0, 1])
    monkeypatch.setattr(runner, "_images", lambda index, key, root: (np.full((600, 400, 3), 255, np.uint8),) * 2)
    sheets = []

    def review_sheet(provider, model, key, sheet, crops):
        sheets.append([crop.id for crop in crops])
        return [crop for crop in crops if crop.id in {"1.2", "2.1"}], None

    monkeypatch.setattr(clean_review, "review_sheet", review_sheet)
    fixed = []
    monkeypatch.setattr(ai_job, "pipeline_fix", lambda chapter, index, rects: fixed.append((index, rects)))
    asyncio.run(runner.review())
    assert [sorted(ids) for ids in sheets] == [["1.1", "1.2", "2.1"]], "three small crops share one sheet"
    assert fixed == [(0, [(10, 300, 90, 340)]), (1, [(100, 100, 200, 160)])]
    assert runner.report["repainted_regions"] == 2 and runner.report["review_crops"] == 3


def test_a_repaint_the_letter_model_still_reads_gets_one_more_pass_then_goes_to_the_reviewer(monkeypatch, cleaned_chapter):
    manifest = manifests.load_manifest_raw(CHAPTER)
    runner = _runner(monkeypatch, "review", manifest)
    fixes, reads = [], {}
    monkeypatch.setattr(ai_job, "pipeline_fix", lambda chapter, index, rects: fixes.append((index, list(rects))))

    def still_reading(page_index, rects):
        reads[page_index] = reads.get(page_index, 0) + 1
        stubborn = (0, 0, 50, 50)
        if reads[page_index] == 1:
            return list(rects)
        return [rect for rect in rects if rect == stubborn]

    monkeypatch.setattr(runner, "_still_reading", still_reading)
    asyncio.run(runner._verify_repaint(0, [(0, 0, 50, 50), (60, 60, 90, 90)]))
    assert fixes == [(0, [(0, 0, 50, 50), (60, 60, 90, 90)])], "the second pass erases what still reads"
    assert runner.report["repaint_retried"] == 2
    assert runner.report["residue_left"] == [{"page": 1, "rect": [0, 0, 50, 50]}]


def test_leftover_text_on_a_scan_logo_frees_it_so_the_repaint_reaches_it(monkeypatch):
    import contextlib

    from app.ai_mode import clean_review

    watermark, kept = (323, 2825, 752, 3107), {"x1": 10, "y1": 10, "x2": 200, "y2": 100}
    stored = {"pages": [{"preserve_regions": [dict(zip(("x1", "y1", "x2", "y2"), watermark)), kept],
                         "boxes": [{"x1": 330, "y1": 2830, "x2": 740, "y2": 3100}]}]}
    runner = _runner(monkeypatch, "review", stored)
    runner._scan_logos[0] = [watermark]
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_images", lambda index, key, root: (np.full((3200, 900, 3), 255, np.uint8),) * 2)
    monkeypatch.setattr(ai_job, "get_manifest_lock", lambda chapter_id: contextlib.nullcontext())
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter_id: stored)
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter_id, manifest: None)
    monkeypatch.setattr(clean_review, "review_sheet", lambda provider, model, key, sheet, crops: (crops, None))
    seen = []
    monkeypatch.setattr(ai_job, "pipeline_fix",
                        lambda chapter, index, rects: seen.append(list(stored["pages"][0]["preserve_regions"])))
    asyncio.run(runner.review())
    assert seen == [[kept]], "the watermark is no longer protected when the repaint runs; other regions stay"
    assert runner.report["logos_freed"] == 1


def test_each_slice_is_reviewed_as_soon_as_it_is_clean(monkeypatch):
    import app.routers.chapters as chapters_router
    from app.ai_mode import clean_review

    runner = _runner(monkeypatch, "clean", {"pages": [{}, {}, {}]})
    runner.job.stages["review"] = {"done": 0, "total": 0, "detail": ""}
    monkeypatch.setattr(runner, "_active_pages", lambda: [0, 1, 2])
    monkeypatch.setattr(runner, "_images", lambda index, key, root: (np.zeros((10, 10, 3)), np.zeros((10, 10, 3))))

    async def no_glossary(indices):
        return {}

    monkeypatch.setattr(runner, "_read_glossary", no_glossary)
    monkeypatch.setattr(ai_job, "POLL_SECONDS", 0)
    state = {"done": [2], "status": "running", "polls": 0}
    reviewed_while_cleaning = []

    class Jobs:
        def start(self, chapter_id, page_indices, workers, screen=None):
            assert callable(screen)
            return {"job_id": "clean"}

        def snapshot(self, job_id):
            state["polls"] += 1
            assert state["polls"] < 100_000, "slice 2 was never reviewed during the cleanup"
            if any(index == 2 for index, _ in reviewed_while_cleaning):
                state["done"], state["status"] = [2, 0, 1], "completed"
            return {"status": state["status"], "completed": len(state["done"]), "total": 3,
                    "done_indices": list(state["done"]), "errors": []}

    def crops_for(index, original, clean, boxes):
        reviewed_while_cleaning.append((index, state["status"] == "running"))
        return []

    monkeypatch.setattr(chapters_router, "chapter_processing_jobs", Jobs())
    monkeypatch.setattr(clean_review, "crops_for", crops_for)

    async def scenario():
        await runner.clean()
        runner.job.stage = "review"
        await runner.review()

    asyncio.run(scenario())
    assert sorted(index for index, _ in reviewed_while_cleaning) == [0, 1, 2], "every slice is cropped once"
    assert (2, True) in reviewed_while_cleaning, "cropping overlaps the cleanup"
    assert runner.job.stages["review"]["done"] == 3


def test_clean_failure_cancels_and_awaits_the_glossary_read(monkeypatch):
    import app.routers.chapters as chapters_router

    runner = _runner(monkeypatch, "clean", {"pages": [{}, {}]})
    monkeypatch.setattr(runner, "_active_pages", lambda: [0, 1])

    async def slow_glossary(indices):
        await asyncio.sleep(30)
        return {}

    monkeypatch.setattr(runner, "_read_glossary", slow_glossary)

    class Jobs:
        def start(self, chapter_id, page_indices, workers, **kwargs):
            raise RuntimeError("clean start failed")

    monkeypatch.setattr(chapters_router, "chapter_processing_jobs", Jobs())

    async def scenario():
        with pytest.raises(RuntimeError, match="clean start failed"):
            await runner.clean()
        return runner._glossary_task

    task = asyncio.run(scenario())
    assert task.done() and task.cancelled(), "the glossary read is stopped and awaited before clean exits"


def test_keep_art_restores_a_blank_by_choice_object_once(monkeypatch):
    from app.dependencies import pipeline

    sfx_region = {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    blank_region = {"x1": 100, "y1": 100, "x2": 150, "y2": 130}
    manifest = {"pages": [{"text_objects": [
        {"id": "sfx", "region": sfx_region},
        {"id": "murmur", "region": blank_region, "ocr_text": "쿵"},
    ]}]}
    preserved = []
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter, index, regions, **_kwargs: preserved.append((index, list(regions))), raising=False)
    runner = _runner(monkeypatch, "translate", manifest)

    async def scenario():
        await runner._keep_art(0, {"art_regions": [sfx_region], "blank_ids": ["murmur"]})
        manifest["pages"][0]["preserve_regions"] = [blank_region]
        await runner._keep_art(0, {"art_regions": [sfx_region], "blank_ids": ["murmur"]})

    asyncio.run(scenario())
    assert preserved == [
        (0, [sfx_region, blank_region]),
        (0, [sfx_region]),
    ], "a blank left on purpose is restored once, alongside the SFX art"
    assert runner.report["sfx_kept"] == 2
    assert runner.report["restored_regions"] == 1
    assert [(item["id"], item["page"]) for item in runner.report["review_list"]] == [
        ("sfx", 1), ("murmur", 1),
    ], "every restore gets one review entry, and a repeated restore adds none"


def test_keep_art_retries_an_uncorroborated_blank_instead_of_restoring_it(monkeypatch):
    from app.dependencies import pipeline

    latin_region = {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [
        {"id": "latin", "region": latin_region, "ocr_text": "BOOM"},
    ]}]}
    preserved = []
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter, index, regions, **_kwargs: preserved.append((index, list(regions))), raising=False)
    runner = _runner(monkeypatch, "translate", manifest)
    run = {"art_regions": [], "blank_ids": ["latin"]}
    asyncio.run(runner._keep_art(0, run))
    assert preserved == [], "an uncorroborated blank is not restored as art"
    assert run["story_blank_ids"] == ["latin"], "it is retried as a story blank"
    assert runner.report["review_list"] == []


def test_keep_art_retries_a_free_container_blank_without_art_evidence(monkeypatch):
    from app.dependencies import pipeline

    region = {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [
        {"id": "sfx", "region": region, "ocr_text": "BOOM", "container": "free"},
    ]}]}
    preserved = []
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter, index, regions, **_kwargs: preserved.append((index, list(regions))), raising=False)
    runner = _runner(monkeypatch, "translate", manifest)
    run = {"art_regions": [], "blank_ids": ["sfx"]}
    asyncio.run(runner._keep_art(0, run))
    assert preserved == []
    assert run["story_blank_ids"] == ["sfx"]
    assert runner.report["review_list"] == []


def test_retry_uses_small_batches_and_restores_what_never_translates(monkeypatch):
    from app.dependencies import pipeline

    def obj(obj_id, translation=""):
        return {"id": obj_id, "region": {"x1": 10, "y1": 10, "x2": 60, "y2": 40}, "translation": translation}

    manifest = {"pages": [
        {"width": 400, "height": 600, "text_objects": [obj("b1"), obj("b2"), obj("done", "Xong")]},
        {"width": 400, "height": 600, "text_objects": [obj("a"), obj("other")]},
    ]}
    preserved, retries = [], []
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)
    runner = _runner(monkeypatch, "translate", manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)

    async def retry(page_index, source_lang, object_ids, force=False):
        retries.append((page_index, object_ids))
        if page_index == 0:
            manifest["pages"][0]["text_objects"][0]["translation"] = "Chào"
            return {"blank_ids": ["b2"]}
        return {"blank_ids": []}

    monkeypatch.setattr(runner, "_translate_retry", retry)
    asyncio.run(runner._retry_untranslated(0, "en", None))
    asyncio.run(runner._retry_untranslated(1, "en", {"a"}))
    assert retries == [(0, ["b1", "b2"]), (1, ["a"]), (1, ["a"]), (1, ["a"])], (
        "a failed slice retries every untranslated object, otherwise only the unanswered ids, "
        "until three batches make no progress"
    )
    assert preserved == [(1, [{"x1": 10, "y1": 10, "x2": 60, "y2": 40}])], "a deliberate blank is not restored"
    assert [item["id"] for item in runner.report["review_list"]] == ["a"]


def test_a_story_blank_that_never_translates_is_restored_with_a_review_entry(monkeypatch):
    from app.dependencies import pipeline

    def obj(obj_id, translation=""):
        return {"id": obj_id, "region": {"x1": 10, "y1": 10, "x2": 60, "y2": 40}, "translation": translation}

    manifest = {"pages": [
        {"width": 400, "height": 600, "text_objects": [obj("story"), obj("sfx")]},
    ]}
    preserved, retries = [], []
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)
    runner = _runner(monkeypatch, "translate", manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)

    async def retry(page_index, source_lang, object_ids, force=False):
        retries.append((page_index, object_ids))
        return {"blank_ids": ["story", "sfx"], "story_blank_ids": ["story"]}

    monkeypatch.setattr(runner, "_translate_retry", retry)
    asyncio.run(runner._retry_untranslated(0, "en", {"story", "sfx"}))
    assert retries == [(0, ["story", "sfx"]), (0, ["story"]), (0, ["story"]), (0, ["story"])], (
        "a story blank is retried until the rounds run out, not abandoned after the first blank; "
        "the first round settles the SFX, so it does not count as fruitless"
    )
    assert preserved == [(0, [{"x1": 10, "y1": 10, "x2": 60, "y2": 40}])], (
        "only the story box is restored; the SFX blank stays settled by the blank"
    )
    assert [item["id"] for item in runner.report["review_list"]] == ["story"]


def test_render_stage_gives_an_unletterable_object_its_original_pixels(monkeypatch):
    from app.dependencies import pipeline
    import app.routers.export as export_router
    import app.routers.image as image_router
    import app.routers.render_commit as render_commit

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) == 1:
            raise export_router.HTTPException(500, "Chèn chữ thất bại (vùng text_long)")

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_invalidate_renders", lambda indices: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    asyncio.run(runner.render())

    assert len(calls) == 2, "the slice is rendered again once the object is restored"
    assert preserved == [(0, [region])]
    assert runner.report["restored_regions"] == 1
    assert runner.report["review_list"][0]["id"] == "text_long"


def test_render_stage_restores_a_floor_skipped_object_without_raising(monkeypatch):
    from app.dependencies import pipeline
    import app.routers.export as export_router
    import app.routers.image as image_router
    import app.routers.render_commit as render_commit

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) == 1:
            return {"skipped_objects": ["text_long"]}
        return {}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_invalidate_renders", lambda indices: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    asyncio.run(runner.render())

    assert len(calls) == 2, "the slice is rendered again once the object is restored"
    assert preserved == [(0, [region])]
    assert runner.report["restored_regions"] == 1
    assert runner.report["review_list"][0]["id"] == "text_long"


def test_render_stage_restores_again_when_the_rerender_skips_too(monkeypatch):
    from app.dependencies import pipeline
    import app.routers.export as export_router
    import app.routers.image as image_router
    import app.routers.render_commit as render_commit

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) < 3:
            return {"skipped_objects": ["text_long"]}
        return {}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_invalidate_renders", lambda indices: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    asyncio.run(runner.render())

    assert len(calls) == 3, "render, restore, re-render, restore, re-render"
    assert preserved == [(0, [region]), (0, [region])]
    assert runner.report["restored_regions"] == 2
    assert [item["id"] for item in runner.report["review_list"]] == ["text_long", "text_long"]


def test_translate_stage_keeps_a_few_slices_in_flight_and_reports_failures(monkeypatch):
    import app.routers.ocr as ocr_router

    active = {"now": 0, "peak": 0}

    async def detected(chapter_id, req=None):
        return {"source_lang": None}

    started, memories = [], set()

    async def fake_translate(req, memory=None, slice_total=None, skip_seam_mirrors=False):
        assert skip_seam_mirrors, "A.I mode leaves seam copies to their owning slice"
        started.append(req.page_index)
        memories.add(id(memory))
        assert slice_total == 10
        active["now"] += 1
        active["peak"] = max(active["peak"], active["now"])
        await asyncio.sleep(0.01)
        active["now"] -= 1
        if req.page_index == 3:
            raise translation_router.HTTPException(502, "provider down")
        assert req.source_lang == "auto"
        return {"translation_run": {"translated": 2, "unreadable": 0, "estimated_cost_usd": None}}

    monkeypatch.setattr(ocr_router, "detect_chapter_language", detected)
    monkeypatch.setattr(translation_router, "translate_page_in_context", fake_translate)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="translate", cost_usd=None,
                           stages={"translate": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_active_pages", lambda: list(range(10)))
    monkeypatch.setattr(runner, "_manifest", lambda: {"pages": [{} for _ in range(10)]})
    synced = []

    async def sync():
        synced.append(True)
        return []

    monkeypatch.setattr(runner, "_sync_seams", sync)
    monkeypatch.setattr(runner, "_join_stacked_lines", lambda indices: None)
    monkeypatch.setattr(runner, "_create_seam_mirrors", lambda: asyncio.sleep(0))
    retried = []

    async def retry(page_index, source_lang, only):
        retried.append((page_index, only))

    monkeypatch.setattr(runner, "_retry_untranslated", retry)
    asyncio.run(runner.translate())
    assert retried == [(3, None)], "a failed slice retries every object in the same stage"

    assert started == list(range(10)), "slices start in reading order so earlier memory reaches later slices"
    assert len(memories) == 1 and None not in memories, "one chapter memory shared by every slice"
    assert runner.report["characters"] == [] and runner.report["address"] == []

    assert 1 < active["peak"] <= ai_job.TRANSLATE_CONCURRENCY
    assert runner.report["translated"] == 18
    assert runner.report["translate_errors"] == ["Lát 4: provider down"]
    assert job.stages["translate"]["done"] == 10


def test_unreadable_counts_only_the_ids_the_model_omitted_not_the_blanks_it_chose(monkeypatch):
    import app.routers.ocr as ocr_router

    async def detected(chapter_id, req=None):
        return {"source_lang": None}

    async def fake_translate(req, memory=None, slice_total=None, skip_seam_mirrors=False):
        if req.page_index == 0:
            return {"translation_run": {"translated": 1, "unreadable": 3,
                                        "blank_ids": ["a", "b"], "missing_ids": ["c"],
                                        "estimated_cost_usd": None}}
        return {"translation_run": {"translated": 1, "unreadable": 0, "estimated_cost_usd": None}}

    monkeypatch.setattr(ocr_router, "detect_chapter_language", detected)
    monkeypatch.setattr(translation_router, "translate_page_in_context", fake_translate)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="translate", cost_usd=None,
                           stages={"translate": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_active_pages", lambda: [0, 1])
    monkeypatch.setattr(runner, "_manifest", lambda: {"pages": [{}, {}]})
    monkeypatch.setattr(runner, "_sync_seams", lambda: asyncio.sleep(0))
    monkeypatch.setattr(runner, "_join_stacked_lines", lambda indices: None)
    monkeypatch.setattr(runner, "_create_seam_mirrors", lambda: asyncio.sleep(0))
    monkeypatch.setattr(runner, "_keep_art", lambda page_index, run: asyncio.sleep(0))
    monkeypatch.setattr(runner, "_retry_untranslated", lambda page_index, source_lang, only: asyncio.sleep(0))
    asyncio.run(runner.translate())
    assert runner.report["unreadable"] == 1, "blank-by-choice is restored art, not unreadable"


def test_a_blank_on_a_story_box_triggers_a_retry_for_that_box_only(monkeypatch):
    import app.routers.ocr as ocr_router

    async def detected(chapter_id, req=None):
        return {"source_lang": None}

    async def fake_translate(req, memory=None, slice_total=None, skip_seam_mirrors=False):
        return {"translation_run": {"translated": 0, "unreadable": 1,
                                    "blank_ids": ["x"], "story_blank_ids": ["x"], "missing_ids": [],
                                    "estimated_cost_usd": None}}

    monkeypatch.setattr(ocr_router, "detect_chapter_language", detected)
    monkeypatch.setattr(translation_router, "translate_page_in_context", fake_translate)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="translate", cost_usd=None,
                           stages={"translate": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_manifest", lambda: {"pages": [{}]})
    monkeypatch.setattr(runner, "_sync_seams", lambda: asyncio.sleep(0))
    monkeypatch.setattr(runner, "_join_stacked_lines", lambda indices: None)
    monkeypatch.setattr(runner, "_create_seam_mirrors", lambda: asyncio.sleep(0))
    monkeypatch.setattr(runner, "_keep_art", lambda page_index, run: asyncio.sleep(0))
    retried = []
    monkeypatch.setattr(runner, "_retry_untranslated",
                        lambda page_index, source_lang, only: (retried.append((page_index, only)), asyncio.sleep(0))[1])
    asyncio.run(runner.translate())
    assert retried == [(0, {"x"})], "a story blank is retried, not silently restored"



@pytest.fixture
def cleaned_chapter(tmp_path, monkeypatch):
    raw, processed, output = tmp_path / "raw", tmp_path / "processed", tmp_path / "output"
    for root in (raw, processed, output):
        (root / CHAPTER).mkdir(parents=True)
    image = np.full((150, 220, 3), 245, dtype=np.uint8)
    pages = []
    for index in range(2):
        original, clean = raw / CHAPTER / f"p{index}.png", processed / CHAPTER / f"c{index}.png"
        cv2.putText(image, "HELLO", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        assert cv2.imwrite(str(original), image)
        assert cv2.imwrite(str(clean), np.full_like(image, 245))
        pages.append({
            "original": original.as_posix(), "clean": clean.as_posix(), "boxes": [],
            "text_objects": [{
                "id": f"obj_{index}", "shape": "rectangle", "region": {"x1": 20, "y1": 23, "x2": 180, "y2": 100},
                "style": {"font": "default"}, "ocr_text": "Hello", "translation": "",
                "semantic_type": "speech_bubble",
            }] if index == 0 else [],
            "skipped": False, "process_required": False, "source_revision": 1, "clean_revision": 1,
            "render_revision": 0, "rendered": False,
        })
    for module, names in (
        (config, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")), (translation_router, ("RAW_DIR", "PROCESSED_DIR")),
        (image_router, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")), (ai_job, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (render_commit, ("OUTPUT_DIR",)), (export_router, ("OUTPUT_DIR",)), (manifests, ("PROCESSED_DIR", "OUTPUT_DIR")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, {"RAW_DIR": raw, "PROCESSED_DIR": processed, "OUTPUT_DIR": output}[name])
    manifests.save_manifest_raw(CHAPTER, {
        "chapter_id": CHAPTER, "pages": pages, "script_review_required": True,
        "workflow": {"stage": "review", "page_index": 0},
    })
    return output


def test_negative_ctd_cannot_clear_retained_source_ink(cleaned_chapter, monkeypatch):
    from app.detector import ctd_mask
    from app.image_io import encode_mask

    manifest = manifests.load_manifest_raw(CHAPTER)
    page = manifest["pages"][0]
    rect = {"x1": 10, "y1": 10, "x2": 90, "y2": 90}
    raw = np.full((140, 200, 3), 255, np.uint8)
    raw[20:50, 24:29] = 0
    mask = np.zeros((80, 80), np.uint8)
    mask[10:40, 14:19] = 255
    for path in (page["original"], page["clean"]):
        assert cv2.imwrite(path, raw)
    page["boxes"] = [{"id": "retained", **rect, "safe_to_inpaint": True, "letters_mask": encode_mask(mask)}]
    manifests.save_manifest_raw(CHAPTER, manifest)
    settings = replace(SETTINGS, execution_mode="chapter")
    runner = AIModeRunner(ai_job.AIModeJob("j", settings, chapter_id=CHAPTER), PROVIDERS["openai"], "key")
    monkeypatch.setattr(ctd_mask, "_prob", lambda crop, _scale: np.zeros(crop.shape[:2]))

    asyncio.run(runner._verify_repaint(0, [tuple(rect.values())]))
    current = manifests.load_manifest_raw(CHAPTER)["pages"][0]
    assert not current["cleanup_verified"]
    assert current["residue_regions"][0]["reason"] == "retained_source_ink"

    assert cv2.imwrite(page["clean"], np.full_like(raw, 255))
    asyncio.run(runner._verify_repaint(0, [tuple(rect.values())]))
    current = manifests.load_manifest_raw(CHAPTER)["pages"][0]
    assert current["cleanup_verified"] and not current["residue_regions"]


def test_reprocessing_keeps_recovered_region_and_translation(cleaned_chapter, monkeypatch):
    from types import SimpleNamespace

    from app import pipeline as pipeline_module, pipeline_editing
    from app.detector import kiuyha_detector

    for module in (pipeline_module, pipeline_editing):
        monkeypatch.setattr(module, "PROCESSED_DIR", config.PROCESSED_DIR)
    monkeypatch.setattr(pipeline_module, "RAW_DIR", config.RAW_DIR)
    manifest = manifests.load_manifest_raw(CHAPTER)
    manifest["pages"][0]["text_objects"] = []
    manifests.save_manifest_raw(CHAPTER, manifest)

    pipeline = pipeline_module.ChapterPipeline()
    pipeline._detector = SimpleNamespace(detect=lambda image: [], last_metrics=dict,
                                         leftover_boxes=lambda clean, targets: [])
    masks = []

    def inpaint(raw, boxes, **kwargs):
        masks.extend(box.mask for box in boxes)
        return raw.copy()

    pipeline._inpainter = SimpleNamespace(inpaint=inpaint, last_metrics=dict)
    monkeypatch.setattr(pipeline, "_sync_output_dir", lambda *args: None)
    rect = (10, 10, 90, 90)
    seed = np.zeros((80, 80), bool)
    seed[10:15, 10:15] = True
    monkeypatch.setattr(kiuyha_detector, "letter_mask", lambda raw, rect: (rect, seed))
    recovered = pipeline.apply_review_fixes(CHAPTER, 0, boxes=[rect], ai_recovery=True)
    box, = recovered["pages"][0]["boxes"]
    obj, = recovered["pages"][0]["text_objects"]
    obj.update(ocr_text="Original line", translation="Dòng bản dịch")
    manifests.save_manifest_raw(CHAPTER, recovered)
    masks.clear()

    updated = pipeline.process_pages(CHAPTER, [0], workers=1)["pages"][0]
    new_box, = updated["boxes"]
    assert new_box["id"] == box["id"] and new_box["ai_recovered"]
    assert len(masks) == 1 and np.array_equal(masks[0] > 0, seed)
    from app.text_objects import ensure_page_text_objects
    ensure_page_text_objects(updated)
    new_obj, = updated["text_objects"]
    assert not new_obj.get("source_missing")
    assert new_obj["translation"] == "Dòng bản dịch"


def test_unchecked_chapter_cannot_be_exported_after_finish(cleaned_chapter, monkeypatch):
    from fastapi import HTTPException
    from app.schemas import RenderRequest

    manifest = manifests.load_manifest_raw(CHAPTER)
    for page in manifest["pages"]:
        page["text_objects"] = []
    manifests.save_manifest_raw(CHAPTER, manifest)
    for index in range(len(manifest["pages"])):
        render_commit.render_page(RenderRequest(chapter_id=CHAPTER, page_index=index, translations={}))

    settings = replace(SETTINGS, execution_mode="chapter", url="")
    job = ai_job.AIModeJob("j", settings, chapter_id=CHAPTER)
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_progress", lambda *args: None)
    runner.report.update(chapter_unchecked_slices=[1], chapter_unresolved_discovery={"1": [[10, 10, 90, 90]]})
    asyncio.run(runner.finish())

    assert runner.report["editorial_blockers"] == 2
    with pytest.raises(HTTPException) as blocked:
        export_router.write_chapter_archive(CHAPTER)
    assert blocked.value.status_code == 409
    assert blocked.value.detail["blocker_count"] == 2


def test_global_render_publishes_active_slice_with_a_skipped_sibling(cleaned_chapter):
    from app.schemas import RenderRequest

    manifest = manifests.load_manifest_raw(CHAPTER)
    first, second = manifest["pages"]
    for index, page in enumerate(manifest["pages"]):
        offset, start, end = (0, 0, 100) if index == 0 else (80, 100, 230)
        page.update(source_page=0, slice_index=index, skipped=bool(index),
                    stitch_core={"source_y1": offset, "source_y2": offset+150, "source_height": 230,
                                 "core_source_y1": start, "core_source_y2": end,
                                 "core_y1": start-offset, "core_y2": end-offset})
        assert cv2.imwrite(page["original"], np.full((150, 220, 3), 255 if index == 0 else 190, np.uint8))
    first["text_objects"][0].update(region={"x1": 20, "y1": 52, "x2": 180, "y2": 110}, translation="Chào.")
    second.pop("clean")
    second.pop("text_objects")
    manifests.save_manifest_raw(CHAPTER, manifest)

    render_commit.render_page(RenderRequest(chapter_id=CHAPTER, page_index=0, translations={}))
    latest = manifests.load_manifest_raw(CHAPTER)
    assert latest["pages"][0]["rendered"]
    assert not latest["pages"][1]["rendered"]
    assert not (cleaned_chapter / CHAPTER / "page_001.png").exists()
    rendered = cv2.imread(str(cleaned_chapter / CHAPTER / "page_000.png"))
    assert np.all(rendered[100:] == 190)


def test_translate_render_and_leave_the_chapter_open_in_the_editor(cleaned_chapter, monkeypatch):
    import app.routers.ocr as ocr_router

    async def detected(chapter_id, req=None):
        raise AssertionError("A.I mode must not run the OCR language probe")

    monkeypatch.setattr(ocr_router, "detect_chapter_language", detected)
    monkeypatch.setattr(translation_router, "get_provider_api_key", lambda *a, **kw: "test-key")
    monkeypatch.setattr(
        "app.translation.vision.VisionPageTranslator.translate_page",
        lambda self, original_path, cleaned_path, items, **kwargs: VisionTranslationResult(
            {item["id"]: "Xin chào" for item in items}, self.model, {}, None,
        ),
    )
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, cost_usd=None,
                           stages={key: {"done": 0, "total": 0, "detail": ""} for key, _ in ai_job.STAGES})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")

    async def run():
        for stage in ("translate", "render", "finish"):
            job.stage = stage
            await getattr(runner, stage)()

    asyncio.run(run())

    assert runner.report["translated"] == 1 and runner.report["source_lang"] == "auto"
    assert runner.report["editorial_blockers"] >= 1, "unreviewed script is reported, not hidden"
    assert (cleaned_chapter / CHAPTER / "ai_mode_report.json").is_file()
    assert not list(cleaned_chapter.glob("**/*.zip")), "A.I mode leaves exporting to the editor"
    manifest = manifests.load_manifest_raw(CHAPTER)
    assert manifest["workflow"] == {"stage": "review", "page_index": 0}
    with pytest.raises(export_router.HTTPException):
        export_router.export_chapter(CHAPTER)
    manifests.save_manifest_raw(CHAPTER, {**manifest, "script_review_required": False})
    with zipfile.ZipFile(export_router.write_chapter_archive(CHAPTER)) as archive:
        assert archive.namelist() == ["page_001.png", "page_002.png"]
    from app.export_pages import ExportOptions

    jpg = export_router.write_chapter_archive(CHAPTER, options=ExportOptions.parse("jpg", 90, 0, 0, "ch01_", "cbz"))
    assert jpg.suffix == ".cbz"
    with zipfile.ZipFile(jpg) as archive:
        assert archive.namelist() == ["ch01_001.jpg", "ch01_002.jpg"]
        assert archive.read("ch01_001.jpg")[:3] == b"\xff\xd8\xff"


def test_retry_keeps_going_on_a_long_slice_while_batches_make_progress(monkeypatch):
    manifest = {"pages": [{"width": 400, "height": 600, "text_objects": [
        {"id": f"o{i}", "region": {"x1": 10, "y1": 10 + i, "x2": 60, "y2": 40 + i}, "translation": ""} for i in range(10)
    ]}]}
    runner = _runner(monkeypatch, "translate", manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    batches = []

    async def retry(page_index, source_lang, object_ids, force=False):
        batches.append(object_ids)
        for obj in manifest["pages"][0]["text_objects"]:
            if obj["id"] in object_ids:
                obj["translation"] = "ok"
        return {"blank_ids": []}

    monkeypatch.setattr(runner, "_translate_retry", retry)
    asyncio.run(runner._retry_untranslated(0, "en", None))
    assert [len(batch) for batch in batches] == [4, 4, 2], "ten objects in batches of four, none given up"
    assert runner.report["review_list"] == [] and runner.report["restored_regions"] == 0


def test_a_line_the_translator_sees_outside_every_box_is_boxed_erased_and_translated(monkeypatch):
    from app.dependencies import pipeline

    existing = {"x1": 100, "y1": 100, "x2": 200, "y2": 160}
    manifest = {"pages": [{"width": 400, "height": 600, "boxes": [existing], "text_objects": [{"id": "old"}]}]}
    added, retried = [], []

    def fixes(chapter, index, boxes=(), skip_covered=False):
        assert skip_covered, "a box that grows over existing letters is not added"
        added.append(list(boxes))
        manifest["pages"][0]["text_objects"].append({"id": "new"})

    monkeypatch.setattr(pipeline, "apply_review_fixes", fixes, raising=False)
    runner = _runner(monkeypatch, "translate", manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)

    async def retry(page_index, source_lang, only):
        retried.append((page_index, only))

    monkeypatch.setattr(runner, "_retry_untranslated", retry)
    asyncio.run(runner._add_unboxed(0, [[105, 105, 195, 155], [20, 300, 180, 360], [0, 0, 3, 3]], "en"))
    assert added == [[(14, 294, 186, 366)]], "a box over existing text and a speck are dropped; the line gets a margin"
    assert retried == [(0, {"new"})] and runner.report["missed_added"] == 1


def test_objects_left_blank_on_purpose_do_not_block_export(monkeypatch):
    region = { "x1": 0, "y1": 0, "x2": 50, "y2": 20}
    manifest = {"pages": [
        {"text_objects": [{"id": "said", "translation": "Chào", "region": region},
                          {"id": "credit", "translation": "", "translation_attempted": True, "region": region},
                          {"id": "gone", "translation": "", "source_missing": True, "region": region},
                          {"id": "unread", "translation": "", "ocr_text": "hello world", "region": region},
                          {"id": "phantom", "translation": "", "region": region},
                          {"id": "mirror", "translation": "", "seam_owner": {"page": 1, "id": "owner"},
                           "region": region}]},
        {"skipped": True, "text_objects": [{"id": "skip", "translation": "", "region": region}]},
    ]}
    saved = []
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter: manifest)
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter, data: saved.append(chapter))
    runner = _runner(monkeypatch, "render", manifest)
    assert runner._settle_blanks() == 3 and saved == [CHAPTER]
    objects = manifest["pages"][0]["text_objects"]
    assert objects[1]["editorial_disposition"] == "untranslated" and objects[1]["needs_review"] is True
    assert objects[3]["editorial_disposition"] == "untranslated" and not objects[3].get("editorial_reviewed")
    assert objects[4]["editorial_disposition"] == "untranslated" and objects[4]["needs_review"] is True
    assert "editorial_disposition" not in objects[5]
    assert "editorial_disposition" not in objects[0] and "editorial_disposition" not in objects[2]

def test_a_no_evidence_blank_settles_even_when_the_run_ran_out_of_budget(monkeypatch):
    region = {"x1": 0, "y1": 0, "x2": 50, "y2": 20}
    manifest = {"pages": [{"text_objects": [{"id": "phantom", "translation": "", "region": region}]}]}
    saved = []
    monkeypatch.setattr(ai_job, "load_manifest_raw", lambda chapter: manifest)
    monkeypatch.setattr(ai_job, "save_manifest_raw", lambda chapter, data: saved.append(chapter))
    runner = _runner(monkeypatch, "render", manifest)
    runner.report["translate_out_of_budget"] = True
    assert runner._settle_blanks() == 1 and saved == [CHAPTER]
    assert manifest["pages"][0]["text_objects"][0]["editorial_disposition"] == "untranslated"


def test_a_stale_answer_still_counts_as_untranslated_and_retries(monkeypatch):
    import app.routers.ocr as ocr_router

    async def detected(chapter_id, req=None):
        return {"source_lang": None}

    async def fake_translate(req, memory=None, slice_total=None, skip_seam_mirrors=False):
        run = {"translated": 1, "unreadable": 0, "estimated_cost_usd": None}
        if req.page_index == 1:
            run["stale"] = 1
        return {"translation_run": run}

    monkeypatch.setattr(ocr_router, "detect_chapter_language", detected)
    monkeypatch.setattr(translation_router, "translate_page_in_context", fake_translate)
    runner = _runner(monkeypatch, "translate", {"pages": [{}, {}]})
    monkeypatch.setattr(runner, "_active_pages", lambda: [0, 1])
    monkeypatch.setattr(runner, "_create_seam_mirrors", lambda: asyncio.sleep(0))
    retried = []

    async def retry(page_index, source_lang, only):
        retried.append((page_index, only))

    monkeypatch.setattr(runner, "_retry_untranslated", retry)
    asyncio.run(runner.translate())
    assert retried == [(1, None)], "a stale slice retries every object, like a failed one"


def test_unconfirmed_box_stays_covered_but_out_of_repaint(monkeypatch):
    box = {"x1": 0, "y1": 0, "x2": 5, "y2": 5, "deferred_reason": "lettering_unconfirmed"}
    runner = _runner(monkeypatch, "review", {"pages": [{"boxes": [box]}]})
    assert runner._page_boxes(0) == [(0, 0, 5, 5)]
    assert runner._page_boxes(0, for_repaint=True) == []


def test_scan_stops_after_unknown_cost_and_preserves_unjudged_pages(monkeypatch):
    runner, _, _ = _scan_stage(monkeypatch, [])
    runner.job.cost_usd = 0.0
    calls = []
    monkeypatch.setattr(ai_job, 'scan_slices', lambda provider, model, key, images: (
        calls.append([index for index, _ in images]) or [], None, []))
    asyncio.run(runner.scan())
    assert len(calls) == 1
    assert runner._remaining_budget() == 0
    assert any(item['error'] == 'Scan budget exhausted' for item in runner.report['scan_errors'])


def test_batch_runner_recovers_unboxed_on_the_correct_page(monkeypatch):
    manifest = {"setting": "modern", "source_lang": "en", "pages": [
        {"text_objects": [{"id": "a"}]}, {"text_objects": [{"id": "b"}]},
    ]}
    runner = _runner(monkeypatch, "translate", manifest)
    monkeypatch.setattr(runner, "_create_seam_mirrors", lambda: asyncio.sleep(0))
    monkeypatch.setattr(ai_job.series_memory, "load", lambda key: ai_job.series_memory.empty())
    async def single(*args, **kwargs):
        raise AssertionError("expected one batched translation")
    single.__module__ = "app.routers.translation"
    monkeypatch.setattr(translation_router, "translate_page_in_context", single)
    calls, unboxed = [], []
    async def batch(reqs, **kwargs):
        calls.append([req.page_index for req in reqs])
        return {req.page_index: {"translation_run": {
            "translated": 1, "estimated_cost_usd": None,
            "unboxed": [[10, 20, 50, 60]] if req.page_index == 1 else [],
        }} for req in reqs}
    async def recover(page, boxes, lang):
        unboxed.append((page, boxes, lang))
    async def keep_art(*args):
        pass
    monkeypatch.setattr(translation_router, "translate_pages_batch_in_context", batch)
    monkeypatch.setattr(runner, "_add_unboxed", recover)
    monkeypatch.setattr(runner, "_keep_art", keep_art)
    asyncio.run(runner.translate())
    assert calls == [[0, 1]]
    assert unboxed == [(1, [[10, 20, 50, 60]], "en")]
