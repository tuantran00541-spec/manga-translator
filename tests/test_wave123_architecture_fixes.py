"""Regression tests for Wave 1 (Prompt & Memory), Wave 2 (3-Model Contracts),
and Wave 3 (Placement & Render Determinism)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from app import series_memory
from app.ai_providers import resolve_provider
from app.detector.boxes import BubbleBox
from app.inpaint.cleanup_verification import retained_source_ink_stats
from app.pipeline import ChapterPipeline
from app.pipelines.manga import MangaTextDetector
from app.pipelines.manhwa import map_seam_detection_to_page
from app.image_io import encode_mask as encode_ink_mask
from app.project_mode import memory_chapter as mc
from app.render.global_seam import _shift_record
from app.translation import pass15_save, reader_first as rf
from app.translation.genre_menus import genre_menu_lines
from app.translation.waterfall_session import WaterfallItem


def test_genre_menu_tick_false_strips_checkboxes_and_murim_schema_is_consistent() -> None:
    lines = "\n".join(genre_menu_lines("murim", "murim", "manhwa", tick=False))
    assert "(tick each)" not in lines
    assert "☐" not in lines
    assert "MENU — MURIM" in lines

    murim_schema = rf.ReaderFirstClient._pass2_output_schema("murim")
    assert "tôi/cậu" not in murim_schema
    assert "Saitama" not in murim_schema
    assert "ta/ngươi" in murim_schema
    assert "never nested inside menu" not in murim_schema

    # Pass 1.5 must align with Pass 1/2: SFX is saved for cleaning/translation.
    assert "Do NOT save:\n- SFX" not in pass15_save.PROMPT
    assert "drawn sound-effect lettering (SFX)" in pass15_save.PROMPT


def test_series_memory_filters_generic_labels_locks_genre_and_blocks_notes_loop(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(series_memory, "SERIES_DIR", tmp_path)
    assert series_memory.is_generic_cast_label("Disciple") is True
    assert series_memory.is_generic_cast_label("Long-haired man") is True
    assert series_memory.is_generic_cast_label("Voice outside") is True
    assert series_memory.is_generic_cast_label("Chun Hajin") is False

    base = series_memory.empty()
    learned = series_memory.learn(
        base,
        {"names": [
            {"source": "Disciple", "target": "Disciple"},
            {"source": "Chun Hajin", "target": "Xuân Hạ Tín"},
        ]},
        [
            {"name": "Guard", "note": "gate guard"},
            {"name": "Chun Hajin", "note": "protagonist"},
        ],
        [
            {"from": "Disciple", "to": "Guard", "self": "ta", "other": "ngươi"},
            {"from": "Chun Hajin", "to": "Sia", "self": "ta", "other": "nàng"},
        ],
        "https://example.com/ch1",
        notes="Nguyên tắc từ bộ nhớ chương: Xưng hô: A -> B\nDiễn biến Chapter 1: mở đầu",
        genre="murim",
        setting="murim",
    )
    assert [n["source"] for n in learned["names"]] == ["Chun Hajin"]
    assert [c["name"] for c in learned["characters"]] == ["Chun Hajin"]
    assert len(learned["address"]) == 1 and learned["address"][0]["from"] == "Chun Hajin"
    assert learned["genre"] == "murim"
    assert learned["setting"] == "murim"
    assert learned["notes"] == ""  # generated memory recap never freezes into series.notes

    # A later generic-webtoon fallback must never overwrite locked murim genre.
    ch2 = series_memory.learn(learned, {}, [], [], "https://example.com/ch2", genre="generic-webtoon")
    assert ch2["genre"] == "murim"

    # replace_manual_text allows deleting a poisoned entry (unlike additive seed).
    series_memory.save("project-p1", ch2)
    replaced = series_memory.replace_manual_text("project-p1", "Sia = Sia", "User note")
    assert [n["source"] for n in replaced["names"]] == ["Sia"]
    assert replaced["notes"] == "User note"


def test_memory_chapter_supersedes_conflicting_rules_and_never_starves_rules(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path))
    mc.update_after_chapter(
        "p_sup", "Murim", "Chapter 1", {"A": 2},
        ["Xưng hô: A -> B: tôi / cậu", "Thuật ngữ: Qi = Khí"],
        "Tóm tắt chương 1.",
    )
    text = mc.update_after_chapter(
        "p_sup", "Murim", "Chapter 2", {"A": 3},
        ["Xưng hô: a -> b: ta / ngươi", "Thuật ngữ: qi = Chân khí"],
        "Câu chuyện rất dài. " * 60,  # ~1200 chars summary
    )
    state = mc.parse(text)
    addr_rules = [r for r in state["rules"] if r.startswith("Xưng hô:")]
    term_rules = [r for r in state["rules"] if r.startswith("Thuật ngữ:")]
    assert len(addr_rules) == 1 and "ta / ngươi" in addr_rules[0]
    assert len(term_rules) == 1 and "Chân khí" in term_rules[0]

    # Even with a long summary + 400-char user base_notes, rules are never starved to 0.
    base_notes = "Bối cảnh người dùng nhập cố định: phái Hoa Sơn thời cổ đại. " * 5
    ctx = mc.story_notes_context("p_sup", base_notes, limit=1500)
    assert len(ctx) <= 1500
    assert base_notes.strip() in ctx
    assert "ta / ngươi" in ctx
    assert "Diễn biến Chapter 2:" in ctx


def test_reader_first_skip_sentence_handles_cjk_and_returns_genre(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = rf.ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    items = [
        WaterfallItem(
            seq=1, page_index=0, obj_id="p0_b0",
            region={"x1": 10, "y1": 10, "x2": 120, "y2": 80},
            sig="s1", char_budget=40,
        ),
    ]
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    def fake_chat(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            return (
                {"items": [{"id": 1, "src": "これは本当にすごいことだ！", "kind": "skip", "spk": "A", "to": "B"}]},
                "{}", {}, 0.0,
            )
        if tag == "scan":
            return ({"genre": "murim"}, "{}", {}, 0.0)
        return (
            {"setting": "murim", "translations": [{"id": 1, "text": "Chuyện này thật sự quá kinh ngạc!"}]},
            "{}", {}, 0.0,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_chat)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manhwa")
    assert not res.errors
    assert res.genre == "murim"
    assert items[0].vi_text == "Chuyện này thật sự quá kinh ngạc!"


def test_obb_shifted_across_pipeline_manhwa_seam_and_global_seam() -> None:
    obb = [[10, 20], [110, 25], [108, 65], [8, 60]]
    box = BubbleBox(10, 20, 110, 65, 0.9, None, core=(10, 20, 110, 65), obb=obb)

    shifted = ChapterPipeline._shift_detection_y(box, 100)
    assert shifted.obb == [[10, 120], [110, 125], [108, 165], [8, 160]]

    mapped = map_seam_detection_to_page(box, seam_source_y1=500, page_source_y1=450, page_height=300)
    assert mapped is not None
    assert mapped.obb == [[10, 70], [110, 75], [108, 115], [8, 110]]

    rec = {"region": {"x1": 10, "y1": 20, "x2": 110, "y2": 65}, "obb": obb}
    g_shifted = _shift_record(rec, 200)
    assert g_shifted["obb"] == [[10, 220], [110, 225], [108, 265], [8, 260]]


def test_cleanup_verification_respects_preserve_ink_mask_not_full_rect() -> None:
    """When preserve_regions carries ink_mask covering only the top strip,
    dialogue ink in the lower half of the same rect must still be measured."""
    raw = np.full((120, 160, 3), 245, dtype=np.uint8)
    cv2.putText(raw, "TOP", (20, 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, (15, 15, 15), 2)
    cv2.putText(raw, "BOT", (20, 95), cv2.FONT_HERSHEY_DUPLEX, 0.9, (15, 15, 15), 2)
    clean = raw.copy()  # untouched -> BOT is uncleaned retained ink

    ink_mask = np.zeros((100, 140), dtype=np.uint8)
    ink_mask[:45, :] = 255  # only TOP preserved
    preserve = [{
        "x1": 10, "y1": 10, "x2": 150, "y2": 110,
        "ink_mask": encode_ink_mask(ink_mask),
    }]

    stats = retained_source_ink_stats(raw, clean, (10, 10, 150, 110), preserve_regions=preserve)
    assert stats is not None and stats[2] > 20 and stats[3] > 20


def test_project_series_memory_put_is_not_resurrected_on_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 1 regression: deleting entries via PUT /series-memory must persist in
    projects.json and never be resurrected when _run_project_sequential starts."""
    import asyncio
    from app import series_memory
    from app.project_mode import store
    from app.routers import project_mode as pm_router

    monkeypatch.setenv("MANGA_PROJECT_MODE_STORE", str(tmp_path / "projects.json"))
    monkeypatch.setattr(series_memory, "SERIES_DIR", tmp_path / "series")

    created = asyncio.run(pm_router.create_project(pm_router.ProjectCreate(
        name="Murim Test",
        series_memory="Tên: PoisonedName = Tên Độc\nTên: KeepName = Tên Giữ",
        story_notes="Old note",
    )))
    pid = created["project"]["id"]
    key = series_memory.project_key(pid)
    assert key is not None
    assert "PoisonedName" in series_memory.to_text(series_memory.load(key))

    # User removes PoisonedName via PUT /series-memory
    asyncio.run(pm_router.put_project_series_memory(pid, pm_router.SeriesMemoryUpdate(
        text="Tên: KeepName = Tên Giữ",
        notes="Clean note",
    )))
    assert "PoisonedName" not in series_memory.to_text(series_memory.load(key))
    stored_proj = store.get_project(pid)
    assert stored_proj is not None
    assert "PoisonedName" not in (stored_proj.get("series_memory") or "")
    assert stored_proj.get("story_notes") == "Clean note"

    # Running the project must NOT resurrect PoisonedName
    asyncio.run(pm_router._run_project_sequential(pid))
    assert "PoisonedName" not in series_memory.to_text(series_memory.load(key))


def test_optimized_pipeline_manual_mask_enforces_bubble_rim_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug 3 regression: OptimizedChapterPipeline._do_reinpaint must clip manual
    masks against bubble borders (I-M1) just like ChapterPipeline."""
    from app.detector.kiuyha_detector import _attach_bubble_masks
    from app.optimized_pipeline import OptimizedChapterPipeline

    img = np.full((360, 420, 3), 240, dtype=np.uint8)
    cv2.ellipse(img, (210, 180), (130, 100), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (210, 180), (130, 100), 0, 0, 360, (15, 15, 15), 5)
    cv2.putText(img, "HI", (180, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (15, 15, 15), 3)
    rim_mask = np.zeros(img.shape[:2], dtype=bool)
    cv2.ellipse(rim_mask.view(np.uint8), (210, 180), (130, 100), 0, 0, 360, 1, 5)

    box = BubbleBox(80, 80, 340, 280, 0.95, np.full((200, 260), 255, np.uint8), safe_to_inpaint=True)
    _attach_bubble_masks(img, [box])
    assert isinstance(box.bubble_mask, dict) and box.bubble_mask.get("kind") == "bubble"

    raw_path = tmp_path / "p0.png"
    clean_path = tmp_path / "clean_p0.png"
    manual_path = tmp_path / "manual_p0.png"
    cv2.imwrite(str(raw_path), img)
    cv2.imwrite(str(clean_path), img)
    manual = np.zeros(img.shape[:2], dtype=np.uint8)
    manual[60:300, 60:360] = 255  # whole-bubble manual swipe crossing rim
    cv2.imwrite(str(manual_path), manual)

    pipe = OptimizedChapterPipeline.__new__(OptimizedChapterPipeline)
    pipe._repaint_stats_local = type("L", (), {})()
    pipe._last_repaint_detector_stats_fallback = None
    seen_masks: list[np.ndarray] = []

    def fake_super_reinpaint(*_a, **_kw):
        return clean_path.as_posix()

    def fake_exact(clean_img, mask, *, force_lama, protect_mask=None):
        seen_masks.append(mask.copy())
        return clean_img.copy()

    monkeypatch.setattr("app.pipeline.ChapterPipeline._do_reinpaint", fake_super_reinpaint)
    monkeypatch.setattr(pipe, "_exact_manual_repaint_candidate", fake_exact)
    pipe._do_reinpaint(
        tmp_path,
        raw_path,
        img,
        [{"x1": 80, "y1": 80, "x2": 340, "y2": 280, "bubble_mask": box.bubble_mask}],
        manual_mask_posix=manual_path.as_posix(),
        manual_lama_mask_posix=(tmp_path / "missing_lama.png").as_posix(),
        apply_manual_mask=True,
    )
    assert len(seen_masks) == 1
    assert int(np.count_nonzero((seen_masks[0] > 127) & rim_mask)) == 0


def test_manga_segment_boxes_uses_full_page_sibling_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    det = MangaTextDetector.__new__(MangaTextDetector)
    det.source_model = "manga"
    det._metrics = type("M", (), {"value": {}})()
    seen_siblings: list[list[tuple[int, int, int, int]]] = []

    def fake_seg(_img, core, score, sibling_cores, apply_anti_junk=False):
        seen_siblings.append(list(sibling_cores))
        return None

    monkeypatch.setattr(det, "_segment_single_core", fake_seg)
    img = np.full((200, 200, 3), 240, dtype=np.uint8)
    b1 = BubbleBox(10, 10, 60, 60, 0.9, None)
    all_cores = [(10, 10, 60, 60), (70, 10, 130, 60)]  # second box was skipped/preserved
    det.segment_boxes(img, [b1], all_page_cores=all_cores)
    assert seen_siblings == [[(70, 10, 130, 60)]]
