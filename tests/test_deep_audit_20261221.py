"""Regression tests for the 2026-12-21 deep-audit defect/security fixes."""
import http.server
import os
import socketserver
import threading

import cv2
import numpy as np
import pytest
from PIL import Image


# --- IN-1: rotated render must forward allow_below_readable_fallback ---

def test_rotated_below_readable_fallback_renders():
    from app.render.text_renderer import render_text_in_box

    img = Image.new("RGB", (690, 1280), "white")
    out = render_text_in_box(
        img, "Bái kiến Chưởng môn!", (132, 20, 283, 110),
        angle_deg=-21.56, obb=[[154, 67], [252, 28], [259, 47], [161, 85]],
        source_cap_px=25, compose_layout=True, lock_frame=True,
        source_letter_box=(132, 20, 283, 110), anchor_center=(207.5, 65.0),
        wrap_width=151, allow_below_readable_fallback=True,
    )
    arr = np.asarray(out)
    ink = int((arr[20:110, 132:283] < 200).any(axis=2).sum())
    assert ink > 100, f"rotated fallback rendered no ink ({ink})"


# --- IN-3: punctuation dots render near source dot height ---

def test_punct_dots_match_source_height():
    from app.render.text_renderer import render_text_in_box

    img = Image.new("RGB", (200, 120), "white")
    out = render_text_in_box(
        img, "...", (20, 40, 120, 80), source_cap_px=7,
        allow_below_readable_fallback=True,
    )
    arr = np.asarray(out)
    ink = (arr < 200).any(axis=2)
    ys = np.where(ink.any(axis=1))[0]
    assert len(ys), "no dots rendered"
    height = int(ys.max() - ys.min() + 1)
    assert height >= 4, f"dots {height}px tall for source cap 7 (collapsed)"


# --- IN-2: rotated boxes keep full ink coverage in the destructive mask ---

def test_rotated_box_mask_covers_slanted_ink():
    from app.detector.boxes import BubbleBox
    from app.detector.mask_builder import build_mask

    # Synthetic slanted text: three dark strokes rotated -20 degrees.
    img = np.full((200, 300, 3), 255, np.uint8)
    for i in range(3):
        cv2.line(img, (60 + i * 40, 130), (110 + i * 40, 70), (0, 0, 0), 6)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = gray < 128
    # Sparse letters seed: sample every 5th ink pixel (CTD-on-slanted analog).
    letters = np.zeros_like(ink)
    ys, xs = np.where(ink)
    letters[ys[::5], xs[::5]] = True
    mask = (letters.astype(np.uint8) * 255)
    box = BubbleBox(40, 50, 240, 150, 1.0, mask[50:150, 40:240].copy(),
                    mask_source="text_segmenter", safe_to_inpaint=True,
                    letters=letters[50:150, 40:240].copy(), angle_deg=-20.0)
    full = build_mask((200, 300), [box], img, clamp_compact_bubbles=True)
    covered = int(((full > 127) & ink).sum())
    total = int(ink.sum())
    assert covered / total >= 0.9, f"rotated ink coverage {covered}/{total}"


# --- IN-2 gate: verifier flags repainted-but-retained ink ---

def test_verify_cleanup_flags_retained_ink():
    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((100, 200, 3), 255, np.uint8)
    cv2.putText(raw, "HELLO", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    # "Clean" that repainted the strokes slightly differently (delta > 8
    # at edges) but left the glyphs readable.
    clean = cv2.GaussianBlur(raw.copy(), (3, 3), 0)
    letters = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8) * 255
    page = {"boxes": [{
        "id": "b1", "x1": 0, "y1": 0, "x2": 200, "y2": 100,
        "safe_to_inpaint": True, "_letters_array": letters,
    }]}
    verify_cleanup(page, raw, clean, ())
    assert page["residue_regions"], "retained ink not flagged"
    assert page["cleanup_verified"] is False


def test_verify_cleanup_passes_erased_ink():
    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((100, 200, 3), 255, np.uint8)
    cv2.putText(raw, "HELLO", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    clean = np.full((100, 200, 3), 255, np.uint8)
    letters = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) < 128).astype(np.uint8) * 255
    page = {"boxes": [{
        "id": "b1", "x1": 0, "y1": 0, "x2": 200, "y2": 100,
        "safe_to_inpaint": True, "_letters_array": letters,
    }]}
    verify_cleanup(page, raw, clean, ())
    assert page["residue_regions"] == []
    assert page["cleanup_verified"] is True


# --- FR-2: punctuation reads are never skip/SFX; skipped ink blocks finish ---

def test_sanitize_l1_punctuation_is_speech():
    from app.translation.waterfall_session import sanitize_l1_item

    assert sanitize_l1_item("...", "sfx", False) == ("...", "speech")
    assert sanitize_l1_item("?!", "speech", False) == ("?!", "speech")


def test_i_t3_blocks_skipped_ink_object():
    from app.manifest_utils import page_finish_blockers

    page = {
        "rendered": True, "clean_revision": 1, "render_revision": 1,
        "rendered_clean_revision": 1,
        "text_objects": [{
            "id": "t1", "vision_kind": "fragment", "typography_role": "dialogue",
            "i_t3_skipped_ink": True, "source_stroke_cov": 0.05,
            "translation": "",
        }],
    }
    blockers = page_finish_blockers(page, 0)
    assert any(b["kind"] == "dialogue_missing_translation" for b in blockers)


# --- FR-3: harvest punctuation predicate covers symbol glyphs ---

def test_harvest_punct_only_covers_box_glyph():
    from app.render.harvest_font import is_punct_only

    assert is_punct_only("□ □ □") is True
    assert is_punct_only("...") is True
    assert is_punct_only("abc") is False


# --- SEC: gateway chunked case, fallbacks SSRF, MCP downgrade, env allowlist ---

def test_gateway_chunked_mixed_case_rejected():
    import asyncio

    from gateway.app import create_app
    from gateway.mailer import Mailer
    from gateway.store import Store
    from gateway.app import Upstream

    import tempfile
    from pathlib import Path

    store = Store(Path(tempfile.mkdtemp()) / "gw.sqlite")
    app = create_app(store, Upstream("http://127.0.0.1:9", "", "m", 0, 0), "admin",
                     mailer=Mailer(api_key="", sender="", dev_mode=True))
    from fastapi.testclient import TestClient

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/v1/auth/start", content=b"{}",
                       headers={"Transfer-Encoding": "Chunked", "Content-Type": "application/json"})
    assert resp.status_code == 413


def test_fallbacks_curl_blocks_loopback():
    from app.agent import fallbacks

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"INTERNAL"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code = fallbacks.cmd_curl(["-s", f"http://127.0.0.1:{port}/secret"])
        assert code != 0
    finally:
        srv.shutdown()


def test_mcp_env_allowlist_strips_secrets():
    from app.agent.mcp import clean_config

    out = clean_config({"command": "npx", "env_allowlist": ["GEMINI_API_KEY", "HOME", "MY_TOKEN"]})
    assert out.get("env_allowlist") == ["HOME"]


def test_secret_store_source_reported():
    from app.secret_store import store_source

    assert store_source() in ("os_secure_storage", "local_file")


# --- Archaeology P1: skipped-bubble OCR fallback must be reachable ---

def test_chapter_flow_fallback_references_exist():
    import pathlib

    src = pathlib.Path("app/ai_mode/chapter_flow.py").read_text()
    assert "self.pipeline" not in src
    assert "self.settings.source_lang" not in src
    # The fallback must log, not swallow.
    assert "skipped-bubble OCR fallback failed" in src


def test_ocr_service_constructs_with_dependencies_pipeline():
    from app.dependencies import ocr as ocr_engine
    from app.dependencies import pipeline
    from app.ocr.service import OCRService

    svc = OCRService(ocr_engine, pipeline)
    assert svc is not None


# --- 03-hardcode: config-driven gateway trust + single price source ---

def test_trusted_gateway_follows_configured_api_base():
    from app.translation.provider_faults import trusted_gateway

    assert trusted_gateway("anything", "https://api.minirouter.sh/v1/chat/completions", "https://api.minirouter.sh/v1")
    assert not trusted_gateway("minirouter", "https://evil.example/v1", "https://api.minirouter.sh/v1")
    assert not trusted_gateway("minirouter", "http://api.minirouter.sh/v1", "https://api.minirouter.sh/v1")
    assert not trusted_gateway("deepseek", "https://api.deepseek.com/chat/completions", "https://api.deepseek.com")


def test_pricing_table_is_model_keyed():
    from app.translation.cost import usage_cost_usd

    usage = {"prompt_tokens": 1_000_000, "prompt_cache_hit_tokens": 900_000, "completion_tokens": 100_000}
    direct = usage_cost_usd(usage, "deepseek", "deepseek-v4-flash")
    ds1017 = usage_cost_usd(usage, "minirouter", "deepseek/deepseek-v4.1-flash-1017")
    ds1214 = usage_cost_usd(usage, "minirouter", "deepseek/deepseek-v4.1-flash-1214")
    assert direct == pytest.approx(0.04452)
    assert ds1017 == pytest.approx(0.0407925)
    assert ds1214 == pytest.approx(0.05439)
    assert usage_cost_usd(usage, "openai", "gpt-5-mini") is None


# --- 05-correctness regressions ---

def test_resume_request_constructs_for_url_started_job():
    from app.routers.ai_mode import AIModeStartRequest

    # Resume passes chapter_id as the one source; the saved URL rides
    # separately into settings (resume_source_url).
    req = AIModeStartRequest(url=None, chapter_id="ch1", provider="gemini", model="m")
    assert req.chapter_id == "ch1" and req.url is None


def test_lane_swap_mirror_invalidates_text_sticky_generation():
    from types import SimpleNamespace

    from app.translation.lane_routing import TEXT, VISION, LaneRoute, LaneRouter

    def route(pid, model):
        return LaneRoute(provider=SimpleNamespace(id=pid, api_base=f"https://{pid}.example"), model=model, api_key="k")

    router = LaneRouter(route("p1", "m1"))
    gen_before = router.generation(TEXT)
    router.set_route(VISION, route("p2", "m2"))
    assert router.generation(TEXT) == gen_before + 1
    assert router.route_for(TEXT).provider_id == "p2"


def test_gateway_add_cost_never_drives_balance_negative(tmp_path):
    from gateway.store import Store

    store = Store(str(tmp_path / "gw.db"), fee_rate=0.05)
    account_id, _ = store.create_account("a@b.co")
    store.adjust(account_id, 2.0, "seed")
    job_id, _, cap = store.reserve_job(account_id, 0.315)
    store.begin_request(job_id, 0.001)
    store.add_cost(job_id, 5.0, prompt_tokens=1_000_000, completion_tokens=1_000_000, released_usd=0.001)
    import sqlite3

    conn = sqlite3.connect(str(tmp_path / "gw.db"))
    balance, held = conn.execute("SELECT balance_micros, held_micros FROM accounts").fetchone()
    charged, cost_usd, cap_usd = conn.execute("SELECT charged_micros, cost_usd, cost_cap_usd FROM jobs").fetchone()
    assert balance >= 0 and held >= 0
    assert charged <= 2_000_000
    assert cost_usd == 5.0  # true upstream cost still recorded


def test_reader_first_cache_key_depends_on_genre_and_format():
    from app.translation.reader_first import ReaderFirstClient

    client = object.__new__(ReaderFirstClient)
    client.target_lang = "vi"
    line = {"src": "Hello", "kind": "speech", "spk": "A", "to": "B", "max_chars": 20}
    base = client._pass2_line_key(line, "ctx", "model-x")
    murim = client._pass2_line_key(line, "ctx", "model-x", "murim", "manhwa")
    manga = client._pass2_line_key(line, "ctx", "model-x", None, "manga")
    assert base != murim
    assert base != manga
    assert murim != manga


def test_processing_busy_when_page_set_not_covered():
    import asyncio

    from app.page_processing_jobs import ChapterProcessingBusy, ChapterProcessingJobManager

    async def scenario():
        manager = ChapterProcessingJobManager(lambda *a, **k: None)
        first = manager.start("ch1", page_indices=[0, 1], workers=1)
        # Covered subset reuses.
        reused = manager.start("ch1", page_indices=[1], workers=1)
        assert reused["job_id"] == first["job_id"]
        # Uncovered page set is busy, not silently reused.
        with pytest.raises(ChapterProcessingBusy):
            manager.start("ch1", page_indices=[2], workers=1)

    asyncio.run(scenario())


# --- 12-stability regressions ---

def test_check_models_reports_manga_detector_for_manga_format(tmp_path, monkeypatch):
    import app.config as config

    monkeypatch.setattr(config, "MANGA_TEXT_MODEL", tmp_path / "kiuyha-manga-yolo26s.onnx")
    assert "kiuyha-manga-yolo26s.onnx" in config.check_models("manga")
    assert "kiuyha-manga-yolo26s.onnx" not in config.check_models("manhwa")


def test_persistent_cache_entry_cap_and_orphan_sweep(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "cache", max_bytes=10**9, ttl_s=0, max_entries=5)
    for i in range(12):
        assert store.put(f"{i:064x}", b"x" * 10)
    files = list((tmp_path / "cache").rglob("*"))
    entries = [f for f in files if f.is_file()]
    assert len(entries) <= 10  # 5 entries x 2 files
    # Orphan payload (crash between payload and meta write) is swept
    # when a fresh store loads its index.
    orphan_dir = tmp_path / "cache" / "ab"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    orphan = orphan_dir / ("ab" + "0" * 62 + ".bin")
    orphan.write_bytes(b"orphan")
    fresh = ContentAddressedStore(tmp_path / "cache", max_bytes=10**9, ttl_s=0, max_entries=5)
    fresh.put("f" * 64, b"y")
    assert not orphan.exists()


def test_repair_selection_advances_past_completed_pages(tmp_path, monkeypatch):
    import app.ai_mode.checkpoint as ckpt
    import app.config as config
    import app.manifest_utils as manifest_utils
    from app.ai_mode.postprocess_tools import run_postprocess_repair_for_pages

    cid = "a1b2c3d4"
    proc = tmp_path / "processed"
    (proc / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(manifest_utils, "PROCESSED_DIR", proc)
    pages = []
    for i in range(10):
        pages.append({
            "clean_revision": 1,
            "text_objects": [{"id": f"o{i}", "translation": f"T{i}", "vision_kind": "speech",
                              "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}],
        })
    import json as _json

    (proc / cid / "manifest.json").write_text(_json.dumps({"chapter_id": cid, "pages": pages}))

    # Pre-complete pages 0-5 with matching digests via a first run's
    # state shape: compute digests the same way the loop does.
    import hashlib

    def digest(page):
        rows = []
        for obj in page["text_objects"]:
            region = obj["region"]
            rows.append([obj["id"], obj["translation"], obj["vision_kind"],
                         [region[k] for k in ("x1", "y1", "x2", "y2")], False, ""])
        payload = _json.dumps({
            "clean_revision": 1, "objects": rows, "boxes": [],
            "residue_regions": [], "detection_issues": [],
            "render_skipped_objects": [], "auto_restore_reviews": [],
            "preserve_regions": [], "cleanup_verified": None,
            "original_rev": [], "clean_rev": [],
        }, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    completed = {str(i): {"outcome": "noop", "clean_revision": 1, "page_digest": digest(pages[i])} for i in range(6)}
    ckpt.save_repair_state(cid, {"version": 1, "model": "m", "completed_pages": completed, "active_page": None})

    flagged = [{"page_index": i} for i in range(10)]
    from types import SimpleNamespace

    provider = SimpleNamespace(id="openai", api_base="https://api.openai.com/v1")
    stats = run_postprocess_repair_for_pages(
        cid, provider, "m", "key", flagged, max_pages=6,
        cancel_check=lambda: True,
    )
    # Selection advanced past the 6 completed pages: only 4 pending
    # pages remain, so the per-run cap no longer binds.
    assert stats.get("repair_restored_pages") == 6
    assert stats.get("stop_reason") == "cancelled"


def test_preserve_region_never_swallows_active_speech():
    """Night dig 2A: preserve geometry must not suppress active speech,
    and creating a preserve region over speech is refused."""
    from app.region_policy import (
        is_active_speech_object,
        preserve_region_speech_conflicts,
        text_object_in_preserve_region,
    )

    region = {"x1": 0, "y1": 0, "x2": 100, "y2": 100}
    speech = {
        "id": "t1", "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
        "vision_kind": "speech", "translation": "Chào!",
    }
    sfx = {
        "id": "t2", "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
        "vision_kind": "sfx", "translation": "",
        "editorial_disposition": "preserve",
    }
    page = {"preserve_regions": [region], "text_objects": [speech, sfx]}
    assert is_active_speech_object(speech)
    assert not is_active_speech_object(sfx)
    # Geometry stays pure (seam/render suppression semantics); the
    # conflict surfaces as a finish blocker instead.
    assert text_object_in_preserve_region(page, speech) is True
    assert text_object_in_preserve_region(page, sfx) is True
    assert preserve_region_speech_conflicts(page, region) == ["t1"]

    from app.manifest_utils import page_finish_blockers

    page2 = {
        "text_objects": [speech],
        "preserve_regions": [region],
        "boxes": [],
    }
    kinds = [b["kind"] for b in page_finish_blockers(page2, 0)]
    assert "preserve_conflict" in kinds


def test_art_text_predicate_keeps_sfx_and_rejects_dialogue():
    from app.ai_mode.chapter_flow import _looks_like_art_text

    assert _looks_like_art_text("SHAAA", "sfx")
    assert _looks_like_art_text("HUFF HUFF", "sfx")
    assert _looks_like_art_text("BOOM BOOM BOOM", "sfx")
    # B3a (night dig 4B): readable titles are not vacuous art; only
    # glyph/logo evidence auto-preserves.
    assert not _looks_like_art_text("Chapter 12", "title")
    assert _looks_like_art_text("魔", "title")
    assert not _looks_like_art_text("ARE YOU READY?", "sfx")
    assert not _looks_like_art_text("We have to leave now", "sfx")


def test_review_checkpoint_skips_unchanged_pages_on_resume(tmp_path, monkeypatch):
    """Night dig 2B R1: chapter-local review records per-page outcomes;
    a resume re-reviews only pages whose review inputs changed."""
    import asyncio as _asyncio
    from types import SimpleNamespace

    import app.ai_mode.checkpoint as ckpt
    import app.config as config
    from app.ai_mode.chapter_flow import ChapterFlowMixin

    proc = tmp_path / "processed"
    cid = "a1b2c3d4"
    (proc / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)

    def make_page(i, clean_rev=1):
        return {
            "clean_revision": clean_rev, "source_revision": 1,
            "original": str(proc / cid / f"orig_{i}.png"),
            "clean": str(proc / cid / f"clean_{i}.png"),
            "boxes": [{"id": f"b{i}", "x1": 0, "y1": 0, "x2": 10, "y2": 10,
                       "safe_to_inpaint": True}],
            "text_objects": [],
        }

    pages = [make_page(i) for i in range(3)]
    manifest = {"chapter_id": cid, "pages": pages}
    verified: list[int] = []

    class _Crash(BaseException):
        pass

    runner = SimpleNamespace(
        job=SimpleNamespace(chapter_id=cid),
        report={"qc_errors": []},
        _active_pages=lambda: [0, 1, 2],
        _manifest=lambda: manifest,
        _check_cancel=lambda: None,
        _progress=lambda *a, **k: None,
        _in_core=lambda index, boxes: boxes,
        _page_boxes=lambda index, for_repaint=True: list(pages[index]["boxes"]),
    )

    async def verify(index, boxes):
        verified.append(index)
        if index == 2 and crash[0]:
            raise _Crash()

    crash = [True]
    runner._verify_repaint = verify
    review = ChapterFlowMixin.chapter_local_review.__get__(runner, ChapterFlowMixin)

    try:
        _asyncio.run(review())
        raise AssertionError("crash expected")
    except _Crash:
        pass
    assert verified == [0, 1, 2]
    state = ckpt.load_review_state(cid)
    assert set(state["pages"]) == {"0", "1"}

    crash[0] = False
    verified.clear()
    runner.report = {"qc_errors": []}
    _asyncio.run(review())
    assert verified == [2], verified
    assert runner.report["review_checkpoint"]["hits"] == 2

    # Changed input (box geometry) invalidates only that page.
    pages[1]["boxes"][0]["x2"] = 99
    verified.clear()
    runner.report = {"qc_errors": []}
    _asyncio.run(review())
    assert verified == [1], verified


def test_review_and_repair_state_corrupt_shape_degrades(tmp_path, monkeypatch):
    import app.ai_mode.checkpoint as ckpt
    import app.config as config

    proc = tmp_path / "processed"
    cid = "a1b2c3d4"
    (proc / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    (proc / cid / "postprocess_repair_state.json").write_text(
        '{"version":1,"model":"m","completed_pages":["bad"],"active_page":null}')
    assert ckpt.load_repair_state(cid) is None
    (proc / cid / "review_state.json").write_text('{"version":1,"pages":[1,2]}')
    assert ckpt.load_review_state(cid) is None
    # clear_job_checkpoint removes repair + review state too (R6).
    ckpt.save_repair_state(cid, {"version": 1, "model": "m", "completed_pages": {}, "active_page": None})
    ckpt.save_review_state(cid, {"version": 1, "pages": {}})
    ckpt.clear_job_checkpoint(cid)
    assert ckpt.load_repair_state(cid) is None
    assert ckpt.load_review_state(cid) is None


def test_packed_mask_store_round_trip_and_file_count(tmp_path, monkeypatch):
    """Night dig 3A: one container per page replaces ~2 sidecar files
    per box; decode is byte-identical; legacy refs migrate on save."""
    import base64 as _b64

    import cv2 as _cv2
    import numpy as _np

    import app.config as config
    import app.mask_store as mask_store

    proc = tmp_path / "processed"
    cid = "a1b2c3d4"
    (proc / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(mask_store, "PROCESSED_DIR", proc)

    def png_bytes(seed: int) -> bytes:
        arr = _np.full((12, 9), seed % 256, dtype=_np.uint8)
        arr[2:5, 3:6] = 255
        ok, buf = _cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    boxes = []
    originals = {}
    for i in range(6):
        box = {"id": f"box_{i}"}
        for key in ("mask", "letters_mask"):
            raw = png_bytes(i * 7 + (1 if key == "letters_mask" else 0))
            originals[(i, key)] = raw
            box[key] = _b64.b64encode(raw).decode()
        boxes.append(box)

    packed = mask_store.externalize_page_masks(proc / cid, 0, boxes)
    assert packed == 12
    masks_root = proc / cid / "masks"
    files = [p for p in masks_root.rglob("*") if p.is_file()]
    assert len(files) == 1 and files[0].suffix == ".masks"
    assert not (masks_root / "page_000").exists()
    for i, box in enumerate(boxes):
        for key in ("mask", "letters_mask"):
            assert box[key].startswith("@mask:") and "#" in box[key]
            decoded = mask_store.decode_mask_value(box[key])
            expected = _cv2.imdecode(
                _np.frombuffer(originals[(i, key)], dtype=_np.uint8),
                _cv2.IMREAD_GRAYSCALE)
            assert _np.array_equal(decoded, expected)

    # Idempotent: repacking unchanged content reuses the container.
    again = [dict(b) for b in boxes]
    mask_store.externalize_page_masks(proc / cid, 0, again)
    files2 = [p for p in masks_root.rglob("*") if p.is_file()]
    assert files2 == files
    assert [b["mask"] for b in again] == [b["mask"] for b in boxes]

    # Legacy sidecar refs still decode and migrate on next externalize.
    legacy_dir = masks_root / "page_001"
    legacy_dir.mkdir(parents=True)
    raw = png_bytes(99)
    (legacy_dir / "box_0.deadbeef.png").write_bytes(raw)
    legacy_box = {"id": "box_0", "mask": f"@mask:{cid}/masks/page_001/box_0.deadbeef.png"}
    assert _np.array_equal(
        mask_store.decode_mask_value(legacy_box["mask"]),
        _cv2.imdecode(_np.frombuffer(raw, dtype=_np.uint8), _cv2.IMREAD_GRAYSCALE))
    mask_store.externalize_page_masks(proc / cid, 1, [legacy_box])
    assert "#" in legacy_box["mask"]
    removed = mask_store.prune_page_masks(proc / cid, 1, [legacy_box])
    assert removed == 1
    assert not legacy_dir.exists()

    # Corrupt container degrades to None, never raises.
    container = files[0]
    container.write_bytes(b"MGMPK1garbage")
    assert mask_store.decode_mask_value(boxes[0]["mask"]) is None


def _shout_fixture(dy=55, thickness=8, dark_bg=False, rays=False):
    """Synthetic spiky shout bubble (night dig 3B): star outline, glyph
    ink shifted toward the rim. Returns (img, glyph, border)."""
    import cv2 as _cv2
    import numpy as _np

    h, w = 420, 480
    bg = 28 if dark_bg else 180
    img = _np.full((h, w, 3), bg, dtype=_np.uint8)
    cx, cy = 240, 210
    if rays:
        _cv2.circle(img, (cx, cy), 75, (255, 255, 255), -1)
        _cv2.circle(img, (cx, cy), 75, (0, 0, 0), thickness)
        for k in range(8):
            ang = k * _np.pi / 4
            x1 = int(cx + 84 * _np.cos(ang)); y1 = int(cy + 84 * _np.sin(ang))
            x2 = int(cx + 155 * _np.cos(ang)); y2 = int(cy + 155 * _np.sin(ang))
            _cv2.line(img, (x1, y1), (x2, y2), (0, 0, 0), thickness)
    else:
        pts = []
        for k in range(16):
            r = 165 if k % 2 == 0 else 85
            ang = k * _np.pi / 8
            pts.append([int(cx + r * _np.cos(ang)), int(cy + r * _np.sin(ang))])
        _cv2.fillPoly(img, [_np.array(pts)], (255, 255, 255))
        _cv2.polylines(img, [_np.array(pts)], True, (0, 0, 0), thickness)
    border = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY) < 60
    glyph = _np.zeros((h, w), dtype=_np.uint8)
    _cv2.putText(glyph, "NO!", (cx - 62, cy + dy), _cv2.FONT_HERSHEY_SIMPLEX,
                 1.2, 255, 6, _cv2.LINE_AA)
    glyph_bin = glyph > 0
    img[glyph_bin] = (0, 0, 0)
    return img, glyph_bin, border & ~glyph_bin


def test_shout_bubble_border_protection_and_glyph_coverage():
    """I-M1 on shout fixtures: border fully protected, glyph fully
    paintable, at rim offsets that previously scored 0 protected
    border px and 0% glyph coverage."""
    import cv2 as _cv2
    import numpy as _np

    from app.detector.bubble_mask import derive_bubble_mask
    from app.detector.mask_builder import bubble_border_protect_mask
    from app.detector.boxes import BubbleBox

    for rays, thickness, dark in ((False, 8, False), (False, 16, True), (True, 8, False), (True, 8, True)):
        img, glyph, border = _shout_fixture(dy=55, thickness=thickness, dark_bg=dark, rays=rays)
        ys, xs = _np.nonzero(glyph)
        box = BubbleBox(
            x1=int(xs.min()) - 16, y1=int(ys.min()) - 16,
            x2=int(xs.max()) + 17, y2=int(ys.max()) + 17,
            confidence=0.9,
        )
        box.letters = (glyph[box.y1:box.y2, box.x1:box.x2] * 255).astype(_np.uint8)
        bmask = derive_bubble_mask(
            img, (box.x1, box.y1, box.x2, box.y2), letters=box.letters)
        assert bmask is not None, (rays, thickness, dark)
        if not rays:
            # Closed star: interior derivation must keep the bubble
            # (glyph at the rim no longer forces the rect fallback).
            assert bmask.get("kind") == "bubble", (rays, thickness, dark, bmask)
        box.bubble_mask = bmask
        protected = bubble_border_protect_mask(img.shape[:2], [box], img)
        assert protected is not None
        assert int(_np.count_nonzero(protected & border)) > 0, (rays, thickness, dark)
        assert int(_np.count_nonzero(protected & glyph)) == 0, (rays, thickness, dark)


def test_packed_mask_decode_reads_container_once_per_page(tmp_path, monkeypatch):
    """A multi-box page must not re-read the whole .masks container
    for every mask: 12 refs into one container = 1 container read.
    A rewritten container (same path, new stat) must not serve stale
    bytes from the cache."""
    import base64 as _b64
    from pathlib import Path as _Path

    import cv2 as _cv2
    import numpy as _np

    import app.config as config
    import app.mask_store as mask_store

    proc = tmp_path / "processed"
    cid = "cafe1234"
    (proc / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc)
    monkeypatch.setattr(mask_store, "PROCESSED_DIR", proc)

    def png_bytes(seed: int) -> bytes:
        arr = _np.full((12, 9), seed % 256, dtype=_np.uint8)
        ok, buf = _cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    boxes = []
    for i in range(6):
        box = {"id": f"box_{i}"}
        for key in ("mask", "letters_mask"):
            box[key] = _b64.b64encode(png_bytes(i * 7 + 1)).decode()
        boxes.append(box)
    assert mask_store.externalize_page_masks(proc / cid, 0, boxes) == 12
    container = next((proc / cid / "masks").glob("*.masks"))

    reads = []
    real_read_bytes = _Path.read_bytes

    def counting_read_bytes(self):
        if self.suffix == ".masks":
            reads.append(str(self))
        return real_read_bytes(self)

    monkeypatch.setattr(_Path, "read_bytes", counting_read_bytes)
    for box in boxes:
        for key in ("mask", "letters_mask"):
            assert mask_store.decode_mask_value(box[key]) is not None
    assert len(reads) == 1, f"container read {len(reads)}x for 12 masks"

    # Same path, changed content: stat key must miss, never stale.
    container.write_bytes(b"MGMPK1garbage-longer-than-before")
    assert mask_store.decode_mask_value(boxes[0]["mask"]) is None


def test_preserve_guard_sees_bubble_sfx():
    """B4 (night dig 4B): bubble sfx is active content, not preserved art.

    Stress-4: postprocess preserve_region(add) swallowed 6/11 bubble sfx
    because is_active_speech_object only saw dialogue kinds/translations.
    Bubble evidence (verified balloon / bubble container) with no preserve
    disposition must conflict; drawn non-bubble sfx stays preservable.
    """
    from app.region_policy import (
        is_active_speech_object,
        preserve_region_speech_conflicts,
    )
    from app.manifest_utils import page_finish_blockers

    region = {"x1": 0, "y1": 0, "x2": 100, "y2": 100}
    bubble_sfx = {
        "id": "bs1", "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
        "vision_kind": "sfx", "translation": "",
        "container": "bubble", "verified_balloon": True,
        "editorial_disposition": "untranslated",
        "i_t3_skipped_bubble": True, "source_cap_px": 36,
    }
    art_sfx = {
        "id": "as1", "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
        "vision_kind": "sfx", "translation": "",
        "container": "free", "verified_balloon": False,
        "editorial_disposition": "preserve",
    }
    assert is_active_speech_object(bubble_sfx)
    assert not is_active_speech_object(art_sfx)
    page = {"preserve_regions": [region], "text_objects": [bubble_sfx, art_sfx]}
    assert preserve_region_speech_conflicts(page, region) == ["bs1"]
    kinds = {(b["kind"], b.get("object_id")) for b in page_finish_blockers(page, 0)}
    assert ("preserve_conflict", "bs1") in kinds
    assert ("preserve_conflict", "as1") not in kinds
