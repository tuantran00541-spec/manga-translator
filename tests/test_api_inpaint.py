from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from app.detector.boxes import BubbleBox
from app.image_io import read_image, write_image
from app.inpaint import api_inpaint
from app.inpaint.lama_inpainter import Inpainter
from app.pipeline import ChapterPipeline


def _encode_png_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_textured_panel(h: int = 240, w: int = 260) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    img = np.full((h, w, 3), (185, 200, 215), dtype=np.uint8)
    for x in range(0, w, 12):
        cv2.line(img, (x, 0), (x + 35, h - 1), (35, 65, 160), 2)
    for y in range(0, h, 18):
        cv2.line(img, (0, y), (w - 1, y + 10), (140, 40, 50), 2)
    img = np.clip(img.astype(np.int16) + rng.integers(-18, 19, img.shape), 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[70:170, 75:185] = 255
    return img, mask


def test_inpaint_settings_defaults_and_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(api_inpaint, "INPAINT_SETTINGS_PATH", tmp_path / "inpaint_settings.json")
    defaults = api_inpaint.load_inpaint_settings()
    assert defaults["enabled"] is False
    assert defaults["hybrid_auto"] is False
    assert defaults["rescue_only"] is True
    assert defaults["model"] == "openai/gpt-image-2.5-flare"
    assert defaults["quality"] == "low"
    assert defaults["pack_atlas"] is True
    assert defaults["max_api_calls_per_chapter"] == 3

    saved = api_inpaint.save_inpaint_settings({
        "enabled": True,
        "hybrid_auto": True,
        "rescue_only": False,
        "provider_id": "custom-gw",
        "model": "openai/gpt-image-2.5-flare",
        "quality": "auto",  # must be coerced to "low" to prevent expensive auto billing
        "max_api_calls_per_chapter": 99,
        "pack_atlas": False,
    })
    assert saved["enabled"] is True
    assert saved["rescue_only"] is False
    assert saved["provider_id"] == "custom-gw"
    assert saved["quality"] == "low"
    assert saved["max_api_calls_per_chapter"] == 20  # clamped
    assert saved["pack_atlas"] is False
    assert api_inpaint.load_inpaint_settings() == saved


def test_complexity_score_separates_flat_bubble_from_sfx_art():
    flat = np.full((220, 220, 3), 252, dtype=np.uint8)
    flat_mask = np.zeros((220, 220), dtype=np.uint8)
    flat_mask[60:160, 60:160] = 255
    assert api_inpaint.region_complexity_score(flat, flat_mask) == 0.0
    assert api_inpaint.is_complex_for_ai(flat, flat_mask) is False

    art, art_mask = _make_textured_panel()
    score = api_inpaint.region_complexity_score(art, art_mask)
    assert score >= 0.52
    assert api_inpaint.is_complex_for_ai(art, art_mask) is True


def test_pack_and_unpack_single_2x2_3x3_and_3x4_atlas():
    c1 = np.full((180, 240, 3), (10, 40, 220), dtype=np.uint8)
    c2 = np.full((260, 140, 3), (30, 210, 50), dtype=np.uint8)
    c3 = np.full((120, 300, 3), (220, 60, 20), dtype=np.uint8)
    c4 = np.full((200, 200, 3), (180, 180, 40), dtype=np.uint8)

    single_atlas, single_slots, grid_single = api_inpaint.pack_regions_to_atlas([c1])
    assert single_atlas.size == (1024, 1024)
    assert grid_single == (1, 1)
    unpacked_single = api_inpaint.unpack_atlas(single_atlas, single_slots)
    assert unpacked_single[0].shape == c1.shape

    grid_atlas, grid_slots, grid_2x2 = api_inpaint.pack_regions_to_atlas([c1, c2, c3, c4])
    assert grid_atlas.size == (1024, 1024)
    assert grid_2x2 == (2, 2)
    unpacked = api_inpaint.unpack_atlas(grid_atlas, grid_slots)
    assert [u.shape for u in unpacked] == [c1.shape, c2.shape, c3.shape, c4.shape]
    for orig, rec in zip((c1, c2, c3, c4), unpacked):
        assert np.max(np.abs(orig.astype(int) - rec.astype(int))) <= 2

    nine_crops = [
        np.full((140 + (i % 3) * 20, 160 + (i % 2) * 30, 3), (20 * i + 10, 255 - 20 * i, 120), dtype=np.uint8)
        for i in range(9)
    ]
    atlas_3x3, slots_3x3, grid_3x3 = api_inpaint.pack_regions_to_atlas(nine_crops)
    assert atlas_3x3.size == (1024, 1024)
    assert grid_3x3 == (3, 3)
    unpacked_9 = api_inpaint.unpack_atlas(atlas_3x3, slots_3x3)
    assert [u.shape for u in unpacked_9] == [c.shape for c in nine_crops]

    twelve_crops = [
        np.full((160 + (i % 2) * 30, 200 + (i % 3) * 20, 3), (15 * i + 20, 240 - 15 * i, 100 + i * 5), dtype=np.uint8)
        for i in range(12)
    ]
    atlas_3x4, slots_3x4, grid_3x4 = api_inpaint.pack_regions_to_atlas(twelve_crops)
    assert atlas_3x4.size == (1024, 1024)
    assert grid_3x4 == (3, 4)
    unpacked_12 = api_inpaint.unpack_atlas(atlas_3x4, slots_3x4)
    assert [u.shape for u in unpacked_12] == [c.shape for c in twelve_crops]
    for orig, rec in zip(twelve_crops, unpacked_12):
        assert np.max(np.abs(orig.astype(int) - rec.astype(int))) <= 2


def test_plan_atlas_batches_dynamic_3x4_3x3_and_2x2():
    small_regions = [{"crop": np.zeros((200, 240, 3), dtype=np.uint8)} for _ in range(12)]
    assert api_inpaint.plan_atlas_batches(small_regions, pack_atlas=True, max_calls=3) == [list(range(12))]

    medium_regions = [{"crop": np.zeros((300, 320, 3), dtype=np.uint8)} for _ in range(9)]
    assert api_inpaint.plan_atlas_batches(medium_regions, pack_atlas=True, max_calls=3) == [list(range(9))]

    large_regions = [{"crop": np.zeros((520, 480, 3), dtype=np.uint8)} for _ in range(6)]
    assert api_inpaint.plan_atlas_batches(large_regions, pack_atlas=True, max_calls=1) == [[0, 1, 2, 3]]

    mixed = [
        {"crop": np.zeros((500, 450, 3), dtype=np.uint8)},  # 0 large
        {"crop": np.zeros((300, 320, 3), dtype=np.uint8)},  # 1 medium
        {"crop": np.zeros((500, 450, 3), dtype=np.uint8)},  # 2 large
        {"crop": np.zeros((300, 320, 3), dtype=np.uint8)},  # 3 medium
        {"crop": np.zeros((300, 320, 3), dtype=np.uint8)},  # 4 medium
        {"crop": np.zeros((300, 320, 3), dtype=np.uint8)},  # 5 medium
        {"crop": np.zeros((300, 320, 3), dtype=np.uint8)},  # 6 medium
    ]
    assert api_inpaint.plan_atlas_batches(mixed, pack_atlas=True, max_calls=2) == [[0, 2], [1, 3, 4, 5, 6]]

    # 1 large + 1 small crop MUST coalesce into 1 single 2x2 call (never waste 2 separate 1x1 calls!)
    two_mixed = [
        {"crop": np.zeros((500, 450, 3), dtype=np.uint8)},
        {"crop": np.zeros((200, 220, 3), dtype=np.uint8)},
    ]
    assert api_inpaint.plan_atlas_batches(two_mixed, pack_atlas=True, max_calls=3) == [[0, 1]]


def test_align_ai_crop_corrects_vertical_shift_and_scale_drift():
    orig, mask = _make_textured_panel(240, 260)
    h, w = orig.shape[:2]
    # Simulate gpt-image-2 subtle 3.5% vertical scale + 4px shift drift
    drift_mat = np.array([[1.0, 0.0, 2.0], [0.0, 1.035, -4.0]], dtype=np.float32)
    drifted = cv2.warpAffine(orig, drift_mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    valid = cv2.dilate((mask > 127).astype(np.uint8) * 255, np.ones((11, 11), np.uint8)) == 0
    mse_before = float(np.mean((orig[valid].astype(np.float32) - drifted[valid].astype(np.float32)) ** 2))

    aligned = api_inpaint.align_ai_crop(orig, drifted, mask)
    mse_after = float(np.mean((orig[valid].astype(np.float32) - aligned[valid].astype(np.float32)) ** 2))
    assert mse_after < mse_before * 0.35


def test_inpaint_regions_via_api_packs_4_into_1_call_and_respects_budget(monkeypatch):
    fake_provider = SimpleNamespace(
        id="generic-gw",
        label="Generic Gateway",
        api_base="https://gateway.example.test/v1",
        protocol="openai",
        auth_scheme="bearer",
    )
    monkeypatch.setattr(
        api_inpaint,
        "resolve_api_inpaint_target",
        lambda **kwargs: (fake_provider, "sk-test", "openai/gpt-image-2.5-flare", "low"),
    )
    monkeypatch.setattr(api_inpaint, "validate_url", lambda url: url)

    calls = []

    class FakeResp:
        ok = True
        status_code = 200
        text = ""

        def __init__(self, img: Image.Image):
            self._b64 = _encode_png_b64(img)

        def json(self):
            return {"data": [{"b64_json": self._b64}]}

    def fake_post(url, headers=None, data=None, files=None, timeout=None, allow_redirects=False):
        calls.append({"url": url, "data": dict(data or {})})
        sent_bytes = files["image"][1]
        sent_img = Image.open(io.BytesIO(sent_bytes)).convert("RGB")
        return FakeResp(sent_img)

    monkeypatch.setattr(api_inpaint, "public_request", lambda _method, url, **kw: fake_post(url, **kw))

    regions = [
        {"crop": np.full((120, 140, 3), 100 + i * 8, dtype=np.uint8), "mask": np.full((120, 140), 255, dtype=np.uint8)}
        for i in range(14)
    ]
    outputs = api_inpaint.inpaint_regions_via_api(regions, pack_atlas=True, max_calls=1)
    assert len(calls) == 1
    assert calls[0]["url"] == "https://gateway.example.test/v1/images/edits"
    assert calls[0]["data"]["model"] == "openai/gpt-image-2.5-flare"
    assert calls[0]["data"]["size"] == "1024x1024"
    assert "3x4 grid" in calls[0]["data"]["prompt"]
    assert "NEVER erase" in calls[0]["data"]["prompt"]
    assert all(out is not None for out in outputs[:12])
    assert outputs[12] is None and outputs[13] is None


def test_atlas_failure_keeps_results_in_slots_from_other_batches(monkeypatch):
    monkeypatch.setattr(api_inpaint, "resolve_api_inpaint_target", lambda **kw: (object(), "key", "model", "low"))

    def edit(provider, key, model, quality, atlas, *, grid_dim):
        if grid_dim == 2:
            raise RuntimeError("simulated image API failure")
        return atlas

    monkeypatch.setattr(api_inpaint, "_call_images_edit_endpoint", edit)
    crops = [np.full((440, 460, 3) if i in (0, 3) else (140, 150, 3), 30 + i, np.uint8)
             for i in range(7)]
    outputs = api_inpaint.inpaint_regions_via_api([{"crop": crop} for crop in crops], max_calls=2)

    for i, (crop, output) in enumerate(zip(crops, outputs, strict=True)):
        if i in (0, 3):
            assert output is None
        else:
            assert np.array_equal(output, crop)

    with pytest.raises(RuntimeError, match="simulated image API failure"):
        api_inpaint.inpaint_regions_via_api([{"crop": crops[0]}, {"crop": crops[3]}], max_calls=1)


def test_hybrid_finalize_discards_temporary_files_on_failure(tmp_path):
    pipe = ChapterPipeline()
    intermediate = tmp_path / "interrupted-clean.tmp.png"
    auto = tmp_path / "interrupted-auto.tmp.png"
    intermediate.write_bytes(b"invalid image")
    auto.touch()
    page = {"tmp_clean": str(intermediate), "tmp_auto_clean": str(auto)}
    errors = []

    pipe._finalize_chapter_ai_batch("chapter", tmp_path, [(0, page, None)], {}, [], [], errors, None)

    assert len(errors) == 1 and errors[0][0] == 0
    assert not intermediate.exists() and not auto.exists()


def test_inpaint_settings_endpoints_and_ai_repaint_route(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import app.routers.editor as editor_router

    monkeypatch.setattr(api_inpaint, "INPAINT_SETTINGS_PATH", tmp_path / "inpaint_settings.json")
    monkeypatch.setattr(
        editor_router,
        "list_configured_image_providers",
        lambda: [{"id": "generic-gw", "label": "Generic Gateway", "api_base": "https://gw.test/v1", "protocol": "openai"}],
    )

    test_app = FastAPI()
    test_app.include_router(editor_router.router)
    client = TestClient(test_app)

    r_get = client.get("/api/inpaint/settings")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["model"] == "openai/gpt-image-2.5-flare"
    assert body["rescue_only"] is True
    assert body["providers"][0]["id"] == "generic-gw"

    r_put = client.put("/api/inpaint/settings", json={
        "enabled": True,
        "hybrid_auto": True,
        "rescue_only": True,
        "provider_id": "generic-gw",
        "model": "openai/gpt-image-2.5-flare",
        "quality": "low",
        "max_api_calls_per_chapter": 4,
        "pack_atlas": True,
    })
    assert r_put.status_code == 200
    assert r_put.json()["enabled"] is True
    assert r_put.json()["max_api_calls_per_chapter"] == 4

    # Test POST /api/repaint_mask with mode="ai" dispatches to pipeline.repaint_mask_ai
    cid = "deadbeef"
    ch_dir = tmp_path / "raw" / cid
    ch_dir.mkdir(parents=True)
    orig_path = ch_dir / "page_001.png"
    cv2.imwrite(str(orig_path), np.full((64, 64, 3), 240, dtype=np.uint8))

    monkeypatch.setattr(editor_router._app_config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(
        editor_router,
        "load_manifest_raw",
        lambda c: {"chapter_id": c, "pages": [{"original": orig_path.as_posix(), "clean": orig_path.as_posix()}]},
    )

    dispatched = {}

    def fake_repaint_ai(chapter_id, page_index, mask_array, *, provider_id=None, model=None, quality=None):
        dispatched.update({
            "chapter_id": chapter_id,
            "page_index": page_index,
            "shape": mask_array.shape,
            "provider_id": provider_id,
            "model": model,
            "quality": quality,
        })
        return {"chapter_id": chapter_id, "pages": [{"original": orig_path.as_posix(), "clean": orig_path.as_posix(), "manual_ai_applied": True}]}

    monkeypatch.setattr(editor_router.pipeline, "repaint_mask_ai", fake_repaint_ai)

    mask_png = io.BytesIO()
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(mask_png, format="PNG")
    r_ai = client.post(
        "/api/repaint_mask",
        data={
            "chapter_id": cid,
            "page_index": "0",
            "mode": "ai",
            "provider_id": "generic-gw",
            "model": "openai/gpt-image-2",
            "quality": "low",
        },
        files={"mask": ("mask.png", mask_png.getvalue(), "image/png")},
    )
    assert r_ai.status_code == 200, r_ai.text
    assert dispatched == {
        "chapter_id": cid,
        "page_index": 0,
        "shape": (64, 64),
        "provider_id": "generic-gw",
        "model": "openai/gpt-image-2",
        "quality": "low",
    }


def test_universal_image_endpoint_fallback_generations_json_and_cache(monkeypatch):
    api_inpaint._LEARNED_IMAGE_ROUTES.clear()
    fake_provider = SimpleNamespace(
        id="agnes",
        label="Agnes AI",
        api_base="https://apihub.agnes-ai.com/v1",
        protocol="openai",
    )
    monkeypatch.setattr(api_inpaint, "validate_url", lambda url: url)

    calls = []
    sample = Image.new("RGB", (64, 64), (12, 34, 56))
    b64 = _encode_png_b64(sample)

    class _Resp:
        def __init__(self, status_code, payload=None, text=""):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload
            self.text = text
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._payload

    def fake_request(_method, url, **kw):
        calls.append((url, "json" in kw))
        if url.endswith("/images/edits"):
            return _Resp(503, {"error": {"message": "no available server"}})
        if url.endswith("/images/generations") and "json" in kw:
            assert kw["json"]["image"].startswith("data:image/png;base64,")
            return _Resp(200, {"data": [{"b64_json": b64}]})
        return _Resp(404, {"error": {"message": "not found"}})

    monkeypatch.setattr(api_inpaint, "public_request", fake_request)

    out1 = api_inpaint._call_images_edit_endpoint(
        fake_provider, "sk-1", "agnes-image-2.5-flash", "low", sample, grid_dim=1
    )
    assert out1.size == (64, 64)
    assert calls == [
        ("https://apihub.agnes-ai.com/v1/images/edits", False),
        ("https://apihub.agnes-ai.com/v1/images/generations", True),
    ]

    # Second call must hit the learned /images/generations route directly on attempt 1
    calls.clear()
    out2 = api_inpaint._call_images_edit_endpoint(
        fake_provider, "sk-1", "agnes-image-2.5-flash", "low", sample, grid_dim=1
    )
    assert out2.size == (64, 64)
    assert calls == [("https://apihub.agnes-ai.com/v1/images/generations", True)]


def test_universal_image_endpoint_fallback_chat_multimodal(monkeypatch):
    api_inpaint._LEARNED_IMAGE_ROUTES.clear()
    fake_provider = SimpleNamespace(
        id="openrouter",
        label="OpenRouter",
        api_base="https://openrouter.ai/api/v1",
        protocol="openai",
    )
    monkeypatch.setattr(api_inpaint, "validate_url", lambda url: url)

    sample = Image.new("RGB", (48, 48), (90, 80, 70))
    b64 = _encode_png_b64(sample)

    class _Resp:
        def __init__(self, status_code, payload=None):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload
            self.text = ""
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._payload

    def fake_request(_method, url, **kw):
        if url.endswith("/chat/completions"):
            assert kw["json"]["modalities"] == ["image", "text"]
            return _Resp(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "images": [{"image_url": {"url": f"data:image/png;base64,{b64}"}}]
                            }
                        }
                    ]
                },
            )
        return _Resp(404, {"error": {"message": "not found"}})

    monkeypatch.setattr(api_inpaint, "public_request", fake_request)

    out = api_inpaint._call_images_edit_endpoint(
        fake_provider, "sk-or", "google/gemini-2.5-flash-image-preview", "low", sample, grid_dim=1
    )
    assert out.size == (48, 48)


def test_universal_image_endpoint_fallback_edits_json_array_together_and_openrouter(monkeypatch):
    monkeypatch.setattr(api_inpaint, "validate_url", lambda url: url)
    sample = Image.new("RGB", (32, 32), (20, 40, 60))
    b64 = _encode_png_b64(sample)

    class _Resp:
        def __init__(self, status_code, payload=None):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload
            self.text = ""
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._payload

    # 1. OpenAI JSON / ZenMux: POST /images/edits with images=[{"image_url": ...}]
    api_inpaint._LEARNED_IMAGE_ROUTES.clear()
    p_zen = SimpleNamespace(id="zen", label="ZenMux", api_base="https://zen.example/v1", protocol="openai")
    monkeypatch.setattr(
        api_inpaint,
        "public_request",
        lambda _m, url, **kw: _Resp(200, {"data": [{"b64_json": b64}]})
        if url.endswith("/images/edits") and isinstance((kw.get("json") or {}).get("images"), list)
        else _Resp(400, {"error": {"message": "bad"}}),
    )
    assert api_inpaint._call_images_edit_endpoint(p_zen, "k", "m", "low", sample).size == (32, 32)

    # 2. Together AI: POST /images/generations with image_url + reference_images
    api_inpaint._LEARNED_IMAGE_ROUTES.clear()
    p_tog = SimpleNamespace(id="tog", label="Together", api_base="https://api.together.xyz/v1", protocol="openai")
    monkeypatch.setattr(
        api_inpaint,
        "public_request",
        lambda _m, url, **kw: _Resp(200, {"data": [{"b64_json": b64}]})
        if url.endswith("/images/generations") and "image_url" in (kw.get("json") or {})
        else _Resp(404, {"error": {"message": "nope"}}),
    )
    assert api_inpaint._call_images_edit_endpoint(p_tog, "k", "flux-kontext", "low", sample).size == (32, 32)

    # 3. OpenRouter Unified Media: POST /api/v1/images with input_references
    api_inpaint._LEARNED_IMAGE_ROUTES.clear()
    p_or = SimpleNamespace(id="or", label="OpenRouter", api_base="https://openrouter.ai/api/v1", protocol="openai")
    monkeypatch.setattr(
        api_inpaint,
        "public_request",
        lambda _m, url, **kw: _Resp(200, {"data": [{"b64_json": b64}]})
        if url.endswith("/api/v1/images") and "input_references" in (kw.get("json") or {})
        else _Resp(404, {"error": {"message": "nope"}}),
    )
    assert api_inpaint._call_images_edit_endpoint(p_or, "k", "img-model", "low", sample).size == (32, 32)


def test_bw_manga_complexity_not_penalized_and_unedited_ai_echo_rejected():
    # B/W manga free-text crop over inked lines (zero chroma)
    bw = np.full((240, 240, 3), 240, dtype=np.uint8)
    for i in range(0, 240, 14):
        cv2.line(bw, (i, 0), (i - 40, 240), (20, 20, 20), 2)
    mask = np.zeros((240, 240), dtype=np.uint8)
    mask[80:140, 70:170] = 255

    score = api_inpaint.region_complexity_score(bw, mask)
    assert score >= 0.55

    # If AI returns an unedited copy of the source crop, is_unedited_ai_echo must catch it
    assert api_inpaint.is_unedited_ai_echo(bw, bw.copy(), mask) is True
    edited = bw.copy()
    edited[mask > 127] = (140, 140, 140)
    assert api_inpaint.is_unedited_ai_echo(bw, edited, mask) is False


def test_hybrid_auto_skips_closed_speech_bubble_cluster(monkeypatch):
    art, _ = _make_textured_panel(260, 280)
    # Draw white speech bubble in the center surrounded by textured art
    cv2.ellipse(art, (140, 130), (65, 55), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(art, (140, 130), (65, 55), 0, 0, 360, (15, 15, 15), 3)
    bmask = {
        "bbox": [75, 75, 205, 185],
        "cx": 140,
        "cy": 130,
        "rows": [[[4, 126]] for _ in range(24)],
        "kind": "bubble",
    }
    box = BubbleBox(
        95, 95, 185, 165, 0.95,
        np.full((70, 90), 255, np.uint8),
        safe_to_inpaint=True,
        bubble_mask=bmask,
    )
    monkeypatch.setattr(
        "app.inpaint.lama_inpainter.load_inpaint_settings",
        lambda: {
            "enabled": True,
            "hybrid_auto": True,
            "rescue_only": False,
            "provider_id": "generic-gw",
            "model": "agnes-image-2.5-flash",
            "quality": "low",
            "max_api_calls_per_chapter": 4,
            "pack_atlas": True,
        },
    )
    called = []
    monkeypatch.setattr(
        "app.inpaint.lama_inpainter.inpaint_regions_via_api",
        lambda regions, **kw: called.append(len(regions)) or [r["crop"] for r in regions],
    )
    inp = Inpainter()
    inp._lama_fill = lambda image, crop, lmask, crop_box, **kw: image
    inp.inpaint(art, [box])
    assert called == []
