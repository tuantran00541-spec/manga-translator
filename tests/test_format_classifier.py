from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from app.ai_mode.format_classifier import (
    build_format_probe_sheet,
    classify_comic_format_with_vision,
    parse_format_verdict,
)
from app.ai_providers import PROVIDERS, resolve_provider
from app.pipeline import ChapterPipeline


def _make_images(tmp_path: Path, count: int, size: tuple[int, int] = (690, 1000)) -> list[Path]:
    paths: list[Path] = []
    for i in range(count):
        p = tmp_path / f"{i:03d}.png"
        Image.new("RGB", size, (40 + (i * 15) % 180, 90, 140)).save(p)
        paths.append(p)
    return paths


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"format": "manhwa", "reason": "bubble split across seam"}', "manhwa"),
        ('```json\n{"format": "webtoon", "reason": "vertical scroll"}\n```', "manhwa"),
        ('Verdict: {"comic_format": "manhua"}', "manhwa"),
        ('{"format": "MANGA", "reason": "discrete B&W pages"}', "manga"),
        ("no json here", None),
        ('{"format": "novel"}', None),
        ("", None),
    ],
)
def test_parse_format_verdict(raw: str, expected: str | None):
    assert parse_format_verdict(raw) == expected


@pytest.mark.parametrize("count", [1, 2, 3, 24])
def test_build_format_probe_sheet_produces_valid_jpeg(tmp_path: Path, count: int):
    paths = _make_images(tmp_path, count)
    data = build_format_probe_sheet(paths)
    assert isinstance(data, bytes) and len(data) > 200
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "JPEG"
        assert im.width > 100 and im.height > 100


def test_build_format_probe_sheet_empty():
    assert build_format_probe_sheet([]) is None


def test_classify_openai_sends_minimal_reasoning_for_deepseek_and_cap_for_muse(tmp_path: Path):
    paths = _make_images(tmp_path, 6)
    provider = resolve_provider(
        "minirouter",
        label="MiniRouter",
        protocol="openai",
        api_base="https://api.minirouter.sh/v1",
    )
    captured: list[dict] = []

    def fake_proxy_post(**kwargs):
        captured.append(kwargs)
        return (
            SimpleNamespace(
                status_code=200,
                headers={},
                text="",
                json=lambda: {"choices": [{"message": {"content": '{"format": "manhwa", "reason": "seam"}'}}]},
                close=lambda: None,
            ),
            kwargs.get("payload"),
            {},
        )

    with patch("app.ai_mode.format_classifier.api_proxy.proxy_post", side_effect=fake_proxy_post):
        v1 = classify_comic_format_with_vision(paths, provider, "meta/muse-ember", "k-test")
        v2 = classify_comic_format_with_vision(paths, provider, "deepseek-v4.1-flash-free", "k-test")

    assert v1 == "manhwa"
    assert v2 == "manhwa"
    assert captured[0]["url"] == "https://api.minirouter.sh/v1/chat/completions"
    assert captured[0]["payload"].get("reasoning") == {"max_tokens": 128}
    assert "reasoning_effort" not in captured[0]["payload"]
    assert captured[1]["payload"].get("reasoning_effort") == "minimal"


def test_classify_gemini_protocol(tmp_path: Path):
    paths = _make_images(tmp_path, 4)
    provider = PROVIDERS["gemini"]
    captured: dict = {}

    def fake_proxy_post(**kwargs):
        captured.update(kwargs)
        return (
            SimpleNamespace(
                status_code=200,
                headers={},
                text="",
                json=lambda: {
                    "steps": [
                        {
                            "type": "model_output",
                            "content": [{"type": "text", "text": '{"format":"manga"}'}],
                        }
                    ]
                },
                close=lambda: None,
            ),
            kwargs.get("payload"),
            {},
        )

    with patch("app.ai_mode.format_classifier.api_proxy.proxy_post", side_effect=fake_proxy_post):
        assert classify_comic_format_with_vision(paths, provider, "gemini-2.5-flash", "k-gem") == "manga"
    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert captured["is_gemini"] is True
    assert captured["headers"].get("x-goog-api-key") == "k-gem"
    assert captured["headers"].get("Api-Revision") == "2026-05-20"
    assert "Authorization" not in captured["headers"]
    assert captured["payload"]["model"] == "gemini-2.5-flash"
    assert captured["payload"]["store"] is False


def test_classify_returns_none_on_http_error(tmp_path: Path):
    paths = _make_images(tmp_path, 3)
    provider = PROVIDERS["openai"]
    with patch(
        "app.ai_mode.format_classifier.api_proxy.proxy_post",
        return_value=(
            SimpleNamespace(status_code=503, headers={}, text="", json=lambda: {}, close=lambda: None),
            {},
            {},
        ),
    ):
        assert classify_comic_format_with_vision(paths, provider, "gpt-4o-mini", "k") is None


def test_pipeline_auto_prefers_vision_classifier_over_ratio_heuristic(tmp_path: Path, monkeypatch):
    # 690x1000 pre-sliced webtoon pages: old heuristic returns "manga" (1.45 <= 1.85).
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    ch_id = "ch_auto1"
    (raw_dir / ch_id).mkdir(parents=True)
    paths = _make_images(raw_dir / ch_id, 4, size=(690, 1000))

    import app.pipeline as pipe_mod

    monkeypatch.setattr(pipe_mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(pipe_mod, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(pipe_mod, "save_manifest_raw", lambda *_a, **_k: None)

    seen_mode: list[str] = []
    monkeypatch.setattr(
        pipe_mod,
        "ingest_webtoon_pages",
        lambda *_a, **_k: (seen_mode.append("webtoon"), [{"index": 0}])[1],
    )
    monkeypatch.setattr(
        pipe_mod,
        "ingest_manga_pages",
        lambda *_a, **_k: (seen_mode.append("page"), [{"index": 0}])[1],
    )

    pipe = ChapterPipeline.__new__(ChapterPipeline)
    monkeypatch.setattr(pipe, "detector_for_profile", lambda _p: None)
    m_vision = pipe._build_chapter_from_raw_paths(
        ch_id,
        paths,
        source_url=None,
        comic_format="auto",
        format_classifier=lambda _ps: "manhwa",
    )
    assert m_vision["comic_format"] == "manhwa"
    assert m_vision["comic_format_source"] == "vision_auto"
    assert seen_mode == ["webtoon"]

    seen_mode.clear()
    m_fallback = pipe._build_chapter_from_raw_paths(
        ch_id,
        paths,
        source_url=None,
        comic_format="auto",
        format_classifier=lambda _ps: None,
    )
    assert m_fallback["comic_format"] == "manga"
    assert m_fallback["comic_format_source"] == "heuristic_fallback"
    assert seen_mode == ["page"]

    seen_mode.clear()
    called = []
    m_user = pipe._build_chapter_from_raw_paths(
        ch_id,
        paths,
        source_url=None,
        comic_format="manga",
        format_classifier=lambda _ps: (called.append(1), "manhwa")[1],
    )
    assert m_user["comic_format"] == "manga"
    assert m_user["comic_format_source"] == "user"
    assert called == []
    assert seen_mode == ["page"]
