"""Forensic step-1 regression tests: checkpoint/cache expiry, done-on-error, L4 placeholder.

Runnable with plain unittest (VM has no pytest/fastapi) and under pytest on CI.
Heavy app dependencies are stubbed only when they cannot be imported.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace


def _stub(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, val in attrs.items():
        setattr(mod, key, val)
    sys.modules[name] = mod
    return mod


def _ensure_importable() -> None:
    try:
        import fastapi  # noqa: F401
    except Exception:
        class HTTPException(Exception):
            def __init__(self, status_code=500, detail=""):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail
        _stub("fastapi", HTTPException=HTTPException)
    for name in ("requests", "cv2"):
        try:
            __import__(name)
        except Exception:
            _stub(name)
    try:
        import loguru  # noqa: F401
    except Exception:
        logger = SimpleNamespace(
            warning=lambda *a, **k: None, info=lambda *a, **k: None,
            error=lambda *a, **k: None, debug=lambda *a, **k: None,
        )
        _stub("loguru", logger=logger)

    # App submodules pulled in by waterfall_session / contact_sheet / checkpoint.
    # Stub only the ones that fail to import in this environment.
    logger = SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None,
        error=lambda *a, **k: None, debug=lambda *a, **k: None,
    )

    class _Exc(Exception):
        pass

    candidates = {
        "app.api_proxy": {},
        "app.ai_mode.vision_json": {
            "parse_json_object": lambda text: json.loads(text or "{}"),
            "stage_headers": lambda *a, **k: {},
            "sum_usage_dicts": lambda *a, **k: {},
        },
        "app.ai_providers": {
            "CLOUD_PROVIDER_ID": "cloud",
            "PROVIDERS": {},
            "AIProvider": object,
            "auth_headers": lambda *a, **k: {},
            "is_reasoning_model": lambda *a, **k: False,
            "reasoning_payload_fields": lambda *a, **k: {},
        },
        "app.logging_config": {"logger": logger},
        "app.parameters": {
            "TRANSLATION_CONNECT_TIMEOUT_SECONDS": 10,
            "TRANSLATION_READ_TIMEOUT_SECONDS": 60,
        },
        "app.region_policy": {"text_object_in_preserve_region": lambda *a, **k: False},
        "app.security": {"validate_url": lambda url, *a, **k: url},
        "app.translation.cost": {
            "language_name": lambda code: {"vi": "Vietnamese"}.get(str(code).lower(), str(code)),
            "response_cost_usd": lambda *a, **k: None,
        },
        "app.translation.token_budget": {
            "BillableResponseError": _Exc, "ContextOverflow": _Exc, "OutputTruncated": _Exc,
        },
        "app.visual_qc.deepseek_region_client": {
            "_extract_output_text": lambda *a, **k: "",
            "_safe_error_detail": lambda *a, **k: "",
        },
        "app.visual_qc.gemini_interactions": {
            "GEMINI_INTERACTIONS_URL": "https://example.invalid",
            "extract_output_text": lambda *a, **k: "",
            "safe_error_detail": lambda *a, **k: "",
        },
        "app.config": {"PROCESSED_DIR": Path(tempfile.gettempdir()) / "forensic-processed",
                       "OUTPUT_DIR": Path(tempfile.gettempdir()) / "forensic-output"},
        "app.manifest_utils": {"load_manifest_raw": lambda *a, **k: {}},
    }
    for name, attrs in candidates.items():
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except Exception:
            _stub(name, **attrs)


_ensure_importable()

import numpy as np  # noqa: E402

from app.ai_mode import checkpoint as ckpt  # noqa: E402
from app.translation import contact_sheet as cs  # noqa: E402
from app.translation import waterfall_session as wf  # noqa: E402


def _items():
    return [
        wf.WaterfallItem(seq=1, page_index=0, obj_id="p0_a",
                         region={"x1": 10, "y1": 10, "x2": 200, "y2": 80},
                         sig="10,10,200,80", verified_balloon=True),
        wf.WaterfallItem(seq=2, page_index=0, obj_id="p0_b",
                         region={"x1": 10, "y1": 120, "x2": 200, "y2": 190},
                         sig="10,120,200,190", verified_balloon=True),
    ]


def _provider():
    return SimpleNamespace(id="testprov", label="Test", protocol="openai",
                           api_base="https://example.invalid/v1",
                           default_qc_model="model-a")


class _FakeCaller:
    """Stand-in for WaterfallSessionClient._call_chat_json, keyed by stage_tag."""

    def __init__(self, *, l4_replies=None, l5_fail=False, peek_fail=False,
                 inspect_pages=None):
        self.calls: list[tuple[str, list]] = []
        self.l4_replies = list(l4_replies or [])
        self.l5_fail = l5_fail
        self.peek_fail = peek_fail
        self.inspect_pages = inspect_pages or []

    def __call__(self, messages, *, reasoning_effort="none", max_tokens=33000,
                 stage_tag="translate", read_timeout_s=None):
        self.calls.append((stage_tag, copy.deepcopy(messages)))
        if stage_tag == "l1_ocr":
            parsed = {"1": {"t": "RUN!", "k": "speech"},
                      "2": {"t": "WAIT!", "k": "speech"}}
        elif stage_tag == "l2_grounding":
            parsed = {k: {"spk": "Hero", "to": "Friend", "tone": "urgent",
                          "cue": "shouting", "conf": "high"} for k in ("1", "2")}
        elif stage_tag == "l3_director":
            parsed = {"setting": "modern", "characters": {}, "address_matrix": {},
                      "glossary": {}, "speaker_map": {},
                      "inspect_pages": self.inspect_pages}
        elif stage_tag == "peek_page":
            if self.peek_fail:
                raise RuntimeError("peek boom")
            parsed = {"speaker_updates": {}, "address_updates": {}}
        elif stage_tag == "l4_session":
            parsed = self.l4_replies.pop(0) if self.l4_replies else {
                "1": "Chạy đi!", "2": "Đợi đã!"}
        elif stage_tag == "l5_qa":
            if self.l5_fail:
                raise RuntimeError("l5 boom")
            parsed = {"fixes": {}}
        else:  # pragma: no cover
            parsed = {}
        return parsed, json.dumps(parsed, ensure_ascii=False), {}, None

    def stages(self):
        return [tag for tag, _ in self.calls]

    def prompts_for(self, tag):
        """Last user prompt of each call with this tag (session history grows)."""
        out = []
        for t, msgs in self.calls:
            if t != tag:
                continue
            users = [m["content"] for m in msgs
                     if m.get("role") == "user" and isinstance(m.get("content"), str)]
            if users:
                out.append(users[-1])
        return out


def _run(caller, *, model="model-a", checkpoint_state=None, story_notes="",
         items=None, saved=None, cleared=None):
    client = wf.WaterfallSessionClient(
        _provider(), model, "key",
        checkpoint_save_cb=(saved.append if saved is not None else None),
        checkpoint_clear_cb=(lambda: cleared.append(True)) if cleared is not None else None,
    )
    client._call_chat_json = caller
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    return client.run_chapter(
        items if items is not None else _items(),
        image_loader=lambda pi: img,
        story_notes=story_notes,
        checkpoint_state=checkpoint_state,
    )


class TestFingerprintExpiry(unittest.TestCase):
    def test_fingerprint_varies_with_every_input(self):
        base = dict(items=_items(), provider_id="p", model="m1", target_lang="vi",
                    story_notes="notes", existing_setting="modern",
                    series_characters={"A": "nam"}, series_glossary=[{"source": "x", "target": "y"}])
        fp0 = wf.compute_waterfall_fingerprint(**base)
        variants = [
            dict(base, model="m2"),
            dict(base, provider_id="q"),
            dict(base, story_notes="other notes"),
            dict(base, existing_setting="murim"),
            dict(base, series_characters={"A": "nữ"}),
            dict(base, series_glossary=[{"source": "x", "target": "z"}]),
            dict(base, target_lang="en"),
        ]
        changed_items = _items()
        changed_items[0].sig = "11,10,200,80"
        changed_items[0].region = {"x1": 11, "y1": 10, "x2": 200, "y2": 80}
        variants.append(dict(base, items=changed_items))
        for variant in variants:
            self.assertNotEqual(fp0, wf.compute_waterfall_fingerprint(**variant))
        self.assertEqual(fp0, wf.compute_waterfall_fingerprint(**base))

    def test_stale_state_not_replayed_on_model_or_notes_change(self):
        saved: list = []
        _run(_FakeCaller(), saved=saved)
        state = copy.deepcopy(saved[-1])
        self.assertTrue(state.get("fingerprint"))

        # Same everything: replay allowed (no L1/L4 calls).
        caller = _FakeCaller()
        _run(caller, checkpoint_state=copy.deepcopy(state))
        self.assertNotIn("l1_ocr", caller.stages())
        self.assertNotIn("l4_session", caller.stages())

        # Model change: full re-run, nothing replayed.
        caller = _FakeCaller()
        _run(caller, model="model-b", checkpoint_state=copy.deepcopy(state))
        self.assertIn("l1_ocr", caller.stages())
        self.assertIn("l4_session", caller.stages())

        # Notes change: full re-run.
        caller = _FakeCaller()
        _run(caller, story_notes="đổi ghi chú", checkpoint_state=copy.deepcopy(state))
        self.assertIn("l1_ocr", caller.stages())

    def test_legacy_v1_state_discarded(self):
        legacy = {"version": 1, "target_lang": "vi",
                  "l1": {"p0_a": {"sig": "10,10,200,80", "t": "OLD", "k": "speech"}},
                  "l2": {}, "l3": None, "peek": None,
                  "l4": {"p0_a": "bản cũ", "p0_b": "bản cũ 2"}, "l5": {"done": True, "fixes": {}}}
        caller = _FakeCaller()
        result = _run(caller, checkpoint_state=legacy)
        self.assertIn("l1_ocr", caller.stages())
        self.assertEqual(result.items[0].vi_text, "Chạy đi!")

    def test_checkpoint_file_expires_on_fingerprint_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = ckpt.config.PROCESSED_DIR
            ckpt.config.PROCESSED_DIR = Path(tmp)
            try:
                (Path(tmp) / "ch1").mkdir()
                ckpt.save_waterfall_state("ch1", {"version": 2, "fingerprint": "aaa", "l4": {}})
                self.assertIsNotNone(ckpt.load_waterfall_state("ch1", expected_fingerprint="aaa"))
                self.assertIsNone(ckpt.load_waterfall_state("ch1", expected_fingerprint="bbb"))
                self.assertFalse(ckpt.waterfall_state_path("ch1").exists(),
                                 "stale state file must be cleared, not left to replay")
                ckpt.save_waterfall_state("ch1", {"version": 2, "fingerprint": "aaa"})
                self.assertTrue(ckpt.expire_waterfall_state("ch1"))
                self.assertIsNone(ckpt.load_waterfall_state("ch1"))
            finally:
                ckpt.config.PROCESSED_DIR = old


class TestStageErrorNotDone(unittest.TestCase):
    def test_l5_error_not_done_and_blocker_then_rerun_qa(self):
        saved: list = []
        result = _run(_FakeCaller(l5_fail=True), saved=saved)
        self.assertTrue(any("L5" in e for e in result.errors))
        self.assertEqual(result.blockers, result.errors)
        state = copy.deepcopy(saved[-1])
        self.assertFalse((state.get("l5") or {}).get("done"),
                         "failed L5 must not be persisted as done")

        caller = _FakeCaller()
        result2 = _run(caller, checkpoint_state=state)
        self.assertIn("l5_qa", caller.stages(), "rerun must QA again after L5 failure")
        self.assertEqual(result2.errors, [])

    def test_peek_error_not_cached_as_done(self):
        saved: list = []
        result = _run(_FakeCaller(peek_fail=True, inspect_pages=[0]), saved=saved)
        self.assertTrue(any("peek" in e for e in result.errors))
        state = copy.deepcopy(saved[-1])
        peek = state.get("peek") or {}
        self.assertFalse(peek.get("done"))

        caller = _FakeCaller(inspect_pages=[0])
        _run(caller, checkpoint_state=state)
        self.assertIn("peek_page", caller.stages(), "rerun must peek again after failure")

    def test_clear_cb_only_on_clean_success(self):
        cleared: list = []
        _run(_FakeCaller(), cleared=cleared)
        self.assertEqual(cleared, [True])
        cleared2: list = []
        _run(_FakeCaller(l5_fail=True), cleared=cleared2)
        self.assertEqual(cleared2, [], "state kept for resume when a stage failed")


class TestL4Placeholder(unittest.TestCase):
    def test_parser_treats_placeholder_as_missing(self):
        chunk = _items()
        parsed = wf.parse_l4_translations(
            {"id": "translation", "1": "translation", "2": "Đợi đã!"}, chunk)
        self.assertEqual(parsed, {"2": "Đợi đã!"})
        parsed = wf.parse_l4_translations(
            [{"id": 1, "text": "Chạy đi!"}, {"id": "2", "text": "<translation>"}], chunk)
        self.assertEqual(parsed, {"1": "Chạy đi!"})

    def test_placeholder_echo_triggers_different_format_rescue(self):
        caller = _FakeCaller(l4_replies=[
            {"id": "translation"},
            {"lines": [{"id": 1, "text": "Chạy đi!"}, {"id": 2, "text": "Đợi đã!"}]},
        ])
        result = _run(caller)
        self.assertEqual([it.vi_text for it in result.items], ["Chạy đi!", "Đợi đã!"])
        self.assertEqual(result.errors, [])
        prompts = caller.prompts_for("l4_session")
        self.assertEqual(len(prompts), 2)
        for prompt in prompts:
            self.assertNotIn('{"id":"translation"}', prompt)
            self.assertNotIn('{"id": "translation"}', prompt)
        self.assertIn('[{"id":', prompts[1].replace(" ", ""),
                      "rescue must use a different (array) format")

    def test_still_missing_after_rescue_is_blocker(self):
        caller = _FakeCaller(l4_replies=[{"id": "translation"}, {"id": "translation"}])
        result = _run(caller)
        self.assertTrue(any("L4" in e for e in result.errors))
        self.assertEqual(result.blockers, result.errors)


class TestContactCacheExpiry(unittest.TestCase):
    ENTRIES = [{"id": "a1", "page": 1, "kind": "dialogue", "cue": "x", "src": "RUN!"}]

    def _fp(self, **over):
        kw = dict(entries=self.ENTRIES, model="m1", target_lang="vi", setting="modern",
                  story_notes="notes", cast_bible={"characters": [{"name": "A"}]},
                  glossary=[{"source": "x", "target": "y"}])
        kw.update(over)
        return cs.contact_cache_fingerprint(**kw)

    def test_fingerprint_varies(self):
        fp0 = self._fp()
        self.assertEqual(fp0, self._fp())
        for over in (dict(model="m2"), dict(story_notes="khác"), dict(setting="murim"),
                     dict(cast_bible={"characters": [{"name": "B"}]}),
                     dict(glossary=[{"source": "x", "target": "z"}]),
                     dict(entries=[{**self.ENTRIES[0], "src": "WAIT!"}])):
            self.assertNotEqual(fp0, self._fp(**over))

    def test_stage2_skip_only_on_matching_fingerprint(self):
        fp = self._fp()
        self.assertTrue(cs.contact_stage2_skip_allowed(fp, fp, all_translated=True))
        self.assertFalse(cs.contact_stage2_skip_allowed(None, fp, all_translated=True),
                         "legacy cache without fingerprint must not skip Stage 2")
        self.assertFalse(cs.contact_stage2_skip_allowed("stale", fp, all_translated=True))
        self.assertFalse(cs.contact_stage2_skip_allowed(fp, fp, all_translated=False))

    def test_cast_bible_freshness(self):
        fp = self._fp()
        bible = cs.stamp_cast_bible({"setting": "modern", "characters": [{"name": "A"}]}, fp)
        self.assertTrue(cs.cast_bible_is_fresh(bible, fp))
        self.assertFalse(cs.cast_bible_is_fresh(bible, "other"))
        self.assertFalse(cs.cast_bible_is_fresh({"characters": [{"name": "A"}]}, fp),
                         "legacy unstamped bible must not be reused forever")


if __name__ == "__main__":
    unittest.main()
