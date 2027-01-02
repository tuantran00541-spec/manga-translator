from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent import browser as browser_mod
from app.agent.browser import BrowserSession


# --- 4a. Debounce max-wait: continuous mutations must not starve the push ---

_NODE_HARNESS = r"""
const fs = require('fs');
let now = 0;
let timerSeq = 0;
const timers = new Map();
global.setTimeout = (fn, ms) => { const id = ++timerSeq; timers.set(id, {fn, at: now + (ms || 0)}); return id; };
global.clearTimeout = (id) => timers.delete(id);
Date.now = () => now;
let mutationCb = null;
global.MutationObserver = class { constructor(cb) { mutationCb = cb; } observe() {} };
const pushes = [];
global.window = global;
global.top = global;
global.location = {href: 'https://example.com/'};
global.document = {
  readyState: 'complete',
  documentElement: {},
  body: {},
  addEventListener: () => {},
};
global.addEventListener = () => {};
global.__chaosMdPush = () => pushes.push(now);
eval(fs.readFileSync(process.argv[2], 'utf8'));
// Replace the extractor (same scope lookup at call time) so pushNow is observable.
__chaosExtractSpatial = () => ({title: 't', url: location.href, body: 'x'});
const fireDue = () => {
  for (;;) {
    let due = null;
    for (const [id, t] of timers) if (t.at <= now && (!due || t.at < due.t.at)) due = {id, t};
    if (!due) return;
    timers.delete(due.id);
    due.t.fn();
  }
};
// Continuous mutations every 100ms (< 160ms debounce) for 2s.
for (now = 0; now <= 2000; now += 100) {
  fireDue();
  if (mutationCb) mutationCb([{type: 'childList', target: {}}]);
  fireDue();
}
now = 3000; fireDue();
console.log(JSON.stringify(pushes));
"""


def test_live_observer_max_wait_under_continuous_mutations(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    js_file = tmp_path / "observer.js"
    js_file.write_text(browser_mod._LIVE_OBSERVER_JS, encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(_NODE_HARNESS, encoding="utf-8")
    out = subprocess.run([node, str(harness), str(js_file)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    pushes = json.loads(out.stdout.strip().splitlines()[-1])
    # Without max-wait the 160ms debounce resets forever: first push only
    # after mutations stop (~2160ms). With ~500ms max-wait a push must land
    # well before mutations stop, and keep landing.
    assert pushes, "no live push at all"
    assert pushes[0] <= 700, f"first push starved until {pushes[0]}ms: {pushes}"
    assert len([p for p in pushes if p <= 2000]) >= 3, pushes


def test_live_observer_only_installs_in_main_frame() -> None:
    assert "window.top !== window" in browser_mod._LIVE_OBSERVER_JS


# --- 4b. __chaosMdPush: main-frame/origin validation, schema, rate limit ---

def _session_with_page(tmp_path: Path):
    sess = BrowserSession(shots_dir=tmp_path / "browser-shots")
    frame = SimpleNamespace(url="https://example.com/page")
    page = SimpleNamespace(main_frame=frame, url="https://example.com/page")
    sess._page = page
    return sess, page, frame


def _payload(**over):
    base = {"title": "T", "url": "https://example.com/page", "scrollY": 0,
            "viewportH": 840, "scrollH": 2000, "refs": 1, "body": "hello"}
    base.update(over)
    return base


def test_live_push_valid_main_frame_writes_page_md(tmp_path: Path) -> None:
    sess, page, frame = _session_with_page(tmp_path)
    sess._on_live_push({"page": page, "frame": frame}, _payload())
    assert sess.md_version == 1
    assert "hello" in sess.md_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("mutate", [
    "subframe", "other_page", "origin_mismatch", "no_frame",
    "oversized_body", "extra_key", "wrong_type", "negative_refs",
    "bool_number", "huge_title", "non_dict",
])
def test_live_push_rejects_untrusted_or_malformed(tmp_path: Path, mutate: str) -> None:
    sess, page, frame = _session_with_page(tmp_path)
    source = {"page": page, "frame": frame}
    payload = _payload()
    if mutate == "subframe":
        # Distinct object (name= keeps SimpleNamespace equality from matching).
        source["frame"] = SimpleNamespace(url="https://example.com/page", name="sub")
    elif mutate == "other_page":
        source["page"] = SimpleNamespace(main_frame=frame)
    elif mutate == "origin_mismatch":
        payload = _payload(url="https://evil.example/page")
    elif mutate == "no_frame":
        source = {"page": page}
    elif mutate == "oversized_body":
        payload = _payload(body="x" * 500_000)
    elif mutate == "extra_key":
        payload = _payload(injected="yes")
    elif mutate == "wrong_type":
        payload = _payload(body=123)
    elif mutate == "negative_refs":
        payload = _payload(refs=-1)
    elif mutate == "bool_number":
        payload = _payload(refs=True)
    elif mutate == "huge_title":
        payload = _payload(title="t" * 10_000)
    elif mutate == "non_dict":
        payload = "hello"  # type: ignore[assignment]
    sess._on_live_push(source, payload)
    assert sess.md_version == 0, mutate
    assert not sess.md_path.exists(), mutate


def test_live_push_rate_limited_token_bucket(tmp_path: Path) -> None:
    sess, page, frame = _session_with_page(tmp_path)
    for i in range(200):
        sess._on_live_push({"page": page, "frame": frame},
                           _payload(body=f"burst {i}"))
    # Burst capacity is small; 200 instant calls must mostly be dropped.
    assert 1 <= sess.md_version <= 30, sess.md_version


# --- 5. Merge-lost hardening: nodeBudget, iframe/CAPTCHA, chmod ---

def test_snapshot_js_has_node_budget_and_iframe_captcha() -> None:
    js = browser_mod._SNAPSHOT_CORE_JS
    assert "nodeBudget" in js and "20000" in js
    assert "iframe" in js.lower()
    assert "CAPTCHA" in js


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes only")
def test_page_md_and_dir_permissions(tmp_path: Path) -> None:
    sess, page, frame = _session_with_page(tmp_path)
    sess._on_live_push({"page": page, "frame": frame}, _payload())
    assert stat.S_IMODE(sess.md_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(sess.md_path.stat().st_mode) == 0o600


# --- 4c. Idle pump: blocking queue get with timeout, not get_nowait+sleep ---

def test_worker_pump_uses_blocking_get_timeout() -> None:
    src = Path(browser_mod.__file__).read_text(encoding="utf-8")
    assert "self._q.get(timeout=" in src
    assert "wait_for_timeout(80)" not in src
    assert "time.sleep(0.08)" not in src


# --- Minor: shots dir follows profile home; sessions do not clobber ---

def test_shots_dir_derived_from_profile_home_and_unique_per_session(tmp_path: Path) -> None:
    profile = tmp_path / "home" / ".manga-agent" / "browser-profile"
    a = BrowserSession(profile_dir=profile)
    b = BrowserSession(profile_dir=profile)
    assert a.md_path.is_relative_to(tmp_path / "home" / ".manga-agent" / "browser-shots")
    assert a.md_path != b.md_path  # concurrent sessions must not clobber page.md


def test_explicit_shots_dir_respected_verbatim(tmp_path: Path) -> None:
    sess = BrowserSession(shots_dir=tmp_path / "browser-shots")
    assert sess.md_path == tmp_path / "browser-shots" / "page.md"


def test_tools_recreates_browser_when_profile_changes(tmp_path: Path, monkeypatch) -> None:
    from app.agent.tools import Workspace

    ws = Workspace(tmp_path)
    closed = []
    old = SimpleNamespace(_profile_dir=None, _shots_dir_explicit=None,
                          close=lambda: closed.append(True))
    ws.browser = old
    ws.browser_profile = tmp_path / "home" / ".manga-agent" / "browser-profile"

    created = {}

    class FakeSession:
        def __init__(self, shots_dir=None, profile_dir=None, headed_default=False):
            created.update(shots_dir=shots_dir, profile_dir=profile_dir)

        def run(self, q, **kw):
            return "ok"

    monkeypatch.setattr(browser_mod, "BrowserSession", FakeSession)
    assert ws._tool_browser("snap") == "ok"
    assert closed == [True]
    assert created["profile_dir"] == ws.browser_profile
