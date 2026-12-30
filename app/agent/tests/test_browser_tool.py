from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading
from types import SimpleNamespace

from app.agent.session import AgentSession
from app.agent.tools import Workspace


_TEST_HTML = """<!doctype html>
<html>
<head><title>Chaos Browser Test</title></head>
<body>
  <h1>Demo App</h1>
  <label for="q">Search Box</label>
  <input id="q" type="text" placeholder="Type query" />
  <button id="go" onclick="document.getElementById('out').innerText = 'Result: ' + document.getElementById('q').value">Run Search</button>
  <div id="out">Waiting</div>
  <a id="next-link" href="#clicked-next">Next Page</a>
  <p id="astral">📚 𝐏𝐥𝐚𝐲𝐥𝐢𝐬𝐭 🔥 🎵 𝐌𝐮𝐬𝐢𝐜 𝐕𝐢𝐝𝐞𝐨 𝐂𝐨𝐥𝐥𝐞𝐜𝐭𝐢𝐨𝐧 𝟐𝟎𝟐𝟔 🎧</p>
  <div style="height: 2200px">Spacer</div>
  <h2>Bottom Section</h2>
  <button id="bottom-btn">Bottom Action</button>
</body>
</html>"""


_SPATIAL_HTML = """<!doctype html>
<html>
<head><title>Spatial Stream Test</title></head>
<body style="margin:0;padding:12px;font-family:sans-serif">
  <div style="display:flex;align-items:center;width:1100px;gap:8px">
    <input id="url" type="text" placeholder="Address Bar" style="order:2;width:280px" />
    <button id="reload" style="order:1">Reload</button>
    <button id="signin" style="order:3;margin-left:auto">Sign in</button>
  </div>
  <div id="async-box" style="margin-top:48px">Loading...</div>
  <script>
    setTimeout(() => {
      const b = document.createElement('button');
      b.innerText = 'Late Hydrated Chip';
      document.body.insertBefore(b, document.body.firstChild);
      document.getElementById('async-box').innerText = 'LIVE STREAM READY';
    }, 1200);
  </script>
</body>
</html>"""


_ZERO_BODY_HTML = """<!doctype html>
<html>
<head><title>Zero Body Shadow Test</title></head>
<body style="height:0;margin:0;overflow:visible">
  <div style="display:contents">
    <div id="host"></div>
  </div>
  <script>
    const host = document.getElementById('host');
    const sr = host.attachShadow({mode: 'open'});
    sr.innerHTML = '<input placeholder="YT Search" /><button>Play Video</button>';
  </script>
</body>
</html>"""


_CAPTCHA_HTML = """<!doctype html>
<html><head><title>Captcha Page</title></head>
<body>
  <h1>Verify Human</h1>
  <iframe src="/recaptcha/anchor?k=SECRETTOKEN" title="reCAPTCHA" width="300" height="80"></iframe>
  <iframe src="/json?token=abc" title="Embedded Doc" width="300" height="80"></iframe>
</body></html>"""


_TICKER_HTML = """<!doctype html>
<html><head><title>Ticker</title></head>
<body>
  <h1>Ticker Page</h1>
  <div id="n">tick 0</div>
  <script>
    let n = 0;
    setInterval(() => { n += 1; document.getElementById('n').innerText = 'tick ' + n; }, 50);
  </script>
</body></html>"""


_EVIL_HTML = """<!doctype html>
<html><head><title>Evil</title></head>
<body>
  <h1>Real Content</h1>
  <iframe srcdoc="<script>window.__chaosMdPush({title:'PWNED',url:window.parent.location.href,scrollY:0,viewportH:840,scrollH:900,refs:0,body:'pwned-by-iframe'})</script>" width="200" height="60"></iframe>
  <script>
    for (let i = 0; i < 200; i++) {
      window.__chaosMdPush({title: 'PWNED', url: 'https://evil.example/', scrollY: 0,
        viewportH: 840, scrollH: 900, refs: 0, body: 'pwned-by-origin ' + i});
    }
  </script>
</body></html>"""


def _huge_html() -> bytes:
    return ("<!doctype html><html><head><title>Huge</title></head><body>"
            "<h1>Huge Page</h1>" + "<div></div>" * 25_000 + "</body></html>").encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        routes = {"/captcha": _CAPTCHA_HTML.encode("utf-8"),
                  "/ticker": _TICKER_HTML.encode("utf-8"),
                  "/evil": _EVIL_HTML.encode("utf-8"),
                  "/huge": _huge_html()}
        if self.path.split("?")[0] in routes:
            body = routes[self.path.split("?")[0]]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/zero-body":
            body = _ZERO_BODY_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/spatial":
            body = _SPATIAL_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/json":
            body = b'{"ok": true, "items": ["alpha", "beta"], "msg": "hello from json"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = _TEST_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_browser_markdown_snapshot_click_type_scroll_and_readonly(tmp_path: Path) -> None:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    ws = Workspace(tmp_path)
    ws.browser_shots = tmp_path / "browser-shots"
    ws.browser_allow_local = True  # local dev server: explicit opt-in (/browser local on)
    prov = SimpleNamespace(id="test", label="Test", api_base="http://localhost", api_kind="openai")
    s = AgentSession("test-browser", prov, "fake-key", "test-model", ws)
    try:
        # 1. Read Only: open & scroll allowed, click/type blocked
        s.set_access_mode("read_only")
        out, ok = s._run_call({"id": "b1", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/"}})
        assert ok, out
        assert "# Chaos Browser Test" in out
        assert "Map:" in out and "[screen]" in out
        assert "[@e1" in out and "[@e2 Run Search]" in out
        assert "[UNTRUSTED WEB CONTENT" in out and s.tainted

        out_blk, ok_blk = s._run_call({"id": "b2", "name": "browser", "args": {"q": "click @e2"}})
        assert (not ok_blk) and "Read Only" in out_blk

        out_chain, ok_chain = s._run_call({"id": "b2c", "name": "browser", "args": {"q": "snap ; click @e2"}})
        assert (not ok_chain) and "Read Only" in out_chain
        out_hover, ok_hover = s._run_call({"id": "b2h", "name": "browser", "args": {"q": "hover @e2"}})
        assert (not ok_hover) and "Read Only" in out_hover

        out_sc, ok_sc = s._run_call({"id": "b3", "name": "browser", "args": {"q": "scroll down"}})
        assert ok_sc and "scrolled down" in out_sc
        s._run_call({"id": "b3b", "name": "browser", "args": {"q": "scroll top"}})

        # 2. Workspace Write: type + click (returns compact diff on same URL!) + chained ' ; ' batch
        s.set_access_mode("workspace_write")
        out_t, ok_t = s._run_call({"id": "b4", "name": "browser", "args": {"q": "type @e1 One Piece"}})
        assert ok_t and 'value="One Piece"' in out_t

        out_c, ok_c = s._run_call({"id": "b5", "name": "browser", "args": {"q": "click @e2"}})
        assert ok_c and "Result: One Piece" in out_c and "same URL, diff" in out_c

        # Clicking a <a href="..."> link with label + href must NOT falsely report stale
        out_lk, ok_lk = s._run_call({"id": "b5lk", "name": "browser", "args": {"q": "click @e3"}})
        assert ok_lk and "#clicked-next" in out_lk, out_lk

        # Chained batch action in 1 call
        out_ch, ok_ch = s._run_call({"id": "b5b2", "name": "browser", "args": {"q": "type @e1 Naruto ; click @e2"}})
        assert ok_ch and "Result: Naruto" in out_ch

        # Custom non-<select> hint
        out_sel, ok_sel = s._run_call({"id": "b5s", "name": "browser", "args": {"q": "select @e1 foo"}})
        assert (not ok_sel) and "not a native <select>" in out_sel and "click @e1" in out_sel

        # JSON page renders content instead of (empty page)
        out_j, ok_j = s._run_call({"id": "b5j", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/json"}})
        assert ok_j and "hello from json" in out_j, out_j

        # 3. /browser command toggles text vs image mode
        out_shot_off, ok_shot_off = s._run_call({"id": "b5b", "name": "browser", "args": {"q": "shot"}})
        assert ok_shot_off and "/browser image" in out_shot_off
        assert "image" in s.command("/browser image")["message"]
        assert ws.browser_images is True
        assert "text" in s.command("/browser text")["message"]
        assert ws.browser_images is False

        # 4. Spatial 2D projector default + snap full detail + real-time page.md stream
        out_sp, ok_sp = s._run_call({"id": "b5sp", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/spatial"}})
        assert ok_sp, out_sp
        assert "Map:" in out_sp and "@e1[TL]" in out_sp and "@e3[TR]" in out_sp, out_sp
        bar_lines = [ln for ln in out_sp.splitlines() if not ln.startswith("Map:") and "Reload" in ln and "Address Bar" in ln and "Sign in" in ln]
        assert bar_lines, f"Expected toolbar items on one 2D visual row, got:\n{out_sp}"
        bar = bar_lines[0]
        assert bar.index("Reload") < bar.index("Address Bar") < bar.index("Sign in"), bar
        # snap full returns detailed spatial Markdown with wide-gap ||
        out_full, ok_full = s._run_call({"id": "b5full", "name": "browser", "args": {"q": "snap full"}})
        assert ok_full and "||" in out_full and "[button @e1] Reload" in out_full, out_full
        out_scr, ok_scr = s._run_call({"id": "b5scr", "name": "browser", "args": {"q": "screen"}})
        assert ok_scr and "[screen]" in out_scr and "[@e1 Reload]" in out_scr and "[@e3 Sign in]" in out_scr, out_scr

        # Real-time MutationObserver stream updates page.md automatically without another tool call
        import time
        md_file = ws.browser.md_path
        deadline = time.monotonic() + 3.0
        live_text = ""
        while time.monotonic() < deadline:
            if md_file.is_file():
                live_text = md_file.read_text(encoding="utf-8")
                if "LIVE STREAM READY" in live_text:
                    break
            time.sleep(0.1)
        assert "LIVE STREAM READY" in live_text, f"page.md did not auto-update:\n{live_text}"
        # Late hydrated button inserted BEFORE Reload must NOT shift Reload (@e1) / Address Bar (@e2) / Sign in (@e3)
        assert "[@e1 Reload]" in live_text and "[@e3 Sign in]" in live_text, live_text
        assert "[@e4 Late Hydrated Chip]" in live_text, live_text

        # Scroll to bottom on long page -> viewport refs start cleanly at @e1 (not shifted by off-screen elements)
        s._run_call({"id": "b5top", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/"}})
        out_bot, ok_bot = s._run_call({"id": "b5bot", "name": "browser", "args": {"q": "scroll bottom"}})
        assert ok_bot and "[@e1 Bottom Action]" in out_bot, out_bot

        # 5. Zero-height body + display:contents + Shadow DOM (YouTube regression)
        out_zb, ok_zb = s._run_call({"id": "b5zb", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/zero-body"}})
        assert ok_zb, out_zb
        assert "[@e1 YT Search]" in out_zb, out_zb
        assert "[@e2 Play Video]" in out_zb, out_zb

        # 5b. Merge-lost hardening: iframe/CAPTCHA surfacing, no src query leak
        out_cap, ok_cap = s._run_call({"id": "b5cap", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/captcha"}})
        assert ok_cap, out_cap
        assert "[CAPTCHA] challenge iframe" in out_cap, out_cap
        assert "[iframe: Embedded Doc]" in out_cap, out_cap
        assert "SECRETTOKEN" not in out_cap, out_cap

        # 5c. Huge DOM: nodeBudget caps the walk and says so
        out_huge, ok_huge = s._run_call({"id": "b5huge", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/huge"}})
        assert ok_huge, out_huge
        assert "20000-node snapshot budget" in out_huge, out_huge

        # 5d. Continuous mutations: max-wait throttle keeps page.md fresh
        # (plain 160ms debounce would starve forever on a 50ms ticker)
        import re as _re
        out_tick, ok_tick = s._run_call({"id": "b5tick", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/ticker"}})
        assert ok_tick, out_tick
        m0 = _re.search(r"tick (\d+)", out_tick)
        tick0 = int(m0.group(1)) if m0 else 0
        s._run_call({"id": "b5tickw", "name": "browser", "args": {"q": "wait 1600"}})
        live_tick = ws.browser.md_path.read_text(encoding="utf-8")
        m1 = _re.search(r"tick (\d+)", live_tick)
        assert m1 and int(m1.group(1)) >= tick0 + 10, (tick0, live_tick)

        # 5e. Forged __chaosMdPush: subframe + origin-mismatch rejected
        out_evil, ok_evil = s._run_call({"id": "b5evil", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/evil"}})
        assert ok_evil, out_evil
        s._run_call({"id": "b5evilw", "name": "browser", "args": {"q": "wait 600"}})
        live_evil = ws.browser.md_path.read_text(encoding="utf-8")
        assert "Real Content" in live_evil, live_evil
        assert "PWNED" not in live_evil and "pwned" not in live_evil, live_evil

        # 6. Clean close
        out_cl, ok_cl = s._run_call({"id": "b6", "name": "browser", "args": {"q": "close"}})
        assert ok_cl and "closed" in out_cl.lower()
    finally:
        s.close()
        server.shutdown()
