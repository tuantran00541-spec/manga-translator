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


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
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
        assert "[input @e1 text]" in out
        assert "[button @e2] Run Search" in out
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

        # 4. Spatial 2D layout (CSS order respected on same row) + real-time page.md stream
        out_sp, ok_sp = s._run_call({"id": "b5sp", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/spatial"}})
        assert ok_sp, out_sp
        bar_lines = [ln for ln in out_sp.splitlines() if "Reload" in ln and "Address Bar" in ln and "Sign in" in ln]
        assert bar_lines, f"Expected toolbar items on one visual row, got:\n{out_sp}"
        bar = bar_lines[0]
        assert bar.index("Reload") < bar.index("Address Bar") < bar.index("Sign in"), bar
        assert "||" in bar, f"Expected wide gap marker before right-aligned Sign in: {bar}"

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
        assert "[button @e1] Reload" in live_text and "[button @e3] Sign in" in live_text, live_text
        assert "[button @e4] Late Hydrated Chip" in live_text, live_text

        # Scroll to bottom on long page -> viewport refs start cleanly at @e1 (not shifted by off-screen elements)
        s._run_call({"id": "b5top", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/"}})
        out_bot, ok_bot = s._run_call({"id": "b5bot", "name": "browser", "args": {"q": "scroll bottom"}})
        assert ok_bot and "[button @e1] Bottom Action" in out_bot, out_bot

        # 5. Zero-height body + display:contents + Shadow DOM (YouTube regression)
        out_zb, ok_zb = s._run_call({"id": "b5zb", "name": "browser", "args": {"q": f"open http://127.0.0.1:{port}/zero-body"}})
        assert ok_zb, out_zb
        assert "[input @e1 text] YT Search" in out_zb, out_zb
        assert "[button @e2] Play Video" in out_zb, out_zb

        # 6. Clean close
        out_cl, ok_cl = s._run_call({"id": "b6", "name": "browser", "args": {"q": "close"}})
        assert ok_cl and "closed" in out_cl.lower()
    finally:
        s.close()
        server.shutdown()
