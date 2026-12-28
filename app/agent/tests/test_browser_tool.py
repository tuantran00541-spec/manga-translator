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
</body>
</html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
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

        # 4. Clean close
        out_cl, ok_cl = s._run_call({"id": "b6", "name": "browser", "args": {"q": "close"}})
        assert ok_cl and "closed" in out_cl.lower()
    finally:
        s.close()
        server.shutdown()
