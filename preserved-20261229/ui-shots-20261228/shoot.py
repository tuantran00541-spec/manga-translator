#!/usr/bin/env python3
"""Minimal CDP client (stdlib only) to screenshot the real app in Chromium."""
import base64, hashlib, json, os, socket, struct, subprocess, sys, time, urllib.request
from pathlib import Path

OUT = Path.home() / "workspace/ui-shots-20261228"
CHROME = str(OUT / "browsers/chromium-1134/chrome-linux/chrome")
PORT = 9333
BASE = "http://127.0.0.1:8231/"

chrome = subprocess.Popen(
    [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu",
     f"--remote-debugging-port={PORT}", "--window-size=1440,900",
     f"--user-data-dir={OUT}/chrome-profile", "about:blank"],
    stdout=open(OUT / "chrome.log", "w"), stderr=subprocess.STDOUT)

def http_json(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
        return json.load(r)

for _ in range(50):
    try:
        targets = http_json("/json/list")
        break
    except Exception:
        time.sleep(0.3)
ws_url = [t for t in targets if t["type"] == "page"][0]["webSocketDebuggerUrl"]
host_port = ws_url.split("/")[2]
path = "/" + "/".join(ws_url.split("/")[3:])
host, port = host_port.split(":")
sock = socket.create_connection((host, int(port)), timeout=10)
key = base64.b64encode(os.urandom(16)).decode()
sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host_port}\r\nUpgrade: websocket\r\n"
              f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
buf = b""
while b"\r\n\r\n" not in buf:
    buf += sock.recv(4096)
assert b"101" in buf.split(b"\r\n")[0], buf[:200]
leftover = buf.split(b"\r\n\r\n", 1)[1]

def send_frame(payload: bytes):
    mask = os.urandom(4)
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126); header += struct.pack(">H", n)
    else:
        header.append(0x80 | 127); header += struct.pack(">Q", n)
    header += mask
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)

recv_buf = bytearray(leftover)
def recv_exact(n):
    while len(recv_buf) < n:
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("ws closed")
        recv_buf.extend(chunk)
    out = bytes(recv_buf[:n]); del recv_buf[:n]
    return out

def recv_msg():
    payload = b""
    while True:
        b1, b2 = recv_exact(2)
        fin, opcode = b1 & 0x80, b1 & 0x0F
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", recv_exact(8))[0]
        data = recv_exact(n)
        if opcode == 9:  # ping -> pong
            continue
        payload += data
        if fin:
            return payload

_id = 0
def call(method, **params):
    global _id
    _id += 1
    send_frame(json.dumps({"id": _id, "method": method, "params": params}).encode())
    while True:
        msg = json.loads(recv_msg())
        if msg.get("id") == _id:
            if "error" in msg:
                raise RuntimeError(f"{method}: {msg['error']}")
            return msg.get("result", {})

def ev(expr):
    r = call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
    if "exceptionDetails" in r:
        raise RuntimeError(str(r["exceptionDetails"])[:500])
    return r.get("result", {}).get("value")

def shot(name):
    r = call("Page.captureScreenshot", format="png")
    p = OUT / name
    p.write_bytes(base64.b64decode(r["data"]))
    print(name, p.stat().st_size)

call("Page.enable"); call("Runtime.enable")
call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
call("Page.navigate", url=BASE)
time.sleep(4)
print("title:", ev("document.title"), "| lang:", ev("localStorage.getItem('manga_ui_lang')"))

VIEWS = [("home", None), ("import", "import"), ("project", "project"),
         ("chaos", "agent"), ("settings", "settings")]

def goto(view):
    if view is None:
        ev("document.querySelector('[data-route=\"home\"]').click()")
    elif view == "settings":
        ev("document.getElementById('settings-toggle').click()")
    else:
        ev(f"document.querySelector('[data-route=\"{view}\"]').click()")
    time.sleep(1.6)

for lang in ("vi", "en"):
    ev(f"document.querySelector('#lang-toggle [data-lang=\"{lang}\"]')?.click()")
    time.sleep(0.8)
    print("lang now:", ev("localStorage.getItem('manga_ui_lang')"))
    for name, route in VIEWS:
        goto(route)
        shot(f"{lang}-{name}.png")
        if route == "settings":
            ev("document.getElementById('settings-close')?.click()")
            time.sleep(0.6)

# DOM overflow / leftover-Vietnamese scan on EN
ev("document.querySelector('#lang-toggle [data-lang=\"en\"]')?.click()")
time.sleep(0.8)
for name, route in VIEWS:
    goto(route)
    info = ev("""(() => {
      const de = document.documentElement;
      const overflow = de.scrollWidth > de.clientWidth + 1;
      const txt = document.body.innerText || '';
      const vi = (txt.match(/[àáâãèéêìíòóôõùúýăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/gi) || []).length;
      return {overflow, scrollW: de.scrollWidth, clientW: de.clientWidth, viChars: vi};
    })()""")
    print("EN", name, info)
    if route == "settings":
        ev("document.getElementById('settings-close')?.click()"); time.sleep(0.5)

chrome.terminate()
print("DONE")
