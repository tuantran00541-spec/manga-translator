from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse


_SNAPSHOT_JS = r"""
(fullMode) => {
  const INTERACTIVE = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="tab"],[role="checkbox"],[role="radio"],[role="menuitem"],[role="option"],[role="textbox"],[role="combobox"],[role="switch"],[contenteditable="true"],[onclick],[tabindex="0"]';
  const clearRefs = (root) => {
    if (!root) return;
    for (const el of root.querySelectorAll('[data-chaos-ref]')) el.removeAttribute('data-chaos-ref');
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) clearRefs(el.shadowRoot);
    }
  };
  clearRefs(document);

  const vh = window.innerHeight || 840;
  const isVisible = (el) => {
    if (!el || el.nodeType !== 1) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0.5 && r.height > 0.5;
  };
  const inWindow = (el) => {
    if (fullMode) return true;
    const r = el.getBoundingClientRect();
    return r.bottom >= -150 && r.top <= vh + 450;
  };

  const clean = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const lines = [];
  const maxLines = fullMode ? 260 : 120;
  let refIdx = 0;
  const seenText = new Set();

  const labelFor = (el) => {
    const aria = clean(el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder'));
    if (aria) return aria;
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl) {
        const t = clean(lbl.innerText);
        if (t) return t;
      }
    }
    const parentLabel = el.closest('label');
    if (parentLabel) {
      const t = clean(parentLabel.innerText);
      if (t) return t;
    }
    return clean(el.innerText || el.value || el.name || '');
  };

  const describeInteractive = (el, ref) => {
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const lbl = labelFor(el).slice(0, 100);
    if (tag === 'a') {
      const href = el.getAttribute('href') || '';
      const shortHref = href.length > 72 ? href.slice(0, 69) + '…' : href;
      return `- [link @${ref}] ${lbl || shortHref || '(link)'}${shortHref && lbl ? ` (${shortHref})` : ''}`;
    }
    if (tag === 'button' || role === 'button' || (tag === 'input' && ['submit', 'button', 'reset'].includes(type))) {
      const dis = el.disabled ? ' disabled' : '';
      return `- [button @${ref}${dis}] ${lbl || '(button)'}`;
    }
    if (tag === 'input' && ['checkbox', 'radio'].includes(type)) {
      const st = el.checked ? 'checked' : 'unchecked';
      return `- [${type} @${ref} ${st}] ${lbl || el.name || '(option)'}`;
    }
    if (tag === 'input' || tag === 'textarea' || el.getAttribute('contenteditable') === 'true') {
      const kind = tag === 'textarea' ? 'textarea' : (type || 'text');
      const val = type === 'password' ? (el.value ? '***' : '') : clean(el.value || '').slice(0, 60);
      return `- [input @${ref} ${kind}] ${lbl || el.name || '(input)'}${val ? ` (value="${val}")` : ''}`;
    }
    if (tag === 'select') {
      const opts = Array.from(el.options || []).slice(0, 12).map(o => (o.selected ? clean(o.text) + '*' : clean(o.text)));
      return `- [select @${ref}] ${lbl || el.name || '(select)'}: [${opts.join(', ')}]`;
    }
    return `- [${role || tag} @${ref}] ${lbl || '(element)'}`;
  };

  const walk = (node) => {
    if (!node || lines.length >= maxLines) return;
    if (node.nodeType !== 1) return;
    const tag = node.tagName.toLowerCase();
    if (['script', 'style', 'noscript', 'svg', 'template', 'head'].includes(tag)) return;
    if (!isVisible(node)) return;

    if (tag === 'img') {
      if (!inWindow(node)) return;
      const alt = clean(node.getAttribute('alt') || '');
      lines.push(alt ? `[image: ${alt.slice(0, 80)}]` : '[this is image you can skip]');
      return;
    }

    if (node.matches && node.matches(INTERACTIVE)) {
      refIdx += 1;
      const ref = `e${refIdx}`;
      node.setAttribute('data-chaos-ref', ref);
      if (inWindow(node)) lines.push(describeInteractive(node, ref));
      return;
    }

    if (/^h[1-6]$/.test(tag)) {
      if (!inWindow(node)) return;
      const txt = clean(node.innerText).slice(0, 140);
      if (txt && !seenText.has(txt)) {
        seenText.add(txt);
        const hashes = '#'.repeat(Math.min(4, parseInt(tag[1], 10) + 1));
        lines.push(`\n${hashes} ${txt}`);
      }
      return;
    }

    if (tag === 'pre') {
      if (!inWindow(node)) return;
      const rawPre = String(node.innerText || '').trim();
      if (rawPre) {
        lines.push('```\n' + rawPre.slice(0, 4000) + (rawPre.length > 4000 ? '\n…' : '') + '\n```');
      }
      return;
    }

    const hasInteractiveChild = node.querySelector && node.querySelector(INTERACTIVE);
    if (!hasInteractiveChild && ['p', 'li', 'td', 'th', 'blockquote', 'figcaption', 'label', 'span', 'div'].includes(tag)) {
      if (!inWindow(node)) return;
      const directText = clean(node.innerText);
      if (directText && directText.length >= 2 && directText.length <= 320 && !seenText.has(directText)) {
        seenText.add(directText);
        lines.push(directText);
      }
      return;
    }

    if (node.shadowRoot) {
      for (const child of node.shadowRoot.children || []) {
        walk(child);
        if (lines.length >= maxLines) break;
      }
    }
    for (const child of node.children || []) {
      walk(child);
      if (lines.length >= maxLines) break;
    }
  };

  if (document.body) walk(document.body);
  if (!lines.length && document.body) {
    const fallback = String(document.body.innerText || '').trim();
    if (fallback) lines.push(fallback.slice(0, 6000) + (fallback.length > 6000 ? '\n…' : ''));
  }

  return {
    title: clean(document.title || '(untitled)'),
    url: location.href,
    scrollY: Math.round(window.scrollY || 0),
    viewportH: Math.round(window.innerHeight || 0),
    scrollH: Math.round((document.documentElement && document.documentElement.scrollHeight) || 0),
    refs: refIdx,
    body: lines.join('\n'),
  };
}
"""


_CURSOR_JS = r"""
({x, y, label}) => {
  let cur = document.getElementById('__chaos_ai_cursor__');
  if (!cur) {
    cur = document.createElement('div');
    cur.id = '__chaos_ai_cursor__';
    cur.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;pointer-events:none;transition:transform 260ms cubic-bezier(.22,1,.36,1);transform:translate(-100px,-100px);';
    cur.innerHTML = '<svg width="24" height="24" viewBox="0 0 24 24" style="filter:drop-shadow(0 2px 4px rgba(0,0,0,.45))"><path d="M4 3l7.2 17.5 2.4-6.3 6.4-2.4L4 3z" fill="#38bdf8" stroke="#0f172a" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(cur);
  }
  cur.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  const ring = document.createElement('div');
  ring.style.cssText = `position:fixed;left:${Math.round(x - 14)}px;top:${Math.round(y - 14)}px;width:28px;height:28px;border-radius:999px;border:2.5px solid #38bdf8;background:rgba(56,189,248,.18);z-index:2147483646;pointer-events:none;transition:transform 380ms ease,opacity 380ms ease;transform:scale(.6);opacity:1;`;
  document.documentElement.appendChild(ring);
  requestAnimationFrame(() => { ring.style.transform = 'scale(1.65)'; ring.style.opacity = '0'; });
  setTimeout(() => ring.remove(), 420);
}
"""


def _validate_url(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("URL is empty")
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (only http/https allowed)")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Invalid URL: {url!r}")
    # Block cloud metadata endpoints (169.254.169.254, etc.) while allowing localhost for local dev
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            raise ValueError(f"Blocked address: {host}")
    except ValueError as exc:
        if "Blocked address" in str(exc):
            raise
    return raw


class BrowserSession:
    """Thread-safe lazy Playwright controller that renders pages as @e1-tagged Markdown."""

    def __init__(self, shots_dir: Path | None = None, profile_dir: Path | None = None, headed_default: bool = False):
        self._shots_dir = shots_dir
        self._profile_dir = profile_dir
        self._headed_default = headed_default
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._headed = headed_default
        self._page = None
        self._context = None

    def _ensure_worker(self, headed: bool | None = None) -> None:
        with self._lock:
            if self._closed:
                self._closed = False
            if self._thread is not None and self._thread.is_alive():
                return
            self._headed = self._headed_default if headed is None else bool(headed)
            self._thread = threading.Thread(target=self._worker_loop, name="chaos-browser", daemon=True)
            self._thread.start()

    def _call(self, op: str, *args, headed: bool | None = None, timeout: float = 45.0) -> Any:
        self._ensure_worker(headed=headed)
        res_q: queue.Queue = queue.Queue(maxsize=1)
        self._q.put((op, args, res_q))
        try:
            ok, payload = res_q.get(timeout=timeout)
        except queue.Empty as exc:
            raise RuntimeError(f"Browser operation {op!r} timed out after {int(timeout)}s") from exc
        if not ok:
            raise RuntimeError(str(payload))
        return payload

    def _launch_context(self, pw):
        headless = not self._headed
        common_args = ["--disable-blink-features=AutomationControlled"]
        if self._profile_dir is not None:
            self._profile_dir.mkdir(parents=True, exist_ok=True)
            for channel in ("chrome", "msedge", None):
                try:
                    kw: dict[str, Any] = {
                        "headless": headless,
                        "viewport": {"width": 1280, "height": 840},
                        "args": common_args,
                        "ignore_default_args": ["--enable-automation"],
                    }
                    if channel:
                        kw["channel"] = channel
                    ctx = pw.chromium.launch_persistent_context(str(self._profile_dir), **kw)
                    return None, ctx
                except Exception:
                    continue
        for channel in ("chrome", "msedge", None):
            try:
                kw = {"headless": headless, "args": common_args, "ignore_default_args": ["--enable-automation"]}
                if channel:
                    kw["channel"] = channel
                br = pw.chromium.launch(**kw)
                ctx = br.new_context(viewport={"width": 1280, "height": 840})
                return br, ctx
            except Exception:
                continue
        raise RuntimeError("Could not launch Chrome/Edge/Chromium via Playwright.")

    def _worker_loop(self) -> None:
        from playwright.sync_api import sync_playwright

        pw = browser = context = None
        try:
            pw = sync_playwright().start()
            browser, context = self._launch_context(pw)
            self._context = context
            page = context.pages[0] if context.pages else context.new_page()
            page.set_default_timeout(15_000)
            self._page = page

            def _on_page(new_page):
                new_page.set_default_timeout(15_000)
                self._page = new_page

            context.on("page", _on_page)

            while True:
                op, args, res_q = self._q.get()
                if op == "__close__":
                    res_q.put((True, "Browser closed."))
                    break
                try:
                    if self._page is None or self._page.is_closed():
                        self._page = context.pages[-1] if context.pages else context.new_page()
                    out = self._dispatch(self._page, op, args)
                    res_q.put((True, out))
                except Exception as exc:
                    res_q.put((False, f"{type(exc).__name__}: {exc}"))
        except Exception as exc:
            while not self._q.empty():
                try:
                    _, _, rq = self._q.get_nowait()
                    rq.put((False, f"Browser startup failed: {exc}"))
                except queue.Empty:
                    break
        finally:
            self._page = None
            self._context = None
            for obj in (context, browser, pw):
                try:
                    if obj is not None:
                        obj.close() if hasattr(obj, "close") else obj.stop()
                except Exception:
                    pass

    def _snapshot(self, page, note: str = "", *, full: bool = False) -> str:
        data = page.evaluate(_SNAPSHOT_JS, bool(full))
        title = data.get("title") or "(untitled)"
        url = data.get("url") or ""
        sy, vh, sh = int(data.get("scrollY") or 0), int(data.get("viewportH") or 0), int(data.get("scrollH") or 0)
        pct = min(100, round((sy + vh) / max(1, sh) * 100)) if sh > 0 else 100
        refs = int(data.get("refs") or 0)
        head = [f"# {title}", f"URL: {url}", f"Viewport: y={sy}/{sh}px ({pct}%) · {refs} interactive refs (@e1..@e{refs})" + (" [full]" if full else " [viewport; use 'scroll down' or 'snap full']")]
        if note:
            head.append(f"Action: {note}")
        body = str(data.get("body") or "").strip() or "(empty page)"
        cap = 16_000 if full else 6_000
        out = "\n".join(head) + "\n\n" + body
        if len(out) > cap:
            out = out[:cap] + "\n… [truncated; use 'scroll down' or 'snap full']"
        return out

    @staticmethod
    def _norm_ref(raw: str) -> str:
        ref = str(raw or "").strip().lstrip("@")
        if not re.fullmatch(r"e\d+", ref):
            raise ValueError(f"Invalid element ref {raw!r}; use @e1, @e2, ... from the snapshot")
        return ref

    def _show_cursor(self, page, loc, label: str = "") -> None:
        if not self._headed:
            return
        try:
            box = loc.bounding_box(timeout=2_000)
            if box:
                page.evaluate(_CURSOR_JS, {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2, "label": label})
                page.wait_for_timeout(220)
        except Exception:
            pass

    def _dispatch(self, page, op: str, args: tuple) -> Any:
        if op == "open":
            url = _validate_url(args[0])
            page.goto(url, wait_until="domcontentloaded", timeout=25_000)
            try:
                page.wait_for_load_state("networkidle", timeout=2_500)
            except Exception:
                pass
            page.wait_for_timeout(300)
            return self._snapshot(page, f"opened {url}")

        if op == "snap":
            return self._snapshot(page, full=bool(args and args[0] == "full"))

        if op == "click":
            ref = self._norm_ref(args[0])
            loc = page.locator(f'[data-chaos-ref="{ref}"]').first
            if loc.count() == 0:
                raise RuntimeError(f"Element @{ref} not found; run 'snap' to refresh refs")
            loc.scroll_into_view_if_needed(timeout=5_000)
            self._show_cursor(page, loc, f"click @{ref}")
            loc.click(timeout=10_000)
            page = self._page or page
            try:
                page.wait_for_load_state("domcontentloaded", timeout=4_000)
            except Exception:
                pass
            page.wait_for_timeout(450)
            return self._snapshot(page, f"clicked @{ref}")

        if op == "hover":
            ref = self._norm_ref(args[0])
            loc = page.locator(f'[data-chaos-ref="{ref}"]').first
            if loc.count() == 0:
                raise RuntimeError(f"Element @{ref} not found; run 'snap' to refresh refs")
            loc.scroll_into_view_if_needed(timeout=5_000)
            self._show_cursor(page, loc, f"hover @{ref}")
            loc.hover(timeout=8_000)
            page.wait_for_timeout(350)
            return self._snapshot(page, f"hovered @{ref}")

        if op == "type":
            ref, text, press_enter = self._norm_ref(args[0]), str(args[1]), bool(args[2])
            loc = page.locator(f'[data-chaos-ref="{ref}"]').first
            if loc.count() == 0:
                raise RuntimeError(f"Element @{ref} not found; run 'snap' to refresh refs")
            loc.scroll_into_view_if_needed(timeout=5_000)
            self._show_cursor(page, loc, f"type @{ref}")
            loc.fill(text, timeout=10_000)
            if press_enter:
                loc.press("Enter")
                page = self._page or page
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5_000)
                except Exception:
                    pass
                page.wait_for_timeout(450)
            return self._snapshot(page, f"typed into @{ref}" + (" + Enter" if press_enter else ""))

        if op == "tabs":
            pages = [p for p in (self._context.pages if self._context else [page]) if not p.is_closed()]
            rows = [f"{'* ' if p is page else '  '}[{i}] {p.title() or '(untitled)'} — {p.url}" for i, p in enumerate(pages, 1)]
            return "Open tabs:\n" + "\n".join(rows)

        if op == "tab":
            idx = int(args[0]) - 1
            pages = [p for p in (self._context.pages if self._context else [page]) if not p.is_closed()]
            if idx < 0 or idx >= len(pages):
                raise ValueError(f"Tab {idx + 1} out of range (1..{len(pages)})")
            self._page = pages[idx]
            self._page.bring_to_front()
            self._page.wait_for_timeout(200)
            return self._snapshot(self._page, f"switched to tab {idx + 1}")

        if op == "wait":
            ms = max(100, min(15_000, int(args[0])))
            page.wait_for_timeout(ms)
            return self._snapshot(page, f"waited {ms}ms")

        if op == "select":
            ref, value = self._norm_ref(args[0]), str(args[1])
            loc = page.locator(f'[data-chaos-ref="{ref}"]').first
            if loc.count() == 0:
                raise RuntimeError(f"Element @{ref} not found; run 'snap' to refresh refs")
            tag = str(loc.evaluate("el => el.tagName.toLowerCase()") or "")
            if tag != "select":
                raise RuntimeError(
                    f"Element @{ref} is <{tag}>, not a native <select>. "
                    f"For custom comboboxes/dropdowns, run 'click @{ref}' to open it, then 'click' the option ref."
                )
            try:
                loc.select_option(label=value, timeout=5_000)
            except Exception:
                loc.select_option(value=value, timeout=5_000)
            page.wait_for_timeout(250)
            return self._snapshot(page, f"selected {value!r} in @{ref}")

        if op == "press":
            key = str(args[0]).strip()
            page.keyboard.press(key)
            page.wait_for_timeout(350)
            return self._snapshot(page, f"pressed {key}")

        if op == "scroll":
            target = str(args[0] or "down").strip().lower()
            if target.startswith("@") or re.fullmatch(r"e\d+", target):
                ref = self._norm_ref(target)
                loc = page.locator(f'[data-chaos-ref="{ref}"]').first
                if loc.count() > 0:
                    loc.scroll_into_view_if_needed(timeout=5_000)
            elif target == "up":
                page.evaluate("window.scrollBy(0, -Math.round(window.innerHeight * 0.8))")
            elif target == "top":
                page.evaluate("window.scrollTo(0, 0)")
            elif target == "bottom":
                page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
            else:
                page.evaluate("window.scrollBy(0, Math.round(window.innerHeight * 0.8))")
            page.wait_for_timeout(300)
            return self._snapshot(page, f"scrolled {target}")

        if op == "back":
            page.go_back(wait_until="domcontentloaded", timeout=15_000)
            page.wait_for_timeout(350)
            return self._snapshot(page, "back")

        if op == "forward":
            page.go_forward(wait_until="domcontentloaded", timeout=15_000)
            page.wait_for_timeout(350)
            return self._snapshot(page, "forward")

        if op == "reload":
            page.reload(wait_until="domcontentloaded", timeout=20_000)
            page.wait_for_timeout(350)
            return self._snapshot(page, "reloaded")

        if op == "shot":
            folder = self._shots_dir or (Path.home() / ".manga-agent" / "browser-shots")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"shot-{int(time.time() * 1000)}.png"
            page.screenshot(path=str(path), full_page=False)
            return {"path": str(path), "url": page.url, "title": page.title()}

        raise ValueError(f"Unknown browser command: {op!r}")

    def run(self, q: str) -> str | dict:
        raw = str(q or "").strip()
        if not raw:
            return self._call("snap")
        tokens = raw.split()
        cmd = tokens[0].lower()
        rest = raw[len(tokens[0]):].strip()

        if cmd in ("close", "quit", "stop"):
            self.close()
            return "Browser closed."
        if cmd.startswith(("http://", "https://")):
            flags = [t.lower() for t in tokens[1:]]
            headed = True if "visible" in flags else (False if "headless" in flags else None)
            return self._call("open", tokens[0], headed=headed)
        if cmd in ("open", "goto", "go"):
            if not rest:
                raise ValueError("open needs a URL, e.g. 'open https://example.com'")
            parts = rest.split()
            flags = [t.lower() for t in parts[1:]]
            headed = True if "visible" in flags else (False if "headless" in flags else None)
            return self._call("open", parts[0], headed=headed)
        if cmd in ("snap", "snapshot", "read"):
            return self._call("snap", "full" if rest.lower() == "full" else "")
        if cmd in ("click", "tap"):
            if not rest:
                raise ValueError("click needs an element ref, e.g. 'click @e3'")
            return self._call("click", rest.split()[0])
        if cmd == "hover":
            if not rest:
                raise ValueError("hover needs an element ref, e.g. 'hover @e3'")
            return self._call("hover", rest.split()[0])
        if cmd == "tabs":
            return self._call("tabs")
        if cmd == "tab":
            if not rest:
                raise ValueError("tab needs a 1-based tab number, e.g. 'tab 2'")
            return self._call("tab", rest.split()[0])
        if cmd == "wait":
            return self._call("wait", rest.split()[0] if rest else "1000")
        if cmd in ("type", "fill", "input"):
            parts = rest.split(None, 1)
            if len(parts) < 2:
                raise ValueError("type needs ref and text, e.g. 'type @e1 hello --enter'")
            ref, text = parts[0], parts[1]
            enter = False
            if text.endswith(" --enter"):
                enter = True
                text = text[:-8]
            elif text.endswith(" --submit"):
                enter = True
                text = text[:-9]
            return self._call("type", ref, text, enter)
        if cmd == "select":
            parts = rest.split(None, 1)
            if len(parts) < 2:
                raise ValueError("select needs ref and option, e.g. 'select @e4 Vietnamese'")
            return self._call("select", parts[0], parts[1])
        if cmd == "press":
            if not rest:
                raise ValueError("press needs a key name, e.g. 'press Enter'")
            return self._call("press", rest.split()[0])
        if cmd == "scroll":
            return self._call("scroll", rest.split()[0] if rest else "down")
        if cmd in ("back", "forward", "reload", "shot"):
            return self._call(cmd)
        raise ValueError(
            f"Unknown browser command {cmd!r}. Use: open <url> [visible], click @eN, "
            "type @eN <text> [--enter], select @eN <opt>, scroll down|up|top|bottom|@eN, "
            "press <Key>, back, forward, reload, snap, shot, close."
        )

    def close(self) -> None:
        with self._lock:
            t = self._thread
            self._thread = None
            self._closed = True
        if t is not None and t.is_alive():
            res_q: queue.Queue = queue.Queue(maxsize=1)
            try:
                self._q.put(("__close__", (), res_q))
                res_q.get(timeout=5.0)
            except Exception:
                pass
            t.join(timeout=3.0)
