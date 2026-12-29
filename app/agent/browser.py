from __future__ import annotations

import collections
import hashlib
import ipaddress
import os
import socket
import uuid
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any
from urllib.parse import urlparse


_SNAPSHOT_CORE_JS = r"""
function __chaosExtractSpatial(fullMode, preserveRefs) {
  window.__chaosSnapRunning = true;
  try {
    const INTERACTIVE = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="tab"],[role="checkbox"],[role="radio"],[role="menuitem"],[role="option"],[role="textbox"],[role="combobox"],[role="switch"],[contenteditable="true"],[onclick],[tabindex="0"]';
    const vh = window.innerHeight || 840;
    const sx = window.scrollX || 0;
    const sy = window.scrollY || 0;

    const isHidden = (el) => {
      if (!el || el.nodeType !== 1) return true;
      if (el.id === '__chaos_ai_cursor__') return true;
      const style = window.getComputedStyle(el);
      if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) return true;
      return false;
    };

    const hasBox = (el) => {
      const style = window.getComputedStyle(el);
      if (style && (style.clip === 'rect(0px, 0px, 0px, 0px)' || style.clipPath === 'inset(50%)')) return false;
      const r = el.getBoundingClientRect();
      return r.width > 1 && r.height > 1;
    };

    const isVisible = (el) => !isHidden(el) && hasBox(el);

    const hasInteractiveOrShadow = (el) => {
      if (el.shadowRoot) return true;
      if (el.querySelector && el.querySelector(INTERACTIVE)) return true;
      if (el.children && el.children.length) {
        for (const c of el.querySelectorAll('*')) {
          if (c.shadowRoot) return true;
        }
      }
      return false;
    };

    const inWindow = (r) => {
      if (fullMode) return true;
      return r.bottom >= -120 && r.top <= vh + 400;
    };

    const clean = (s) => String(s || '').replace(/\s+/g, ' ').trim();

    const labelFor = (el) => {
      const aria = clean(el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder'));
      if (aria) return aria;
      if (el.id) {
        try {
          const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
          if (lbl) {
            const t = clean(lbl.innerText);
            if (t) return t;
          }
        } catch (_) {}
      }
      const parentLabel = el.closest('label');
      if (parentLabel) {
        const t = clean(parentLabel.innerText);
        if (t) return t;
      }
      return clean(el.innerText || el.name || '');
    };

    const describeInteractive = (el, ref) => {
      const tag = el.tagName.toLowerCase();
      const role = (el.getAttribute('role') || '').toLowerCase();
      const type = (el.getAttribute('type') || '').toLowerCase();
      const lbl = labelFor(el).slice(0, 100);
      const states = [];
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') states.push('disabled');
      if (el.getAttribute('aria-expanded') === 'true') states.push('expanded');
      else if (el.getAttribute('aria-expanded') === 'false') states.push('collapsed');
      if (el.getAttribute('aria-selected') === 'true' || el.getAttribute('aria-current')) states.push('active');
      if (el.getAttribute('aria-invalid') === 'true') states.push('invalid');
      if (el.required || el.getAttribute('aria-required') === 'true') states.push('required');
      const stStr = states.length ? ' ' + states.join(' ') : '';
      if (tag === 'a') {
        const href = el.getAttribute('href') || '';
        const shortHref = href.length > 72 ? href.slice(0, 69) + '…' : href;
        return `[link @${ref}${stStr}] ${lbl || shortHref || '(link)'}${shortHref && lbl ? ` (${shortHref})` : ''}`;
      }
      if (tag === 'button' || role === 'button' || (tag === 'input' && ['submit', 'button', 'reset'].includes(type))) {
        return `[button @${ref}${stStr}] ${lbl || '(button)'}`;
      }
      if (tag === 'input' && ['checkbox', 'radio'].includes(type)) {
        const ck = el.checked ? 'checked' : 'unchecked';
        return `[${type} @${ref} ${ck}${stStr}] ${lbl || el.name || '(option)'}`;
      }
      if (tag === 'input' || tag === 'textarea' || el.getAttribute('contenteditable') === 'true') {
        const kind = tag === 'textarea' ? 'textarea' : (type || 'text');
        const sensitive = type === 'password' || /one-time-code|cc-|current-password|new-password/.test(el.getAttribute('autocomplete') || '') || /pass|otp|token|secret|cvv|cvc/i.test((el.name || '') + ' ' + (el.id || ''));
        const val = sensitive ? (el.value ? '***' : '') : clean(el.value || '').slice(0, 60);
        return `[input @${ref} ${kind}${stStr}] ${lbl || el.name || '(input)'}${val ? ` (value="${val}")` : ''}`;
      }
      if (tag === 'select') {
        const allOpts = Array.from(el.options || []);
        const opts = allOpts.slice(0, 12).map(o => (o.selected ? clean(o.text) + '*' : clean(o.text)));
        const sel = allOpts.find(o => o.selected);
        if (sel && allOpts.indexOf(sel) >= 12) opts.push(clean(sel.text) + '*');
        return `[select @${ref}${stStr}] ${lbl || el.name || '(select)'}: [${opts.join(', ')}]`;
      }
      return `[${role || tag} @${ref}${stStr}] ${lbl || '(element)'}`;
    };

    const modalRoots = [];
    for (const m of document.querySelectorAll('dialog[open],[role="dialog"],[aria-modal="true"]')) {
      if (isVisible(m)) modalRoots.push(m);
    }

    const visited = new Set();
    const seenText = new Set();
    const collect = (root, out) => {
      const walk = (node) => {
        if (!node || node.nodeType !== 1 || visited.has(node)) return;
        const tag = node.tagName.toLowerCase();
        if (['script', 'style', 'noscript', 'svg', 'template', 'head'].includes(tag)) return;
        if (isHidden(node)) return;
        visited.add(node);

        const boxed = hasBox(node);
        if (boxed) {
          const r = node.getBoundingClientRect();
          const itemBase = {
            el: node,
            x: r.left + sx,
            y: r.top + sy,
            right: r.right + sx,
            bottom: r.bottom + sy,
            w: r.width,
            h: r.height,
            cy: (r.top + r.bottom) / 2 + sy,
            inView: inWindow(r),
          };

          const role = (node.getAttribute('role') || '').toLowerCase();
          if (role === 'alert' || role === 'status') {
            const alertTxt = clean(node.innerText).slice(0, 200);
            if (alertTxt && !seenText.has(alertTxt)) {
              seenText.add(alertTxt);
              out.push({ ...itemBase, kind: 'alert', block: true, text: `> [ALERT] ${alertTxt}` });
            }
          }

          if (tag === 'img') {
            const alt = clean(node.getAttribute('alt') || '');
            out.push({ ...itemBase, kind: 'img', block: false, text: alt ? `[image: ${alt.slice(0, 80)}]` : '[this is image you can skip]' });
            return;
          }

          if (node.matches && node.matches(INTERACTIVE)) {
            out.push({ ...itemBase, kind: 'interactive', block: false, text: '' });
            return;
          }

          if (/^h[1-6]$/.test(tag)) {
            const txt = clean(node.innerText).slice(0, 140);
            if (txt && !seenText.has(txt)) {
              seenText.add(txt);
              const hashes = '#'.repeat(Math.min(4, parseInt(tag[1], 10) + 1));
              out.push({ ...itemBase, kind: 'heading', block: true, text: `${hashes} ${txt}` });
            }
            return;
          }

          if (tag === 'pre') {
            const rawPre = String(node.innerText || '').trim();
            if (rawPre) {
              out.push({ ...itemBase, kind: 'pre', block: true, text: '```\n' + rawPre.slice(0, 4000) + (rawPre.length > 4000 ? '\n…' : '') + '\n```' });
            }
            return;
          }

          if (['p', 'li', 'td', 'th', 'blockquote', 'figcaption', 'label', 'span', 'div'].includes(tag) && !hasInteractiveOrShadow(node)) {
            const directText = clean(node.innerText);
            if (directText && directText.length >= 2 && directText.length <= 320 && !seenText.has(directText)) {
              seenText.add(directText);
              out.push({ ...itemBase, kind: 'text', block: false, text: directText });
            }
            return;
          }
        }

        if (node.shadowRoot) {
          for (const child of node.shadowRoot.children || []) walk(child);
        }
        for (const child of node.children || []) walk(child);
      };
      walk(root);
    };

    const modalBuckets = [];
    for (const m of modalRoots) {
      const items = [];
      collect(m, items);
      if (items.length) modalBuckets.push(items);
    }
    const pageItems = [];
    if (document.body) collect(document.body, pageItems);

    // Group items into exact 2D visual rows by (y, x) — never reorder away from screen layout
    const buildRows = (items) => {
      if (!items.length) return [];
      const sorted = items.slice().sort((a, b) => (a.y - b.y) || (a.x - b.x));
      const rows = [];
      for (const it of sorted) {
        let placed = false;
        if (!it.block) {
          // Check the most recent few rows for a vertical-band match
          for (let i = rows.length - 1; i >= Math.max(0, rows.length - 4); i--) {
            const row = rows[i];
            if (row.block) continue;
            const overlap = Math.min(row.bottom, it.bottom) - Math.max(row.top, it.y);
            const minH = Math.max(1, Math.min(row.avgH, it.h));
            const tol = Math.max(12, minH * 0.55);
            if (overlap >= minH * 0.35 || Math.abs(it.cy - row.cy) <= tol) {
              row.items.push(it);
              row.top = Math.min(row.top, it.y);
              row.bottom = Math.max(row.bottom, it.bottom);
              row.cy = (row.cy * (row.items.length - 1) + it.cy) / row.items.length;
              row.avgH = (row.avgH * (row.items.length - 1) + it.h) / row.items.length;
              placed = true;
              break;
            }
          }
        }
        if (!placed) {
          rows.push({
            block: !!it.block,
            top: it.y,
            bottom: it.bottom,
            cy: it.cy,
            avgH: it.h,
            items: [it],
          });
        }
      }
      rows.sort((a, b) => (a.top - b.top) || (a.items[0].x - b.items[0].x));
      for (const row of rows) {
        row.items.sort((a, b) => (a.x - b.x) || (a.y - b.y));
      }
      return rows;
    };

    const modalRowGroups = modalBuckets.map(buildRows);
    const pageRows = buildRows(pageItems);

    // Filter to in-view items FIRST so viewport snapshots always number cleanly from @e1.
    // During background live pushes (preserveRefs=true), NEVER renumber existing refs so
    // late SPA hydration cannot shift @eN underneath an in-flight model click/type.
    const filterVisibleRows = (rows) => {
      const outRows = [];
      for (const row of rows) {
        const vis = row.items.filter(it => it.inView);
        if (vis.length) outRows.push({ ...row, items: vis });
      }
      return outRows;
    };
    const visModalGroups = modalRowGroups.map(filterVisibleRows);
    const visPageRows = filterVisibleRows(pageRows);

    let refCount = 0;
    let nextRef = preserveRefs ? (Number(window.__chaosNextRef) || 0) : 0;
    const activeEls = new Set();
    const assignRefs = (rows) => {
      for (const row of rows) {
        for (const it of row.items) {
          if (it.kind === 'interactive') {
            refCount += 1;
            let ref = preserveRefs ? (it.el.getAttribute('data-chaos-ref') || '') : '';
            if (!ref) {
              nextRef += 1;
              ref = `e${nextRef}`;
              if (it.el.getAttribute('data-chaos-ref') !== ref) {
                it.el.setAttribute('data-chaos-ref', ref);
              }
            }
            activeEls.add(it.el);
            it.text = describeInteractive(it.el, ref);
          }
        }
      }
    };
    for (const grp of visModalGroups) assignRefs(grp);
    assignRefs(visPageRows);
    window.__chaosNextRef = Math.max(Number(window.__chaosNextRef) || 0, nextRef);
    if (!preserveRefs) {
      window.__chaosNextRef = nextRef;
      const pruneRefs = (root) => {
        if (!root) return;
        for (const el of root.querySelectorAll('[data-chaos-ref]')) {
          if (!activeEls.has(el)) el.removeAttribute('data-chaos-ref');
        }
        for (const el of root.querySelectorAll('*')) {
          if (el.shadowRoot) pruneRefs(el.shadowRoot);
        }
      };
      pruneRefs(document);
    }

    const lines = [];
    const maxLines = fullMode ? 260 : 120;
    const renderRows = (rows) => {
      let prevBottom = null;
      for (const row of rows) {
        if (lines.length >= maxLines) break;
        const vis = row.items.filter(it => it.text);
        if (!vis.length) continue;
        if (prevBottom !== null && (row.top - prevBottom) >= 28) {
          lines.push('');
        }
        if (vis.length === 1) {
          lines.push(vis[0].text);
        } else {
          let rowStr = vis[0].text;
          for (let i = 1; i < vis.length; i++) {
            const gap = vis[i].x - vis[i - 1].right;
            rowStr += (gap >= 90 ? '   ||   ' : ' | ') + vis[i].text;
          }
          lines.push(rowStr);
        }
        prevBottom = row.bottom;
      }
    };

    for (const grp of visModalGroups) {
      if (lines.length >= maxLines) break;
      lines.push('## [MODAL]');
      renderRows(grp);
      lines.push('');
    }
    renderRows(visPageRows);

    if (!lines.filter(Boolean).length && document.body) {
      const fallback = String(document.body.innerText || '').trim();
      if (fallback) lines.push(fallback.slice(0, 6000) + (fallback.length > 6000 ? '\n…' : ''));
    }

    return {
      title: clean(document.title || '(untitled)'),
      url: location.href,
      scrollY: Math.round(sy),
      viewportH: Math.round(vh),
      scrollH: Math.round((document.documentElement && document.documentElement.scrollHeight) || 0),
      refs: refCount,
      body: lines.join('\n').replace(/\n{3,}/g, '\n\n').trim(),
    };
  } finally {
    window.__chaosSnapRunning = false;
  }
}
"""


_SNAPSHOT_JS = "(fullMode) => {\n" + _SNAPSHOT_CORE_JS + "\nreturn __chaosExtractSpatial(fullMode, false);\n}"


_LIVE_OBSERVER_JS = _SNAPSHOT_CORE_JS + r"""
(() => {
  if (window.__chaosObserverInstalled) return;
  window.__chaosObserverInstalled = true;
  let timer = null;
  const pushNow = () => {
    timer = null;
    if (window.__chaosSnapRunning) return;
    if (!document.body || location.href === 'about:blank') return;
    if (typeof window.__chaosMdPush !== 'function') return;
    try {
      const snap = __chaosExtractSpatial(false, true);
      window.__chaosMdPush(snap);
    } catch (_) {}
  };
  const schedule = (delay = 160) => {
    if (window.__chaosSnapRunning) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(pushNow, delay);
  };
  const attach = () => {
    if (!document.documentElement) return;
    try {
      const mo = new MutationObserver((muts) => {
        if (window.__chaosSnapRunning) return;
        for (const m of muts) {
          if (m.target && m.target.id === '__chaos_ai_cursor__') continue;
          if (m.type === 'attributes' && m.attributeName === 'data-chaos-ref') continue;
          schedule(160);
          return;
        }
      });
      mo.observe(document.documentElement, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: true,
        attributeFilter: [
          'class', 'style', 'open', 'hidden', 'disabled', 'checked', 'value',
          'aria-expanded', 'aria-selected', 'aria-current', 'aria-invalid', 'aria-hidden'
        ],
      });
    } catch (_) {}
    schedule(120);
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', attach, { once: true });
  } else {
    attach();
  }
  window.addEventListener('load', () => schedule(100), { passive: true });
  window.addEventListener('scroll', () => schedule(160), { passive: true });
  window.addEventListener('resize', () => schedule(200), { passive: true });
  window.addEventListener('popstate', () => schedule(100));
  window.addEventListener('hashchange', () => schedule(100));
  document.addEventListener('input', () => schedule(150), { passive: true, capture: true });
  document.addEventListener('change', () => schedule(120), { passive: true, capture: true });
  document.addEventListener('click', () => schedule(160), { passive: true, capture: true });
})();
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


READ_ONLY_BROWSER_COMMANDS = frozenset({
    "open", "goto", "go", "snap", "snapshot", "read", "scroll",
    "tabs", "shot", "back", "forward", "wait",
})
INTERACTIVE_BROWSER_COMMANDS = frozenset({
    "click", "tap", "hover", "type", "fill", "input", "select", "press",
    "tab", "reload", "close", "quit", "stop",
})
_SENSITIVE_QS = re.compile(r"(?i)(token|secret|password|passwd|api[_-]?key|session|auth|code)=[^&\s]*")


def parse_steps(q: str) -> list[str]:
    """Split a chained browser command on ' ; ' outside quotes.

    Quote type text to keep a literal semicolon: type @e1 "a ; b" ; click @e2
    """
    raw = str(q or "").strip()
    if not raw:
        return []
    steps, buf, quote = [], [], ""
    i = 0
    while i < len(raw):
        ch = raw[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if raw.startswith(" ; ", i):
            step = "".join(buf).strip()
            if step:
                steps.append(step)
            buf = []
            i += 3
            continue
        buf.append(ch)
        i += 1
    step = "".join(buf).strip()
    if step:
        steps.append(step)
    return steps


def step_command(step: str) -> str:
    tokens = str(step or "").strip().split()
    if not tokens:
        return ""
    cmd = tokens[0].lower()
    if cmd.startswith(("http://", "https://")):
        return "open"
    return cmd


def _redact_url(url: str) -> str:
    raw = str(url or "")
    raw = re.sub(r"(https?://)[^/@\s]+@", r"\1***@", raw)
    return _SENSITIVE_QS.sub(r"\1=***", raw)


def _host_ip(host: str):
    """Parse literal IPs including inet_aton numeric forms Chrome accepts."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    if re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+))*", host):
        try:
            return ipaddress.ip_address(socket.inet_ntoa(socket.inet_aton(host)))
        except (OSError, ValueError):
            return None
    return None


def _host_is_private(host: str) -> bool:
    host = str(host or "").strip().lower().rstrip(".")
    if not host:
        return True
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return True
    ip = _host_ip(host)
    if ip is None:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global


def _validate_url(url: str, *, allow_local: bool = False) -> str:
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("URL is empty")
    scheme_match = re.match(r"^([a-z][a-z0-9+.-]*):", raw, re.I)
    if scheme_match and not re.match(r"^https?://", raw, re.I):
        # host:port without scheme (example.com:8080/x) is not a scheme
        if not re.match(r"^[a-z0-9.-]+:\d+(/|$)", raw, re.I):
            raise ValueError(f"Unsupported URL scheme: {scheme_match.group(1)!r} (only http/https allowed)")
    if not re.match(r"^https?://", raw, re.I):
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (only http/https allowed)")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Invalid URL: {url!r}")
    if not allow_local and _host_is_private(host):
        raise ValueError(
            f"Blocked private/local address: {host}. "
            "The user can allow local dev targets with /browser local on."
        )
    return raw


class BrowserSession:
    """Thread-safe lazy Playwright controller with spatial 2D Markdown & real-time page.md streaming."""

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
        self._last_url = ""
        self._last_body_lines: list[str] = []
        self._last_full = False
        self._last_page_id = 0
        self._ref_fingerprints: dict[str, tuple[str, str]] = {}
        self._errors: collections.deque = collections.deque(maxlen=50)
        self._allow_local = False
        self._read_only = False
        self._cancelled: set[int] = set()
        self._md_version = 0
        self._md_updated_at = 0.0
        self._last_md_hash = ""
        self._live_md = ""

    @property
    def md_path(self) -> Path:
        return (self._shots_dir or (Path.home() / ".manga-agent" / "browser-shots")) / "page.md"

    @property
    def md_version(self) -> int:
        return self._md_version

    def _ensure_worker(self, headed: bool | None = None) -> None:
        want = self._headed_default if headed is None else bool(headed)
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            if alive and want != self._headed:
                restart = True
            elif alive:
                return
            else:
                restart = False
            self._headed = want
        if restart:
            self.close()
            with self._lock:
                self._headed = want
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._closed = False
            self._thread = threading.Thread(target=self._worker_loop, name="chaos-browser", daemon=True)
            self._thread.start()

    def _call(self, op: str, *args, headed: bool | None = None, timeout: float = 45.0) -> Any:
        self._ensure_worker(headed=headed)
        res_q: queue.Queue = queue.Queue(maxsize=1)
        self._q.put((op, args, res_q))
        try:
            ok, payload = res_q.get(timeout=timeout)
        except queue.Empty as exc:
            # Worker drops cancelled ops that have not started yet; an op
            # already running cannot be interrupted safely.
            self._cancelled.add(id(res_q))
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
                        "ignore_default_args": ["--enable-automation"], "accept_downloads": False,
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
                ctx = br.new_context(viewport={"width": 1280, "height": 840}, accept_downloads=False)
                return br, ctx
            except Exception:
                continue
        raise RuntimeError("Could not launch Chrome/Edge/Chromium via Playwright.")

    def _format_and_write_md(self, data: dict, note: str = "", *, full: bool = False, consume_errors: bool = False) -> tuple[str, str, str, int, list[str], str]:
        title = data.get("title") or "(untitled)"
        url = _redact_url(data.get("url") or "")
        sy, vh, sh = int(data.get("scrollY") or 0), int(data.get("viewportH") or 0), int(data.get("scrollH") or 0)
        pct = min(100, round((sy + vh) / max(1, sh) * 100)) if sh > 0 else 100
        refs = int(data.get("refs") or 0)
        body = str(data.get("body") or "").strip() or "(empty page)"
        body_lines = [l for l in body.splitlines() if l.strip()]

        errors = list(self._errors)[-5:]
        if consume_errors:
            self._errors.clear()
        err_line = f"Errors: {' | '.join(errors)}" if errors else ""

        full_head = [f"# {title}", f"URL: {url}", f"Viewport: y={sy}/{sh}px ({pct}%) · {refs} refs" + (" [full]" if full else " [viewport]")]
        if note:
            full_head.append(f"Action: {note}")
        if err_line:
            full_head.append(err_line)
        full_md = "\n".join(full_head) + "\n\n" + body

        # Atomic write only when content actually changed
        sig = hashlib.sha1(f"{title}\n{url}\n{sy}\n{body}".encode("utf-8", errors="ignore")).hexdigest()
        if sig != self._last_md_hash:
            self._last_md_hash = sig
            self._live_md = full_md
            self._md_version += 1
            self._md_updated_at = time.time()
            md_file = self.md_path
            try:
                md_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = md_file.with_suffix(".md.tmp")
                tmp.write_text(full_md, encoding="utf-8")
                os.replace(tmp, md_file)
            except OSError:
                pass
        return full_md, title, url, refs, body_lines, err_line

    def _on_live_push(self, source: dict, payload: Any) -> None:
        try:
            if not isinstance(payload, dict):
                return
            src_page = source.get("page") if isinstance(source, dict) else None
            if src_page is not None and self._page is not None and src_page != self._page:
                return
            self._format_and_write_md(payload, note="live", full=False, consume_errors=False)
        except Exception:
            pass

    def _wait_settle(self, page, max_ms: int = 450, settle_ms: int = 160) -> None:
        start_v = self._md_version
        t0 = time.monotonic()
        last_v = start_v
        last_change = t0
        while (time.monotonic() - t0) * 1000 < max_ms:
            try:
                page.wait_for_timeout(60)
            except Exception:
                break
            if self._md_version != last_v:
                last_v = self._md_version
                last_change = time.monotonic()
            elif last_v != start_v and (time.monotonic() - last_change) * 1000 >= settle_ms:
                break

    def _worker_loop(self) -> None:
        from playwright.sync_api import sync_playwright

        pw = browser = context = None
        try:
            pw = sync_playwright().start()
            browser, context = self._launch_context(pw)
            self._context = context
            # Real-time DOM -> page.md stream binding + init script for every page/frame
            try:
                context.expose_binding("__chaosMdPush", self._on_live_push)
                context.add_init_script(_LIVE_OBSERVER_JS)
            except Exception:
                pass
            def _route_guard(route):
                try:
                    req_url = route.request.url
                    parsed = urlparse(req_url)
                    if parsed.scheme in ("http", "https") and not self._allow_local and _host_is_private(parsed.hostname or ""):
                        self._errors.append(f"blocked private request: {_redact_url(req_url)[:100]}")
                        route.abort("blockedbyclient")
                        return
                    route.continue_()
                except Exception:
                    try:
                        route.continue_()
                    except Exception:
                        pass
            try:
                context.route("**/*", _route_guard)
            except Exception:
                pass

            def _attach_listeners(p):
                p.set_default_timeout(15_000)
                p.on("console", lambda msg: self._errors.append(f"console.{msg.type}: {_redact_url(msg.text[:140])}") if msg.type == "error" else None)
                p.on("pageerror", lambda exc: self._errors.append(f"pageerror: {_redact_url(str(exc)[:140])}"))
                p.on("response", lambda resp: self._errors.append(f"HTTP {resp.status} {_redact_url(resp.url)[:100]}") if resp.status >= 400 else None)
                p.on("dialog", lambda d: (self._errors.append(f"dialog dismissed: {d.type} {_redact_url(d.message[:80])}"), d.dismiss()))
                p.on("download", lambda d: (self._errors.append(f"download blocked: {d.suggested_filename[:80]}"), d.cancel()))

            page = context.pages[0] if context.pages else context.new_page()
            _attach_listeners(page)
            self._page = page

            def _on_page(new_page):
                # Do not let a popup hijack the session; click dispatch
                # switches explicitly when its own action opened the tab.
                _attach_listeners(new_page)

            context.on("page", _on_page)

            while True:
                try:
                    op, args, res_q = self._q.get_nowait()
                except queue.Empty:
                    # Pump Playwright's event loop while idle so live DOM mutations stream to page.md immediately
                    if self._page is not None and not self._page.is_closed():
                        try:
                            self._page.wait_for_timeout(80)
                        except Exception:
                            time.sleep(0.08)
                    else:
                        time.sleep(0.08)
                    continue
                if id(res_q) in self._cancelled:
                    self._cancelled.discard(id(res_q))
                    continue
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

    def _snapshot(self, page, note: str = "", *, full: bool = False, diff_ok: bool = False) -> str:
        data = page.evaluate(_SNAPSHOT_JS, bool(full))
        full_md, title, url, refs, body_lines, err_line = self._format_and_write_md(
            data, note=note, full=full, consume_errors=True
        )
        md_file = self.md_path
        self._ref_fingerprints = {}
        for line in body_lines:
            for m in re.finditer(r"\[(\w+) @(e\d+)[^\]]*\] ([^|]+?)(?: \(value=.*)?(?=\s*\||\s*$)", line):
                self._ref_fingerprints[m.group(2)] = (m.group(1), m.group(3).strip())

        # Compact diff when staying on the same URL after click/type/hover/select/press
        prev_url, prev_lines = self._last_url, self._last_body_lines
        same_context = (url == prev_url and bool(prev_lines)
                        and self._last_full == bool(full)
                        and self._last_page_id == id(page))
        self._last_url, self._last_body_lines = url, body_lines
        self._last_full, self._last_page_id = bool(full), id(page)
        if diff_ok and not full and same_context:
            def _multiset_diff(cur, prev):
                remaining = collections.Counter(prev)
                out = []
                for line in cur:
                    if remaining[line] > 0:
                        remaining[line] -= 1
                    else:
                        out.append(line)
                return out
            added = _multiset_diff(body_lines, prev_lines)
            removed = _multiset_diff(prev_lines, body_lines)
            strip_ref = lambda lines: [re.sub(r"@e\d+", "@e", l) for l in lines]
            renumbered = (collections.Counter(strip_ref(body_lines))
                          == collections.Counter(strip_ref(prev_lines))
                          and body_lines != prev_lines)
            if not renumbered and len(added) + len(removed) <= max(18, len(body_lines) // 2):
                diff_parts = [f"# {title} (same URL, diff)", f"URL: {url}", f"Action: {note or 'updated'} · {refs} refs · live: {md_file}"]
                if err_line:
                    diff_parts.append(err_line)
                if added:
                    diff_parts.append("\n### + Added / Updated\n" + "\n".join(added[:50])
                                      + (f"\n… {len(added) - 50} more added lines" if len(added) > 50 else ""))
                if removed:
                    diff_parts.append("\n### - Removed\n" + "\n".join(removed[:30])
                                      + (f"\n… {len(removed) - 30} more removed lines" if len(removed) > 30 else ""))
                if not added and not removed:
                    diff_parts.append("\n(no visible DOM change)")
                return "\n".join(diff_parts)

        cap = 16_000 if full else 6_000
        if len(full_md) > cap:
            full_md = full_md[:cap] + f"\n… [truncated; live stream saved to {md_file}, or use 'scroll down' / 'snap full']"
        return full_md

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

    def _locator(self, page, ref: str):
        loc = page.locator(f'[data-chaos-ref="{ref}"]').first
        if loc.count() == 0:
            raise RuntimeError(f"Element @{ref} not found; run 'snap' to refresh refs")
        expected = self._ref_fingerprints.get(ref)
        if expected:
            kind, label = expected
            try:
                actual = loc.evaluate(
                    "el => ({tag: el.tagName.toLowerCase(), type: (el.getAttribute('type')||'').toLowerCase(),"
                    " text: (el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '').replace(/\\s+/g,' ').trim()})"
                )
            except Exception:
                actual = {}
            tag, typ, text = actual.get("tag", ""), actual.get("type", ""), actual.get("text", "")
            kind_tags = {
                "link": {"a"}, "button": {"button", "input"}, "input": {"input", "textarea"},
                "select": {"select"}, "checkbox": {"input"}, "radio": {"input"},
            }
            if kind in kind_tags and tag and tag not in kind_tags[kind]:
                raise RuntimeError(f"Element @{ref} is stale (now <{tag}>, was {kind}); run 'snap' to refresh refs")
            if kind in ("button", "link", "checkbox", "radio") and label and text and not text.startswith(label[:40]):
                raise RuntimeError(f"Element @{ref} is stale (now {text[:40]!r}, was {label[:40]!r}); run 'snap' to refresh refs")
            if typ == "file":
                raise RuntimeError(f"Element @{ref} is a file upload input; uploads are not supported by the browser tool")
        return loc

    def _dispatch(self, page, op: str, args: tuple) -> Any:
        if op == "open":
            url = _validate_url(args[0], allow_local=self._allow_local)
            page.goto(url, wait_until="domcontentloaded", timeout=25_000)
            try:
                page.wait_for_load_state("networkidle", timeout=2_500)
            except Exception:
                pass
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, f"opened {url}")

        if op == "snap":
            return self._snapshot(page, full=bool(args and args[0] == "full"))

        if op == "click":
            ref = self._norm_ref(args[0])
            loc = self._locator(page, ref)
            loc.scroll_into_view_if_needed(timeout=5_000)
            self._show_cursor(page, loc, f"click @{ref}")
            pages_before = list(self._context.pages) if self._context else []
            loc.click(timeout=10_000)
            page.wait_for_timeout(250)
            new_pages = [pg for pg in (self._context.pages if self._context else []) if pg not in pages_before and not pg.is_closed()]
            note = f"clicked @{ref}"
            if new_pages:
                self._page = new_pages[-1]
                page = self._page
                note += f" (switched to popup tab {len(self._context.pages)})"
            else:
                page = self._page or page
            try:
                page.wait_for_load_state("domcontentloaded", timeout=4_000)
            except Exception:
                pass
            self._wait_settle(page, max_ms=450, settle_ms=160)
            return self._snapshot(page, note, diff_ok=not new_pages)

        if op == "hover":
            ref = self._norm_ref(args[0])
            loc = self._locator(page, ref)
            loc.scroll_into_view_if_needed(timeout=5_000)
            self._show_cursor(page, loc, f"hover @{ref}")
            loc.hover(timeout=8_000)
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, f"hovered @{ref}", diff_ok=True)

        if op == "type":
            ref, text, press_enter = self._norm_ref(args[0]), str(args[1]), bool(args[2])
            loc = self._locator(page, ref)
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
                self._wait_settle(page, max_ms=450, settle_ms=160)
            return self._snapshot(page, f"typed into @{ref}" + (" + Enter" if press_enter else ""), diff_ok=True)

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
            loc = self._locator(page, ref)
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
            self._wait_settle(page, max_ms=250, settle_ms=120)
            return self._snapshot(page, f"selected {value!r} in @{ref}", diff_ok=True)

        if op == "press":
            key = str(args[0]).strip()
            page.keyboard.press(key)
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, f"pressed {key}", diff_ok=True)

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
            self._wait_settle(page, max_ms=300, settle_ms=120)
            return self._snapshot(page, f"scrolled {target}")

        if op == "back":
            page.go_back(wait_until="domcontentloaded", timeout=15_000)
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, "back")

        if op == "forward":
            page.go_forward(wait_until="domcontentloaded", timeout=15_000)
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, "forward")

        if op == "reload":
            page.reload(wait_until="domcontentloaded", timeout=20_000)
            self._wait_settle(page, max_ms=350, settle_ms=140)
            return self._snapshot(page, "reloaded")

        if op == "shot":
            folder = self._shots_dir or (Path.home() / ".manga-agent" / "browser-shots")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"shot-{uuid.uuid4().hex}.png"
            page.screenshot(path=str(path), full_page=False)
            return {"path": str(path), "url": page.url, "title": page.title()}

        raise ValueError(f"Unknown browser command: {op!r}")

    def run(self, q: str, *, read_only: bool = False, allow_local: bool = False) -> str | dict:
        self._read_only = bool(read_only)
        self._allow_local = bool(allow_local)
        steps = parse_steps(q)
        if not steps:
            return self._call("snap")
        cmds = [step_command(step) for step in steps]
        if read_only:
            blocked = [c for c in cmds if c not in READ_ONLY_BROWSER_COMMANDS]
            if blocked:
                raise ValueError(
                    f"Blocked: session is in Read Only mode (browser '{blocked[0]}' is not allowed). "
                    "Use open/scroll/snap/shot/back/forward, or ask the user to switch to Workspace Write / Full access to interact."
                )
        if "shot" in cmds and len(steps) > 1:
            raise ValueError("browser 'shot' must be the only step so the screenshot file has one owner; run it alone")
        if any(c in ("close", "quit", "stop") for c in cmds[:-1]):
            raise ValueError("browser 'close' must be the last step")
        last: str | dict = ""
        for step in steps:
            last = self._run_one(step)
        return last

    def _run_one(self, raw: str) -> str | dict:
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
            if rest and rest.lower() != "full":
                raise ValueError("snap takes no argument or 'full', e.g. 'snap full'")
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
            if not rest or not rest.split()[0].isdigit():
                raise ValueError("tab needs a 1-based tab number, e.g. 'tab 2'")
            return self._call("tab", rest.split()[0])
        if cmd == "wait":
            wait_arg = rest.split()[0] if rest else "1000"
            if not wait_arg.isdigit():
                raise ValueError("wait needs milliseconds, e.g. 'wait 1000'")
            return self._call("wait", wait_arg)
        if cmd in ("type", "fill", "input"):
            parts = rest.split(None, 1)
            if len(parts) < 2:
                raise ValueError("type needs ref and text, e.g. 'type @e1 hello --enter'")
            ref, text = parts[0], parts[1]
            if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
                text = text[1:-1]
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
            target = rest.split()[0] if rest else "down"
            if target.lower() not in ("down", "up", "top", "bottom") and not re.fullmatch(r"@?e\d+", target):
                raise ValueError("scroll needs down|up|top|bottom|@eN, e.g. 'scroll down'")
            return self._call("scroll", target)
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
        try:
            ((self._shots_dir or (Path.home() / ".manga-agent" / "browser-shots")) / "page.md").unlink(missing_ok=True)
        except OSError:
            pass
