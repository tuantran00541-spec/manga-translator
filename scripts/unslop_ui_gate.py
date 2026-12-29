"""Unslop UI gate: real-browser screenshots + motion/i18n/overflow checks.

Runs against a locally started app server (see .github/workflows/unslop-ui-gate.yml).
Captures Home/Import/Project/Chaos/Settings/command-card/browser-slash across
VI/EN x light/dark x desktop/mobile, measures interaction latency, layout
shift and rAF frame rate during popover motion, and fails on horizontal
overflow, unreadable popover contrast, or Vietnamese leaking into EN mode.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

VI_DIACRITICS = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
ROUTES = ["home", "import", "project", "agent"]
VIEWS = {"home": "#home-view", "import": "#import-view", "project": "#project-view", "agent": "#agent-view"}


def seed(page, lang: str, theme: str) -> None:
    page.add_init_script(
        f"localStorage.setItem('manga_ui_lang', {lang!r});"
        f"localStorage.setItem('mt_theme', {theme!r});"
        "window.__cls=0;try{new PerformanceObserver(l=>{for(const e of l.getEntries())"
        "if(!e.hadRecentInput)window.__cls+=e.value}).observe({type:'layout-shift',buffered:true})}catch(e){}"
    )


def visible_text(page) -> str:
    return page.evaluate(
        """() => [...document.querySelectorAll('body *')]
          .filter(el => el.children.length === 0 && el.offsetParent !== null)
          .filter(el => !el.closest('.agent-user,.agent-prose,.agent-pre,.agent-cmd-out,.agent-session-title,[data-no-i18n]'))
          .map(el => (el.textContent || '').trim()).filter(Boolean).join('\\n')"""
    )


def overflow(page) -> dict:
    return page.evaluate(
        """() => ({scrollW: document.documentElement.scrollWidth,
                   innerW: window.innerWidth,
                   cls: window.__cls || 0})"""
    )


def contrast(page, selector: str):
    return page.evaluate(
        """(sel) => {
          const el = document.querySelector(sel);
          if (!el || el.offsetParent === null) return null;
          const cs = getComputedStyle(el);
          const parse = (c) => { const v = (c.match(/[\\d.]+/g) || []).slice(0, 3).map(Number); return c.startsWith('color(') ? v.map(x => x * 255) : v; };
          const lum = (rgb) => rgb.map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); })
            .reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
          let bgEl = el, bg = cs.backgroundColor;
          while ((bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent') && bgEl.parentElement) {
            bgEl = bgEl.parentElement; bg = getComputedStyle(bgEl).backgroundColor;
          }
          const l1 = lum(parse(cs.color)), l2 = lum(parse(bg));
          return {color: cs.color, background: bg,
                  ratio: Math.round(((Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05)) * 100) / 100};
        }""",
        selector,
    )


def fps_during(page, action) -> float:
    page.evaluate(
        "window.__frames=0;window.__rafOn=true;"
        "(function loop(){if(window.__rafOn){window.__frames++;requestAnimationFrame(loop)}})()"
    )
    start = time.time()
    action()
    page.wait_for_timeout(600)
    frames = page.evaluate("window.__rafOn=false;window.__frames")
    return round(frames / max(time.time() - start, 0.001), 1)


def goto_route(page, route: str, mobile: bool) -> float:
    if mobile:
        toggle = page.locator("#sidebar-toggle")
        if toggle.is_visible():
            toggle.click()
            page.wait_for_timeout(250)
    start = time.time()
    page.locator(f'.sidebar-link[data-route="{route}"]').first.click()
    page.wait_for_selector(VIEWS[route], state="visible", timeout=5000)
    return round((time.time() - start) * 1000, 1)


def run(base: str, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"base": base, "shots": [], "metrics": {}, "failures": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for device, viewport in [("desktop", {"width": 1440, "height": 900}),
                                 ("mobile", {"width": 390, "height": 844})]:
            mobile = device == "mobile"
            for lang in ["vi", "en"]:
                for theme in ["light", "dark"]:
                    ctx = browser.new_context(viewport=viewport)
                    page = ctx.new_page()
                    seed(page, lang, theme)
                    page.goto(base, wait_until="networkidle")
                    page.wait_for_timeout(600)
                    tag = f"{device}-{lang}-{theme}"
                    lat = {}
                    for route in ROUTES:
                        lat[route] = goto_route(page, route, mobile)
                        page.wait_for_timeout(350)
                        name = f"{tag}-{route}.png"
                        page.screenshot(path=str(out / name))
                        report["shots"].append(name)
                        ov = overflow(page)
                        if ov["scrollW"] > ov["innerW"] + 1:
                            report["failures"].append(f"{tag}-{route}: horizontal overflow {ov}")
                        if lang == "en":
                            leaks = [ln for ln in visible_text(page).splitlines()
                                     if VI_DIACRITICS.search(ln)][:8]
                            if leaks:
                                report["failures"].append(f"{tag}-{route}: VI leak in EN {leaks}")
                    # Chaos extras: slash hints, /browser, access popover, command card
                    goto_route(page, "agent", mobile)
                    inp = page.locator("#agent-input")
                    inp.click()
                    inp.fill("/browser")
                    page.wait_for_timeout(400)
                    name = f"{tag}-slash-browser.png"
                    page.screenshot(path=str(out / name)); report["shots"].append(name)
                    c = contrast(page, "#agent-hints")
                    if c and c["ratio"] < 4.5:
                        report["failures"].append(f"{tag}: hints contrast {c}")
                    inp.fill("/help")
                    inp.press("Enter")
                    page.wait_for_timeout(1500)
                    name = f"{tag}-command-card.png"
                    page.screenshot(path=str(out / name)); report["shots"].append(name)
                    if page.locator(".agent-cmd-card, .agent-run-card").count() == 0:
                        report["failures"].append(f"{tag}: /help produced no command card")
                    c = contrast(page, ".agent-cmd-card, .agent-run-card")
                    if c and c["ratio"] < 4.5:
                        report["failures"].append(f"{tag}: command card contrast {c}")
                    fps = fps_during(page, lambda: page.locator("#agent-access-menu summary").click())
                    page.wait_for_timeout(300)
                    name = f"{tag}-access-pop.png"
                    page.screenshot(path=str(out / name)); report["shots"].append(name)
                    c = contrast(page, "#agent-access-pop")
                    if c and c["ratio"] < 4.5:
                        report["failures"].append(f"{tag}: access pop contrast {c}")
                    # Settings drawer
                    page.keyboard.press("Escape")
                    if mobile:
                        toggle = page.locator("#sidebar-toggle")
                        if toggle.is_visible():
                            toggle.click(); page.wait_for_timeout(250)
                    page.locator("#settings-toggle").click()
                    page.wait_for_selector("#settings-drawer", state="visible", timeout=5000)
                    page.wait_for_timeout(500)
                    name = f"{tag}-settings.png"
                    page.screenshot(path=str(out / name)); report["shots"].append(name)
                    ov = overflow(page)
                    report["metrics"][tag] = {"route_latency_ms": lat, "popover_fps": fps,
                                              "cls": round(ov["cls"], 4)}
                    if ov["cls"] > 0.1:
                        report["failures"].append(f"{tag}: CLS {ov['cls']:.3f} > 0.1")
                    ctx.close()
        browser.close()
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="artifacts/unslop-ui-gate")
    args = ap.parse_args()
    report = run(args.base, Path(args.out))
    print(json.dumps({"shots": len(report["shots"]), "failures": report["failures"],
                      "metrics": report["metrics"]}, ensure_ascii=False, indent=2))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
