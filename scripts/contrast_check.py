#!/usr/bin/env python3
"""WCAG contrast gate for the design tokens in app/static/css/tokens.css.

Stdlib only. Parses the ``:root`` (light) and
``:root[data-resolved-theme="dark"]`` token blocks, resolves ``var()``
chains, ``color-mix(in srgb, ...)`` (including ``transparent``),
``rgb()``/``rgba()``, ``hsl()``/``hsla()`` and hex colors, composites
translucent colors over the pair's background surface, and computes the
WCAG 2.x relative-luminance contrast ratio for every frozen foreground/
background pair in both themes.

Exit codes: 0 = every enforced pair passes, 1 = a pair fails or a
required token is missing, 2 = the CSS file could not be read/parsed.

``--text-disabled`` is reported but never fails the gate: WCAG exempts
inactive components from contrast minimums.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# (r, g, b, a): channels 0-255 (floats), alpha 0-1.
RGBA = tuple[float, float, float, float]
# (r, g, b): opaque channels 0-255 (floats).
RGB = tuple[float, float, float]

STATUSES = ("success", "warning", "danger", "info")
TEXT_SURFACES = ("--surface-app", "--surface-panel", "--surface-raised", "--surface-input")

TEXT_MIN = 4.5   # WCAG AA, normal text
NON_TEXT_MIN = 3.0  # WCAG AA, large text / icons / focus indicator


@dataclass(frozen=True)
class Pair:
    """One foreground-on-background contrast requirement."""

    fg: str
    bg: str | tuple[str, ...]  # tuple = accepted aliases, first present wins
    required: float = TEXT_MIN
    kind: str = "text"
    exempt: bool = False
    # Translucent backgrounds composite over this token before measuring.
    composite_over: str = "--surface-app"

    @property
    def label(self) -> str:
        bg = self.bg[0] if isinstance(self.bg, tuple) else self.bg
        return f"{self.fg} on {bg}"


def build_pairs() -> list[Pair]:
    pairs: list[Pair] = []
    for fg in ("--text-primary", "--text-secondary", "--text-muted"):
        for bg in TEXT_SURFACES:
            pairs.append(Pair(fg, bg))
    for bg in ("--accent", "--accent-hover", "--accent-pressed"):
        pairs.append(Pair("--accent-contrast", bg))
    for status in STATUSES:
        pairs.append(Pair(f"--on-{status}", f"--{status}"))
        pairs.append(
            Pair(
                f"--on-{status}-muted",
                (f"--{status}-soft", f"--{status}-muted"),
            )
        )
    pairs.append(Pair("--format-manhwa", "--format-manhwa-bg"))
    pairs.append(Pair("--format-manga", "--format-manga-bg"))
    pairs.append(Pair("--text-on-media", "--surface-media"))
    pairs.append(Pair("--focus-ring", "--surface-app", required=NON_TEXT_MIN, kind="non-text"))
    # Reported for visibility; WCAG exempts inactive components.
    for bg in TEXT_SURFACES:
        pairs.append(Pair("--text-disabled", bg, exempt=True))
    return pairs


PAIRS = build_pairs()


class ContrastError(ValueError):
    """A token value could not be resolved to a color."""


# --------------------------------------------------------------------------
# CSS parsing
# --------------------------------------------------------------------------

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_DECL_RE = re.compile(r"^(--[\w-]+)\s*:\s*(.+)$", re.DOTALL)


def _top_level_blocks(css: str) -> list[tuple[str, str]]:
    """Return (selector, body) for each top-level rule; @-rules are skipped."""
    blocks: list[tuple[str, str]] = []
    i, n = 0, len(css)
    while i < n:
        brace = css.find("{", i)
        if brace == -1:
            break
        selector = css[i:brace].strip()
        depth = 0
        j = brace
        while j < n:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            raise ContrastError("unbalanced braces in CSS")
        if selector and not selector.startswith("@"):
            blocks.append((selector, css[brace + 1 : j]))
        i = j + 1
    return blocks


def _split_declarations(body: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == ";" and depth == 0:
            parts.append(body[start:idx])
            start = idx + 1
    tail = body[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_tokens(css_text: str) -> dict[str, dict[str, str]]:
    """Return {"light": {...}, "dark": {...}} raw token values per theme.

    Dark inherits every light token it does not override, matching how
    ``:root[data-resolved-theme="dark"]`` cascades over ``:root``.
    """
    css = _COMMENT_RE.sub("", css_text)
    light: dict[str, str] = {}
    dark_overrides: dict[str, str] = {}
    for selector, body in _top_level_blocks(css):
        normalized = re.sub(r"\s+", "", selector)
        if normalized == ":root":
            target = light
        elif normalized in (
            ':root[data-resolved-theme="dark"]',
            ":root[data-resolved-theme='dark']",
            ":root[data-resolved-theme=dark]",
        ):
            target = dark_overrides
        else:
            continue
        for decl in _split_declarations(body):
            match = _DECL_RE.match(decl.strip())
            if match:
                target[match.group(1)] = match.group(2).strip()
    if not light:
        raise ContrastError("no :root token block found")
    dark = {**light, **dark_overrides}
    return {"light": light, "dark": dark}


# --------------------------------------------------------------------------
# Color resolution
# --------------------------------------------------------------------------

_NAMED: dict[str, RGBA] = {
    "transparent": (0.0, 0.0, 0.0, 0.0),
    "black": (0.0, 0.0, 0.0, 1.0),
    "white": (255.0, 255.0, 255.0, 1.0),
    "red": (255.0, 0.0, 0.0, 1.0),
    "green": (0.0, 128.0, 0.0, 1.0),
    "blue": (0.0, 0.0, 255.0, 1.0),
    "yellow": (255.0, 255.0, 0.0, 1.0),
    "gray": (128.0, 128.0, 128.0, 1.0),
    "grey": (128.0, 128.0, 128.0, 1.0),
}

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3,8})$")
_FUNC_RE = re.compile(r"^([a-zA-Z-]+)\((.*)\)$", re.DOTALL)
_PCT_TAIL_RE = re.compile(r"^(.*?)\s+([0-9]*\.?[0-9]+)%$", re.DOTALL)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


def _channel(token: str) -> float:
    token = token.strip()
    if token.endswith("%"):
        return float(token[:-1]) * 255.0 / 100.0
    return float(token)


def _alpha(token: str) -> float:
    token = token.strip()
    if token.endswith("%"):
        return float(token[:-1]) / 100.0
    return float(token)


def _parse_hex(digits: str) -> RGBA:
    if len(digits) in (3, 4):
        values = [int(ch * 2, 16) for ch in digits]
    elif len(digits) in (6, 8):
        values = [int(digits[i : i + 2], 16) for i in range(0, len(digits), 2)]
    else:
        raise ContrastError(f"invalid hex color: #{digits}")
    r, g, b = (float(v) for v in values[:3])
    a = values[3] / 255.0 if len(values) == 4 else 1.0
    return (r, g, b, a)


def _parse_rgb_function(name: str, args: str) -> RGBA:
    if "," in args:
        parts = _split_top_level(args)
    else:  # modern space syntax: rgb(r g b / a)
        main, _, alpha = args.partition("/")
        parts = main.split()
        if alpha.strip():
            parts.append(alpha.strip())
    if len(parts) not in (3, 4):
        raise ContrastError(f"{name}() needs 3 or 4 components: {args!r}")
    r, g, b = (_channel(p) for p in parts[:3])
    a = _alpha(parts[3]) if len(parts) == 4 else 1.0
    return (r, g, b, a)


def _parse_hsl_function(name: str, args: str) -> RGBA:
    if "," in args:
        parts = _split_top_level(args)
    else:
        main, _, alpha = args.partition("/")
        parts = main.split()
        if alpha.strip():
            parts.append(alpha.strip())
    if len(parts) not in (3, 4):
        raise ContrastError(f"{name}() needs 3 or 4 components: {args!r}")
    hue = float(parts[0].removesuffix("deg")) / 360.0
    sat = float(parts[1].rstrip("%")) / 100.0
    light = float(parts[2].rstrip("%")) / 100.0
    r, g, b = colorsys.hls_to_rgb(hue % 1.0, light, sat)
    a = _alpha(parts[3]) if len(parts) == 4 else 1.0
    return (r * 255.0, g * 255.0, b * 255.0, a)


def _mix(c1: RGBA, p1: float | None, c2: RGBA, p2: float | None) -> RGBA:
    """CSS Color 5 color-mix() in sRGB, premultiplied-alpha interpolation."""
    if p1 is None and p2 is None:
        p1 = p2 = 50.0
    elif p1 is None:
        p1 = 100.0 - p2  # type: ignore[operator]
    elif p2 is None:
        p2 = 100.0 - p1
    total = p1 + p2
    if total <= 0:
        raise ContrastError("color-mix percentages sum to zero")
    alpha_multiplier = 1.0
    if total != 100.0:
        alpha_multiplier = total / 100.0
        p1, p2 = p1 * 100.0 / total, p2 * 100.0 / total
    w1, w2 = p1 / 100.0, p2 / 100.0
    a = (w1 * c1[3] + w2 * c2[3]) * alpha_multiplier
    if a <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    channels = tuple(
        (w1 * c1[3] * c1[i] + w2 * c2[3] * c2[i]) * alpha_multiplier / a
        for i in range(3)
    )
    return (channels[0], channels[1], channels[2], a)


def _parse_color_mix(args: str, tokens: dict[str, str], stack: tuple[str, ...]) -> RGBA:
    parts = _split_top_level(args)
    if len(parts) != 3:
        raise ContrastError(f"color-mix() needs a method and two colors: {args!r}")
    method = re.sub(r"\s+", " ", parts[0].strip().lower())
    if method not in ("in srgb", "in srgb-linear"):
        raise ContrastError(f"unsupported color-mix method: {parts[0]!r} (only srgb is supported)")
    parsed: list[tuple[RGBA, float | None]] = []
    for part in parts[1:]:
        pct: float | None = None
        match = _PCT_TAIL_RE.match(part)
        if match:
            part, pct = match.group(1).strip(), float(match.group(2))
        parsed.append((parse_color(part, tokens, stack), pct))
    (c1, p1), (c2, p2) = parsed
    if method == "in srgb-linear":
        # Mix in linear light, then convert back to sRGB-encoded channels.
        def to_linear(c: RGBA) -> RGBA:
            return tuple(_linearize(v) * 255.0 for v in c[:3]) + (c[3],)  # type: ignore[return-value]

        def to_srgb(c: RGBA) -> RGBA:
            return tuple(_delinearize(v / 255.0) * 255.0 for v in c[:3]) + (c[3],)  # type: ignore[return-value]

        return to_srgb(_mix(to_linear(c1), p1, to_linear(c2), p2))
    return _mix(c1, p1, c2, p2)


def parse_color(expr: str, tokens: dict[str, str], stack: tuple[str, ...] = ()) -> RGBA:
    """Resolve one CSS color expression to RGBA against a token table."""
    expr = expr.strip()
    lowered = expr.lower()
    if lowered in _NAMED:
        return _NAMED[lowered]
    hex_match = _HEX_RE.match(expr)
    if hex_match:
        return _parse_hex(hex_match.group(1))
    func_match = _FUNC_RE.match(expr)
    if func_match:
        name, args = func_match.group(1).lower(), func_match.group(2)
        if name == "var":
            var_parts = _split_top_level(args)
            var_name = var_parts[0].strip()
            if var_name in stack:
                raise ContrastError(f"circular var() reference: {' -> '.join(stack + (var_name,))}")
            if var_name in tokens:
                return parse_color(tokens[var_name], tokens, stack + (var_name,))
            if len(var_parts) > 1:
                return parse_color(",".join(var_parts[1:]), tokens, stack)
            raise ContrastError(f"undefined token: {var_name}")
        if name in ("rgb", "rgba"):
            return _parse_rgb_function(name, args)
        if name in ("hsl", "hsla"):
            return _parse_hsl_function(name, args)
        if name == "color-mix":
            return _parse_color_mix(args, tokens, stack)
        raise ContrastError(f"unsupported color function: {name}()")
    raise ContrastError(f"unrecognized color value: {expr!r}")


def resolve_token(name: str, tokens: dict[str, str]) -> RGBA:
    if name not in tokens:
        raise ContrastError(f"undefined token: {name}")
    return parse_color(tokens[name], tokens, (name,))


# --------------------------------------------------------------------------
# WCAG math
# --------------------------------------------------------------------------

def _linearize(channel: float) -> float:
    cs = channel / 255.0
    if cs <= 0.03928:
        return cs / 12.92
    return ((cs + 0.055) / 1.055) ** 2.4


def _delinearize(linear: float) -> float:
    if linear <= 0.0031308:
        return linear * 12.92
    return 1.055 * (linear ** (1.0 / 2.4)) - 0.055


def relative_luminance(rgb: RGB) -> float:
    r, g, b = (_linearize(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: RGB, b: RGB) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    lighter, darker = max(la, lb), min(la, lb)
    return (lighter + 0.05) / (darker + 0.05)


def composite_over(fg: RGBA, bg: RGB) -> RGB:
    """Alpha-composite a translucent color over an opaque background."""
    a = fg[3]
    return tuple(a * fg[i] + (1.0 - a) * bg[i] for i in range(3))  # type: ignore[return-value]


# --------------------------------------------------------------------------
# Pair evaluation
# --------------------------------------------------------------------------

@dataclass
class Result:
    theme: str
    fg: str
    bg: str
    required: float
    kind: str
    exempt: bool
    status: str  # "pass" | "fail" | "missing" | "error" | "exempt"
    ratio: float | None = None
    fg_rgb: RGB | None = None
    bg_rgb: RGB | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.exempt or self.status == "pass"

    def as_dict(self) -> dict:
        return {
            "theme": self.theme,
            "fg": self.fg,
            "bg": self.bg,
            "pair": f"{self.fg} on {self.bg}",
            "kind": self.kind,
            "required": self.required,
            "exempt": self.exempt,
            "status": self.status,
            "ratio": round(self.ratio, 3) if self.ratio is not None else None,
            "fg_rgb": [round(v, 1) for v in self.fg_rgb] if self.fg_rgb else None,
            "bg_rgb": [round(v, 1) for v in self.bg_rgb] if self.bg_rgb else None,
            "detail": self.detail,
        }


def _opaque_background(pair: Pair, bg_name: str, tokens: dict[str, str]) -> RGB:
    bg = resolve_token(bg_name, tokens)
    if bg[3] >= 1.0:
        return (bg[0], bg[1], bg[2])
    backdrop_name = pair.composite_over
    if backdrop_name == bg_name:
        backdrop: RGB = (255.0, 255.0, 255.0)
    else:
        base = resolve_token(backdrop_name, tokens)
        backdrop = (
            (base[0], base[1], base[2])
            if base[3] >= 1.0
            else composite_over(base, (255.0, 255.0, 255.0))
        )
    return composite_over(bg, backdrop)


def evaluate_pair(pair: Pair, theme: str, tokens: dict[str, str]) -> Result:
    bg_candidates = pair.bg if isinstance(pair.bg, tuple) else (pair.bg,)
    bg_name = next((name for name in bg_candidates if name in tokens), None)
    missing = []
    if pair.fg not in tokens:
        missing.append(pair.fg)
    if bg_name is None:
        missing.append(" | ".join(bg_candidates))
    if missing:
        return Result(
            theme=theme, fg=pair.fg, bg=bg_name or bg_candidates[0],
            required=pair.required, kind=pair.kind, exempt=pair.exempt,
            status="missing", detail=f"missing token(s): {', '.join(missing)}",
        )
    try:
        bg_rgb = _opaque_background(pair, bg_name, tokens)
        fg_rgba = resolve_token(pair.fg, tokens)
        fg_rgb = composite_over(fg_rgba, bg_rgb) if fg_rgba[3] < 1.0 else (fg_rgba[0], fg_rgba[1], fg_rgba[2])
    except ContrastError as exc:
        return Result(
            theme=theme, fg=pair.fg, bg=bg_name, required=pair.required,
            kind=pair.kind, exempt=pair.exempt, status="error", detail=str(exc),
        )
    ratio = contrast_ratio(fg_rgb, bg_rgb)
    if pair.exempt:
        status = "exempt"
    else:
        status = "pass" if ratio >= pair.required else "fail"
    return Result(
        theme=theme, fg=pair.fg, bg=bg_name, required=pair.required,
        kind=pair.kind, exempt=pair.exempt, status=status, ratio=ratio,
        fg_rgb=fg_rgb, bg_rgb=bg_rgb,
    )


def check_css(css_text: str, pairs: list[Pair] | None = None) -> list[Result]:
    themes = parse_tokens(css_text)
    results: list[Result] = []
    for theme in ("light", "dark"):
        for pair in pairs or PAIRS:
            results.append(evaluate_pair(pair, theme, themes[theme]))
    return results


def check_file(css_path: Path) -> list[Result]:
    return check_css(css_path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _format_table(results: list[Result]) -> str:
    header = f"{'THEME':<6} {'PAIR':<58} {'RATIO':>7} {'REQ':>5}  VERDICT"
    lines = [header, "-" * len(header)]
    for result in results:
        ratio = f"{result.ratio:7.2f}" if result.ratio is not None else "      -"
        verdict = {
            "pass": "PASS",
            "fail": "FAIL",
            "missing": "MISSING",
            "error": "ERROR",
            "exempt": "EXEMPT (reported only)",
        }[result.status]
        if result.detail:
            verdict += f" — {result.detail}"
        lines.append(
            f"{result.theme:<6} {result.fg + ' on ' + result.bg:<58} {ratio} {result.required:5.1f}  {verdict}"
        )
    enforced = [r for r in results if not r.exempt]
    failed = [r for r in enforced if not r.ok]
    lines.append("-" * len(header))
    lines.append(
        f"contrast: {len(enforced) - len(failed)}/{len(enforced)} enforced pairs pass "
        f"({len(failed)} failing/missing), {len(results) - len(enforced)} exempt reported"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail when design-token color pairs miss WCAG contrast minimums."
    )
    parser.add_argument(
        "--css",
        default=str(Path(__file__).resolve().parent.parent / "app" / "static" / "css" / "tokens.css"),
        help="path to tokens.css (default: app/static/css/tokens.css)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    css_path = Path(args.css)
    if not css_path.is_file():
        print(f"contrast_check: CSS file not found: {css_path}", file=sys.stderr)
        return 2
    try:
        results = check_file(css_path)
    except ContrastError as exc:
        print(f"contrast_check: {exc}", file=sys.stderr)
        return 2

    ok = all(result.ok for result in results)
    if args.json:
        payload = {
            "ok": ok,
            "css": str(css_path),
            "results": [result.as_dict() for result in results],
            "failures": [result.as_dict() for result in results if not result.ok],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(results))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
