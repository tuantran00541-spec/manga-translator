"""Contrast gate tests: color math units + the real tokens.css contract.

The integration test is intentionally test-first: it fails loudly while
any frozen token pair is missing from tokens.css, and passes only when
every enforced pair meets its WCAG minimum in both themes.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKENS_CSS = ROOT / "app/static/css/tokens.css"


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "contrast_check", ROOT / "scripts/contrast_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves the module through sys.modules during class creation.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cc = _load_checker()


# ---------------------------------------------------------------------------
# Color math units (known WCAG values)
# ---------------------------------------------------------------------------

def test_black_on_white_is_21_to_1():
    assert cc.contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0, abs=0.01)


def test_identical_colors_are_1_to_1():
    assert cc.contrast_ratio((128, 128, 128), (128, 128, 128)) == pytest.approx(1.0)


def test_777_on_white_is_about_4_48():
    # #777777 is the canonical "just under AA" gray: 4.48:1 on white.
    ratio = cc.contrast_ratio((0x77, 0x77, 0x77), (255, 255, 255))
    assert ratio == pytest.approx(4.48, abs=0.02)


def test_relative_luminance_endpoints():
    assert cc.relative_luminance((255, 255, 255)) == pytest.approx(1.0)
    assert cc.relative_luminance((0, 0, 0)) == pytest.approx(0.0)


def test_contrast_ratio_is_symmetric():
    a, b = (37, 99, 235), (255, 255, 255)
    assert cc.contrast_ratio(a, b) == pytest.approx(cc.contrast_ratio(b, a))


# ---------------------------------------------------------------------------
# Color parsing / resolution units
# ---------------------------------------------------------------------------

def test_hex_and_rgba_parsing():
    assert cc.parse_color("#fff", {}) == (255.0, 255.0, 255.0, 1.0)
    assert cc.parse_color("#2563eb", {}) == (37.0, 99.0, 235.0, 1.0)
    assert cc.parse_color("rgba(22, 163, 74, 0.12)", {}) == (22.0, 163.0, 74.0, 0.12)
    assert cc.parse_color("transparent", {}) == (0.0, 0.0, 0.0, 0.0)


def test_color_mix_opaque_midpoint():
    mixed = cc.parse_color("color-mix(in srgb, #000000 50%, #ffffff)", {})
    assert mixed[:3] == pytest.approx((127.5, 127.5, 127.5))
    assert mixed[3] == pytest.approx(1.0)


def test_color_mix_with_transparent_yields_alpha():
    # color-mix(in srgb, #000 76%, transparent) is rgba(0, 0, 0, 0.76).
    mixed = cc.parse_color("color-mix(in srgb, #000000 76%, transparent)", {})
    assert mixed[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert mixed[3] == pytest.approx(0.76)


def test_color_mix_omitted_percentage_takes_remainder():
    mixed = cc.parse_color("color-mix(in srgb, #ffffff 97%, #000000)", {})
    assert mixed[:3] == pytest.approx((247.35, 247.35, 247.35))


def test_var_chain_and_nested_var_in_color_mix():
    tokens = {
        "--text-primary": "#000000",
        "--text-quiet": "color-mix(in srgb, var(--text-primary) 65%, transparent)",
        "--alias": "var(--text-quiet)",
    }
    resolved = cc.resolve_token("--alias", tokens)
    assert resolved[:3] == pytest.approx((0.0, 0.0, 0.0))
    assert resolved[3] == pytest.approx(0.65)


def test_var_fallback_and_circular_detection():
    assert cc.parse_color("var(--nope, #ffffff)", {}) == (255.0, 255.0, 255.0, 1.0)
    with pytest.raises(cc.ContrastError):
        cc.parse_color("var(--a)", {"--a": "var(--b)", "--b": "var(--a)"})
    with pytest.raises(cc.ContrastError):
        cc.parse_color("var(--undefined)", {})


def test_composite_over_background():
    # 58% black over white is the effective --text-muted of the light theme.
    effective = cc.composite_over((0.0, 0.0, 0.0, 0.58), (255.0, 255.0, 255.0))
    assert effective == pytest.approx((107.1, 107.1, 107.1))


def test_parse_tokens_dark_inherits_light():
    css = """
    :root { --surface-app: #ffffff; --text-primary: #000000; }
    :root[data-resolved-theme="dark"] { --surface-app: #000000; }
    @media (max-width: 720px) { :root { --text-primary: #ff0000; } }
    """
    themes = cc.parse_tokens(css)
    assert themes["light"]["--surface-app"] == "#ffffff"
    assert themes["dark"]["--surface-app"] == "#000000"
    # Dark inherits tokens it does not override; @media blocks are ignored.
    assert themes["dark"]["--text-primary"] == "#000000"
    assert themes["light"]["--text-primary"] == "#000000"


def test_soft_background_accepts_muted_alias():
    css = """
    :root {
      --surface-app: #ffffff;
      --success-muted: rgba(22, 163, 74, 0.12);
      --on-success-muted: #14532d;
    }
    """
    pair = cc.Pair("--on-success-muted", ("--success-soft", "--success-muted"))
    result = cc.evaluate_pair(pair, "light", cc.parse_tokens(css)["light"])
    assert result.bg == "--success-muted"
    assert result.status == "pass"


def test_missing_token_fails_loudly():
    css = ":root { --surface-app: #ffffff; }"
    pair = cc.Pair("--on-info", "--info")
    result = cc.evaluate_pair(pair, "light", cc.parse_tokens(css)["light"])
    assert result.status == "missing"
    assert not result.ok
    assert "--on-info" in result.detail and "--info" in result.detail


def test_disabled_text_is_exempt_but_reported():
    css = """
    :root {
      --surface-app: #ffffff;
      --text-disabled: color-mix(in srgb, #000000 38%, transparent);
    }
    """
    pair = cc.Pair("--text-disabled", "--surface-app", exempt=True)
    result = cc.evaluate_pair(pair, "light", cc.parse_tokens(css)["light"])
    assert result.status == "exempt"
    assert result.ok  # reported, never fails the gate
    assert result.ratio is not None and result.ratio < 4.5


# ---------------------------------------------------------------------------
# The real tokens.css contract
# ---------------------------------------------------------------------------

def test_real_tokens_meet_every_contrast_pair():
    results = cc.check_file(TOKENS_CSS)
    failures = [r for r in results if not r.ok]
    assert not failures, "contrast failures:\n" + "\n".join(
        f"  [{r.theme}] {r.fg} on {r.bg}: {r.status}"
        + (f" ratio={r.ratio:.2f} required={r.required}" if r.ratio is not None else "")
        + (f" ({r.detail})" if r.detail else "")
        for r in failures
    )


def test_real_tokens_cover_both_themes_and_all_pairs():
    results = cc.check_file(TOKENS_CSS)
    enforced = [r for r in results if not r.exempt]
    # 27 enforced pairs x 2 themes; 4 exempt --text-disabled reports x 2.
    assert len(enforced) == 54
    assert len(results) == 62
    assert {r.theme for r in results} == {"light", "dark"}


def test_cli_exit_code_matches_gate_verdict():
    assert cc.main(["--css", str(TOKENS_CSS)]) == 0
