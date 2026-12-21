from __future__ import annotations

import ast
from pathlib import Path


def _imported_modules(relative_path: str) -> set[str]:
    path = Path(relative_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if base:
                imported.add(base)
            for alias in node.names:
                imported.add(f"{base}.{alias.name}" if base else alias.name)
    return imported


def test_ocr_identity_does_not_import_visual_metadata():
    assert "app.ocr.visual_metadata" not in _imported_modules("app/ocr/identity.py")


def test_ocr_color_profile_helpers_are_reexported():
    from app.ocr import color_profile, visual_metadata

    for name in (
        "RAW_COLOR_SAMPLE_VERSION",
        "has_raw_color_profile",
        "has_manual_color_profile",
        "normalize_color_profile",
        "set_source_color",
    ):
        assert getattr(visual_metadata, name) is getattr(color_profile, name)
    sample = {"fill": "#abcdef", "source": "manual", "lab_span": 12.34}
    assert visual_metadata.normalize_color_profile(sample) == color_profile.normalize_color_profile(sample)


def test_render_font_metrics_does_not_import_visual_font_matcher():
    assert "app.render.visual_font_matcher" not in _imported_modules("app/render/font_metrics.py")


def test_harvest_and_zero_font_do_not_import_visual_font_matcher():
    for path in ("app/render/harvest_font.py", "app/render/zero_font.py"):
        assert "app.render.visual_font_matcher" not in _imported_modules(path)


def test_render_font_helpers_are_reexported_and_rank_fallbacks_is_injectable():
    from app.render import font_profiles, source_ink, visual_font_matcher

    assert visual_font_matcher.source_ink is source_ink.source_ink
    for name in ("font_profile", "ink_profile", "similar_profiles"):
        assert getattr(visual_font_matcher, name) is getattr(font_profiles, name)
    profiles = {"primary": (0.6, 0.4, 0.05), "similar": (0.61, 0.41, 0.05), "other": (0.9, 0.6, 0.1)}
    assert font_profiles.rank_fallbacks(
        "primary", ["other", "similar"], profile_fn=lambda path: profiles[path]
    ) == ["similar", "other"]
