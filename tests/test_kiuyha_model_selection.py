"""Kiuyha text-model selection: nextleg default, new5 aux, removed model gone.

The removed model's name is built dynamically so this file contains no
literal match for it — a repo-wide grep for the name must return zero.
"""

import importlib
from pathlib import Path

import app.config as config

ROOT = Path(__file__).resolve().parents[1]
REMOVED = "dm" + "5s2"
REMOVED_FILE = f"kiuyha-tuned-{REMOVED}.onnx"


def test_kiuyha_text_models_exact_tuple():
    assert config.KIUYHA_TEXT_MODELS == (
        "kiuyha-tuned-nextleg.onnx",
        "kiuyha-tuned-new5.onnx",
    )


def test_default_resolution_picks_nextleg(monkeypatch):
    monkeypatch.delenv("MANGA_KIUYHA_MODEL", raising=False)
    try:
        reloaded = importlib.reload(config)
        assert reloaded.KIUYHA_TEXT_MODEL.name == "kiuyha-tuned-nextleg.onnx"
    finally:
        importlib.reload(config)


def test_aux_resolution_picks_new5(monkeypatch, tmp_path):
    from app.detector.kiuyha_detector import AUX_MODEL_NAME, _resolve_aux_model_path

    assert AUX_MODEL_NAME == "kiuyha-tuned-new5.onnx"
    monkeypatch.delenv("MANGA_KIUYHA_AUX_MODEL", raising=False)
    primary = tmp_path / "kiuyha-tuned-nextleg.onnx"
    primary.touch()
    aux = tmp_path / "kiuyha-tuned-new5.onnx"
    aux.touch()
    assert _resolve_aux_model_path(primary) == aux


def test_removed_model_absent_from_manifests_and_tree():
    assert not (ROOT / "models" / REMOVED_FILE).exists()
    scan_roots = [
        ROOT / ".gitignore",
        ROOT / "installer",
        ROOT / "install.sh",
        ROOT / "install.ps1",
        ROOT / "install.bat",
        ROOT / "scripts" / "install.py",
        ROOT / ".github" / "workflows",
    ]
    offenders = []
    for entry in scan_roots:
        files = [entry] if entry.is_file() else sorted(p for p in entry.rglob("*") if p.is_file())
        for path in files:
            try:
                text = path.read_text(encoding="utf-8", errors="strict")
            except (UnicodeDecodeError, OSError):
                continue
            if REMOVED in text.lower():
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []
