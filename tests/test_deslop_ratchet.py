from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    spec = importlib.util.spec_from_file_location("deslop_ratchet", ROOT / "scripts" / "deslop_ratchet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_binary(folder: Path, allow_payload: dict, all_payload: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "fake-deslop-please"
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        f"payload = {allow_payload!r} if '--allow' in args else {all_payload!r}\n"
        "print(json.dumps(payload))\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _repo(tmp_path: Path, allow_text: str) -> Path:
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tools").mkdir()
    (repo / "tools" / "deslop-allow.txt").write_text(allow_text, encoding="utf-8")
    return repo


def test_evaluate_payload_clean_new_diagnostic_and_fixed_allowed():
    mod = _load_module()
    clean = {"ok": True, "count": 0, "fixed_allowed": 0, "diagnostics": []}
    ok, lines = mod.evaluate_payload(clean)
    assert ok is True
    assert any("fixed_allowed" in line for line in lines)

    bad = {
        "ok": False, "count": 1, "fixed_allowed": 0,
        "diagnostics": [{
            "lint": "field-leak", "key": "app.x.Y::z",
            "message": "new leak found", "notes": ["first note", "second note"],
        }],
    }
    ok, lines = mod.evaluate_payload(bad)
    text = "\n".join(lines)
    assert ok is False
    assert "field-leak" in text and "app.x.Y::z" in text
    assert "new leak found" in text and "first note" in text

    stale = {"ok": False, "count": 0, "fixed_allowed": 1, "diagnostics": []}
    ok, lines = mod.evaluate_payload(
        stale,
        stale_entries=[{"lint": "field-leak", "key": "app.old.Gone::x", "reason": "was fixed"}],
    )
    text = "\n".join(lines)
    assert ok is False
    assert "app.old.Gone::x" in text
    assert "stale" in text.lower() or "fixed" in text.lower()


def test_update_allow_file_preserves_reasons_and_flags_new_keys(tmp_path):
    mod = _load_module()
    path = tmp_path / "allow.txt"
    path.write_text(
        "# header\n"
        "# reason: keep this reason\n"
        "field-leak app.a.B::c\n"
        "# reason: stale entry\n"
        "module-cycle x,y\n",
        encoding="utf-8",
    )
    diagnostics = [
        {"lint": "field-leak", "key": "app.a.B::c", "message": "m"},
        {"lint": "long-file", "key": "app/new.py", "message": "m"},
    ]
    missing = mod.update_allow_file(path, diagnostics)
    assert missing == [("long-file", "app/new.py")]
    entries = mod.parse_allow(path.read_text(encoding="utf-8"))
    reasons = {(entry["lint"], entry["key"]): entry["reason"] for entry in entries}
    assert reasons[("field-leak", "app.a.B::c")] == "keep this reason"
    assert reasons[("long-file", "app/new.py")] == "TODO"
    assert ("module-cycle", "x,y") not in reasons
    assert "module-cycle x,y" not in path.read_text(encoding="utf-8")


def test_ratchet_cli_clean_new_diagnostic_and_stale_allow(tmp_path, capsys):
    mod = _load_module()
    allow_text = "# reason: known\nfield-leak app.a::b\n"
    repo = _repo(tmp_path, allow_text)
    clean = {"ok": True, "count": 0, "fixed_allowed": 0, "diagnostics": []}
    fake_clean = _fake_binary(tmp_path / "clean", clean, clean)
    assert mod.main(["--bin", str(fake_clean)], repo_root=repo) == 0
    assert "fixed_allowed" in capsys.readouterr().out

    bad_payload = {
        "ok": False, "count": 1, "fixed_allowed": 0,
        "diagnostics": [{
            "lint": "field-leak", "key": "app.new.Leak::field",
            "message": "brand new leak", "notes": ["note one", "note two"],
        }],
    }
    fake_bad = _fake_binary(tmp_path / "bad", bad_payload, bad_payload)
    assert mod.main(["--bin", str(fake_bad)], repo_root=repo) == 1
    output = capsys.readouterr().out
    assert "app.new.Leak::field" in output and "brand new leak" in output and "note one" in output

    allow_only = {"ok": False, "count": 0, "fixed_allowed": 1, "diagnostics": []}
    all_diags = {
        "ok": False, "count": 1, "fixed_allowed": 0,
        "diagnostics": [{"lint": "field-leak", "key": "app.a::b", "message": "still here", "notes": []}],
    }
    repo2 = _repo(tmp_path / "stale_repo", "# reason: known\nfield-leak app.a::b\nfield-leak app.gone::x\n")
    fake_stale = _fake_binary(tmp_path / "stale", allow_only, all_diags)
    assert mod.main(["--bin", str(fake_stale)], repo_root=repo2) == 1
    output = capsys.readouterr().out
    assert "app.gone::x" in output
    assert "fixed_allowed" in output
