"""Harness tool-use optimisation locks (2026-12-27 Qwen4 log analysis)."""
from app.agent.session_config import INTENT_CHECK, TOOLS_LIBRARY
from app.agent.tools import DEFAULT_READ_LINES, MAX_SEARCH_HITS, Workspace


def test_search_and_read_defaults_are_capped(tmp_path):
    assert MAX_SEARCH_HITS <= 80
    assert DEFAULT_READ_LINES <= 500
    (tmp_path / "big.py").write_text("\n".join(f"line {i}" for i in range(900)))
    out = Workspace(tmp_path).run("read", {"q": "big.py[1:500]"})
    assert "line 0" in out
    assert "line 899" not in out


def test_search_no_match_hints_next_step(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    assert "(no matches)" in Workspace(tmp_path).run("read", {"q": "search zzz_nope"})


def test_intent_check_is_short():
    assert len(INTENT_CHECK) < 130


def test_library_positional_first_arg():
    assert '"read_file": "path"' in TOOLS_LIBRARY
    assert '"search": "pattern"' in TOOLS_LIBRARY
