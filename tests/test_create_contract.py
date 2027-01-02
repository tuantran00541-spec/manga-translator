"""Standard create contract locks (2026-12-27): one gate, any language,
hints that let the model fix the same tool in its next call."""
import json
import shutil

import pytest

from app.agent import create_contract
from app.agent.session import AgentSessionManager
from app.agent.tools import ToolError, Workspace
from app.ai_providers import PROVIDERS


@pytest.fixture
def session(tmp_path):
    home = tmp_path / "home"; home.mkdir()
    root = tmp_path / "ws"; root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    s = AgentSessionManager(None, home=home).create(
        PROVIDERS["openai"], "k", "m", Workspace(root),
        complete=lambda *a, **k: {"text": "x", "calls": [], "reasoning": "", "usage": {}})
    s._new_request("go")
    return s


def create(s, **args):
    return s._session_tool({"id": "c", "name": "create", "args": args})


def test_normalise_accepts_model_shapes():
    args, notes = create_contract.normalise_create(
        {"name": "x", "script": "def x(): pass", "runtime": "js", "keep": "false",
         "args": '{"a": 1}', "bogus": 1})
    assert args["code"].startswith("def x") and args["language"] == "javascript"
    assert args["keep"] is False and args["args"] == {"a": 1}
    assert any("bogus" in n for n in notes)


def test_validate_args_hints_exact_call():
    schema = {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
              "required": ["path"]}
    bad = create_contract.validate_args("readf", schema, {"paths": "a.py", "limit": "many"})
    assert any("missing required" in b for b in bad)
    assert any("did you mean 'path'" in b for b in bad)
    assert any("must be integer" in b for b in bad)
    hint = create_contract.call_hint("readf", schema, bad)
    assert "[create hint]" in hint and "readf(" in hint and "do not rename" in hint


def test_new_tool_callable_immediately_despite_spec_cap(session):
    # 40 kept tools: the newest must still run by its exact name (the log bug:
    # create succeeded, then Unknown tool, model renamed and retried for rounds).
    for i in range(40):
        create(session, name=f"filler_{i}", code=f"def filler_{i}():\n    return {i}\n")
    out = create(session, name="fresh_tool", code="def fresh_tool():\n    return 'FRESH'\n", args={})
    assert "FRESH" in out and "Unknown tool" not in out, out
    out, ok = session._run_call({"id": "x", "name": "fresh_tool", "args": {}})
    assert ok and "FRESH" in out, out


def test_wrong_args_return_hint_not_traceback(session):
    create(session, name="needs_path", code="def needs_path(path: str, limit: int = 5):\n    return path\n")
    out, ok = session._run_call({"id": "x", "name": "needs_path", "args": {"paths": "a.py"}})
    assert not ok and "[create hint]" in out and "needs_path(" in out, out


def test_syntax_error_hint_names_line_and_same_tool(session):
    with pytest.raises(ToolError) as err:
        create(session, name="broken", code="def broken(:\n    return 1\n", keep=False)
    text = str(err.value)
    assert "line 1" in text and "[create hint]" in text and "do not rename" in text


def test_runtime_error_hint_repairs_same_name(session):
    out = create(session, name="boom", code="def boom():\n    raise ValueError('nope')\n",
                 keep=False, args={})
    assert "ValueError" in out and "[create hint]" in out and "boom" in out, out
    out = create(session, name="boom", code="def boom():\n    return 'FIXED'\n", keep=False, args={})
    assert "FIXED" in out, out


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_javascript_tool_same_contract(session):
    out = create(session, name="js_add", language="javascript",
                 parameters={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                             "required": ["a", "b"]},
                 code="async function js_add(args) { return {sum: args.a + args.b}; }",
                 args={"a": 2, "b": 3})
    assert '"sum":5' in out.replace(" ", ""), out
    out, ok = session._run_call({"id": "x", "name": "js_add", "args": {"a": "two", "b": 3}})
    assert not ok and "[create hint]" in out


def test_shell_tool_same_contract(session):
    out = create(session, name="sh_echo", language="shell",
                 parameters={"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
                 code='echo "shell:$AGENT_ARGS_JSON"',
                 args={"word": "hi"})
    assert "shell:" in out and "hi" in out, out


def test_smoke_args_run_and_label(session):
    out = create(session, name="smoky", code="def smoky():\n    return 'SMOKE'\n", smoke_args={})
    assert "[smoke ok]" in out and "SMOKE" in out, out
    assert session._root().created["smoky"]["contract"] == "create/1"


@pytest.mark.parametrize("language,code", [
    ("rust", 'fn run() -> String { arg_str("word") }'),
    ("powershell", "function run($a) { $a.word }"),
])
def test_rust_powershell_contract_or_missing_runtime_hint(session, language, code):
    exe = create_contract.RUNTIME_EXE[language]
    params = {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}
    if not shutil.which(exe):
        with pytest.raises(ToolError) as err:
            create(session, name=f"{language}_echo", language=language, parameters=params,
                   code=code, args={"word": "hi"})
        text = str(err.value)
        assert "not installed" in text and exe in text and "language='python'" in text
        assert "[create hint]" in text
    else:
        out = create(session, name=f"{language}_echo", language=language, parameters=params,
                     code=code, args={"word": "hi"})
        assert "hi" in out, out
