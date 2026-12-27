"""The standard ``create`` contract.

One gate for every model-written tool, whatever language the body is in:
normalised input, a fixed run frame (JSON args in, text/JSON result out,
``tools.*`` / ``agent-tool`` for harness tools), and errors that tell the
model exactly how to fix the same tool in its next call instead of
guessing or renaming it.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess

CONTRACT = "create/1"
LANGUAGES = ("python", "javascript", "shell", "rust", "powershell")
RUNTIME_EXE = {"javascript": "node", "shell": "bash", "rust": "rustc", "powershell": "pwsh"}
_ALIASES = {"py": "python", "python3": "python", "js": "javascript", "node": "javascript",
            "nodejs": "javascript", "sh": "shell", "bash": "shell", "zsh": "shell",
            "rs": "rust", "pwsh": "powershell", "ps": "powershell", "ps1": "powershell"}
_FIELDS = {"name", "description", "parameters", "code", "args", "keep", "kind", "scope",
           "language", "returns", "timeout_s", "smoke_args"}
_FIELD_ALIASES = {"runtime": "language", "lang": "language", "script": "code", "source": "code",
                  "input_schema": "parameters", "schema": "parameters", "output_schema": "returns",
                  "output": "returns", "test_args": "smoke_args", "timeout": "timeout_s"}
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
          "array": list, "object": dict}


def _maybe_json(value):
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _maybe_bool(value):
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no"):
        return value.strip().lower() in ("true", "yes")
    return value


def normalise_create(args: dict) -> tuple[dict, list[str]]:
    """Accept the shapes models actually send; report what was bent."""
    out, notes = {}, []
    for key, value in (args or {}).items():
        target = _FIELD_ALIASES.get(key, key)
        if target not in _FIELDS:
            notes.append(f"ignored unknown field {key!r}")
            continue
        if target != key:
            notes.append(f"{key} read as {target}")
        out[target] = value
    for key in ("parameters", "returns", "args", "smoke_args"):
        if key in out:
            bent = _maybe_json(out[key])
            if bent is not out[key]:
                notes.append(f"{key} parsed from a JSON string")
            out[key] = bent
    if "keep" in out:
        out["keep"] = _maybe_bool(out["keep"])
    lang = str(out.get("language") or "python").strip().lower()
    out["language"] = _ALIASES.get(lang, lang)
    return out, notes


def normalise_name(asked: str, code: str = "") -> str:
    name = re.sub(r"[^a-z0-9_]+", "_", str(asked or "").lower()).strip("_")[:41]
    if name and not name[0].isalpha():
        name = f"t_{name}"[:41]
    if not name:
        found = re.search(r"(?:def|function)\s+([A-Za-z_]\w*)\s*\(", code or "")
        name = re.sub(r"[^a-z0-9_]+", "_", found.group(1).lower()).strip("_")[:41] if found else ""
    return name


def example_args(schema: dict | None) -> dict:
    props = (schema or {}).get("properties") or {}
    sample = {"string": "text", "integer": 1, "number": 1.5, "boolean": True,
              "array": [], "object": {}}
    return {k: sample.get((v or {}).get("type"), "text") for k, v in props.items()}


def validate_args(name: str, schema: dict | None, args) -> list[str]:
    """Subset JSON-schema check with model-fixable messages."""
    if not isinstance(args, dict):
        return [f"arguments must be a JSON object, got {type(args).__name__}"]
    schema = schema or {}
    props = schema.get("properties") or {}
    problems = []
    for key in schema.get("required") or []:
        if key not in args:
            problems.append(f"missing required argument {key!r}")
    if props and schema.get("additionalProperties") is not True:
        for key in args:
            if key not in props:
                near = [p for p in props if p.lower() == key.lower()] or \
                       [p for p in props if key.lower() in p.lower() or p.lower() in key.lower()]
                problems.append(f"unknown argument {key!r}; {name} takes "
                                f"{', '.join(props) or 'no arguments'}"
                                + (f" (did you mean {near[0]!r}?)" if near else ""))
    for key, value in args.items():
        spec = props.get(key) or {}
        kind = spec.get("type")
        if kind in _TYPES and value is not None:
            ok = isinstance(value, _TYPES[kind]) and not (kind in ("integer", "number") and isinstance(value, bool))
            if not ok:
                problems.append(f"argument {key!r} must be {kind}, got {type(value).__name__} {value!r:.60}")
        if spec.get("enum") and value not in spec["enum"]:
            problems.append(f"argument {key!r} must be one of {spec['enum']}, got {value!r:.60}")
    return problems


def call_hint(name: str, schema: dict | None, problems: list[str]) -> str:
    return (f"[create hint] {name} was not run: " + "; ".join(problems) + ".\n"
            f"Call it exactly like: {name}({', '.join(f'{k}={v!r}' for k, v in example_args(schema).items())}) "
            f"— as a tool call with those argument names, or tools.{name}(...) inside create. "
            "Fix the call, do not rename or recreate the tool.")


def fix_hint(name: str, language: str, detail: str = "") -> str:
    return (f"\n[create hint] Fix this same tool in your next call — do not rename it and do not "
            f"start a new one: create(name={name!r}, language={language!r}, code=<full corrected code>, "
            f"args=<same arguments>) re-runs it immediately. {detail}".rstrip())


def find_exe(language: str) -> str | None:
    """Resolve the runtime executable, avoiding the broken Windows System32 WSL bash stub."""
    import os
    exe = RUNTIME_EXE.get(language)
    if not exe:
        return None
    if os.name == "nt" and language == "shell":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        ):
            if os.path.isfile(candidate):
                return candidate
        found = shutil.which("bash")
        if found and "system32" not in found.lower() and "windowsapps" not in found.lower():
            return found
        return None
    return shutil.which(exe)


def syntax_problem(name: str, language: str, code: str) -> str | None:
    """Static smoke: compile/check the body in its own language."""
    if language == "python":
        try:
            compile(code, f"{name}.py", "exec")
        except SyntaxError as exc:
            lines = code.splitlines()
            excerpt = lines[exc.lineno - 1].strip() if exc.lineno and exc.lineno <= len(lines) else ""
            return (f"Syntax error at line {exc.lineno}, column {exc.offset}: {exc.msg}"
                    + (f"\n  line {exc.lineno}: {excerpt}" if excerpt else ""))
        return None
    exe = find_exe(language)
    suffix = {"javascript": ".js", "shell": ".sh", "rust": ".rs", "powershell": ".ps1"}[language]
    if not exe:
        hint_exe = RUNTIME_EXE[language]
        return (f"{language} runtime {hint_exe!r} is not installed on this machine, so this tool cannot run here yet. "
                f"Install {hint_exe}, or resend the same create with language='python' (always available), "
                "'javascript'/'shell' if present — keep the same name, parameters and args, only the body changes.")
    import os
    import tempfile
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(frame(name, language, code, {}, "agent-tool")[1]
                     if language in ("rust", "powershell") else code)
        if language == "rust":
            argv = [exe, "--edition=2021", "-C", "opt-level=0", path, "-o", path + ".bin"]
        elif language == "powershell":
            argv = [exe, "-NoProfile", "-Command",
                    "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('"
                    + path + "',[ref]$null,[ref]$e); "
                    "if ($e) { $e | ForEach-Object { $_.Message }; exit 1 }"]
        else:
            argv = [exe, "--check" if language == "javascript" else "-n", path]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"could not syntax-check {language} code: {exc}"
    finally:
        for extra in (path, path + ".bin"):
            try:
                os.unlink(extra)
            except OSError:
                pass
    if done.returncode:
        text = (done.stderr or done.stdout or "").strip()
        text = re.sub(re.escape(path), f"{name}{suffix}", text)
        return f"Syntax error in {language} code:\n{text[-1200:]}"
    return None


def frame(name: str, language: str, code: str, args: dict, agent_tool: str) -> tuple[str, str]:
    """Return (filename, framed source) for a non-Python body.

    Frame contract: ``args`` is the JSON argument object; harness tools are
    reachable as ``tools.<name>(obj)`` (JS), ``agent_tool(tool, json)`` (Rust),
    ``agent-tool <name> '<json>'`` (shell/PowerShell); the return value or
    stdout is the result (JSON when it parses as JSON).
    """
    payload = json.dumps(args, ensure_ascii=False, default=str, separators=(",", ":"))
    if language == "javascript":
        head = (
            "const {execFileSync: _execFileSync} = require('child_process');\n"
            f"const args = {payload};\n"
            f"const _bin = {json.dumps(agent_tool)};\n"
            "const _winCmd = process.platform === 'win32' && /\\.(cmd|bat)$/i.test(_bin);\n"
            "const _winQ = (s) => '\"' + String(s).replace(/(\\\\*)(\")/g, '$1$1\\\\\"').replace(/(\\\\+)$/, '$1$1') + '\"';\n"
            "const tools = new Proxy({}, {get: (_, tool) => (a = {}) => {\n"
            "  const _argv = [String(tool), JSON.stringify(a)];\n"
            "  const out = _winCmd\n"
            "    ? _execFileSync(process.env.ComSpec || 'cmd.exe',\n"
            "        ['/d', '/s', '/c', '\"' + [_bin, ..._argv].map(_winQ).join(' ') + '\"'],\n"
            "        {encoding: 'utf8', windowsVerbatimArguments: true})\n"
            "    : _execFileSync(_bin, _argv, {encoding: 'utf8'});\n"
            "  try { return JSON.parse(out); } catch { return out.trim(); } }});\n")
        tail = (
            "\n;(async () => {\n"
            f"  const fn = (typeof {name} === 'function' && {name}) || (typeof run === 'function' && run)"
            " || (typeof main === 'function' && main) || null;\n"
            "  if (fn) { const r = await fn(args, tools);"
            " if (r !== undefined) console.log(typeof r === 'string' ? r : JSON.stringify(r)); }\n"
            "})().catch(e => { console.error(e && e.stack || e); process.exit(1); });\n")
        return f"{name}.js", head + code + tail
    if language == "rust":
        helpers = (
            "#[allow(unused_imports)]\nuse std::process::Command;\n"
            f"#[allow(dead_code)]\nfn args_json() -> String {{ {json.dumps(payload)}.to_string() }}\n"
            "#[allow(dead_code)]\nfn arg_str(key: &str) -> String {\n"
            "    let text = args_json();\n"
            '    let needle = format!("\\"{}\\":\\"", key);\n'
            "    match text.split(&needle).nth(1) {\n"
            '        Some(rest) => rest.split(\'"\').next().unwrap_or("").to_string(),\n'
            "        None => String::new(),\n    }\n}\n"
            "#[allow(dead_code)]\nfn agent_tool(tool: &str, json: &str) -> String {\n"
            f"    let out = Command::new({json.dumps(agent_tool)}).args([tool, json]).output().expect(\"agent-tool\");\n"
            "    String::from_utf8_lossy(&out.stdout).trim().to_string()\n}\n")
        if re.search(r"fn\s+main\s*\(", code):
            return f"{name}.rs", helpers + code + "\n"
        entry = name if re.search(rf"fn\s+{re.escape(name)}\s*\(", code) else \
            ("run" if re.search(r"fn\s+run\s*\(", code) else "main")
        tail = f'\nfn main() {{ println!("{{}}", {entry}()); }}\n' if entry != "main" else "\n"
        return f"{name}.rs", helpers + code + tail
    if language == "powershell":
        head = (f"$ArgsJson = {json.dumps(payload)}\n"
                "$ToolArgs = $ArgsJson | ConvertFrom-Json\n"
                f"function agent-tool {{ & {agent_tool!r} @args }}\n")
        tail = ("\n$__fn = Get-Command " + name + " -ErrorAction SilentlyContinue; "
                "if (-not $__fn) { $__fn = Get-Command run -ErrorAction SilentlyContinue }; "
                "if (-not $__fn) { $__fn = Get-Command main -ErrorAction SilentlyContinue }; "
                "if ($__fn) { $__r = & $__fn $ToolArgs; "
                "if ($null -ne $__r) { if ($__r -is [string]) { $__r } "
                "else { $__r | ConvertTo-Json -Compress -Depth 10 } } }\n")
        return f"{name}.ps1", head + code + tail
    head = (f"AGENT_ARGS_JSON={json.dumps(payload)}\n"
            "export AGENT_ARGS_JSON\n"
            f"agent_tool() {{ {agent_tool!r} \"$@\"; }}\n")
    return f"{name}.sh", head + code + "\n"
