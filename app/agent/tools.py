from __future__ import annotations

import ast
import base64
import difflib
import fnmatch
import json
import os
from pathlib import Path
import re
import time
import tempfile
import stat
import unicodedata

import regex as regex_module
import requests

from app.agent import gitguard, process, webread, websearch
from app.downloader.http import read_response_limited, safe_get

BROAD_FOLDERS = {"/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/var", "/boot", "/dev", "/proc", "/sys", "/opt", "/root", "/home", "/Users",
                 "/System", "/Library", "/Applications", "/private", "/mnt", "/media"}
WIN_BROAD_FOLDERS = {
    os.path.normcase(os.environ.get("SystemRoot", r"C:\Windows")),
    os.path.normcase(os.environ.get("ProgramFiles", r"C:\Program Files")),
    os.path.normcase(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
    os.path.normcase(os.environ.get("ProgramData", r"C:\ProgramData")),
    os.path.normcase(str(Path.home().parent)),
}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
ROOT_SKIP_DIRS = {"data", "models", "logs"}
MAX_READ_LINES = 2000
DEFAULT_READ_LINES = 500
MAX_OUTPUT_CHARS = 20_000
MAX_SEARCH_HITS = 80
MAX_LIST_ENTRIES = 500
MAX_SEARCH_FILE_BYTES = 1_000_000
MAX_FETCH_BYTES = 5_000_000
MAX_DOWNLOAD_BYTES = 50_000_000
MAX_IMAGE_BYTES = 4_000_000
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
SYMBOL_LINE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:(?:public|private|protected|static|final|abstract|pub|override)\s+)*"
                         r"(def|class|function|func|fn|struct|enum|interface|trait|type|impl|module|object)\s+\*?([A-Za-z_$][\w$]*)")
COMMAND_TIMEOUT = 120
DEFAULT_UNSET_TIMEOUT = 30
MAX_COMMAND_TIMEOUT = 1800

KIND = {"read": "read", "write": "edit", "browser": "net", "list_dir": "read", "read_file": "read", "symbols": "read", "view_image": "read", "search": "read", "glob": "read", "write_file": "edit",
        "edit_file": "edit", "run_command": "exec", "web_fetch": "net", "web_search": "net", "web_download": "edit"}

SPECS = [
    {"name": "read", "description": (
        "Read files, line slices, file listings, outlines, code search, or web search/fetch in one call. "
        "Pass q as: 'a.py' (full file), 'a.py, b.py' (multiple files), "
        "'a.py:120' or 'a.py 120' or 'a.py[120]' (lines 1-120), 'a.py[120:300]' (lines 120-300), "
        "'a.py[-80:]' (last 80 lines), 'a.py[1:40, 200:260]' (multiple slices), "
        "'outline a.py' (functions/classes with line numbers), "
        "'all [dir] [-<pattern> ...]' (all files with line/size counts; e.g. 'all app -tests -*.png'), "
        "'search <name_or_regex> [in:dir] [-<pattern>]' (definitions first + references with context), "
        "'web <query> [recent:day|week|month|year]' (web search), or "
        "'web <url> [find:<term>] [offset:<n>]' (fetch web page as Markdown)."
    ),
     "parameters": {"type": "object", "properties": {
         "q": {"type": "string", "description": "Compact read query, e.g. 'app/main.py[1:120]', 'a.py, b.py', 'all -tests', 'outline app/main.py', 'search compact in:app/agent', 'web fastapi streaming', 'web https://example.com'."},
         "paths": {"type": "array", "items": {"type": "string"}, "description": "Optional list of file specs."},
         "lines": {"type": "string", "description": "Optional line range for path(s), e.g. '120', '120:300', '-80:', '1:40,200:260'."},
         "max_chars": {"type": "integer", "description": "Optional output cap (default 32000, max 120000)."}}}},
    {"name": "write", "description": (
        "Create, edit, move/rename, or delete one or multiple files: validates all targets before writing (all-or-nothing), "
        "saves checkpoints for /undo, and runs post-write syntax check. "
        "Single file: pass path + (old & new, or edits=[{old,new}], or path='a.py[10:15]' + new, or content for create/overwrite, or move='new/path.py', or delete=true). "
        "Multiple files: pass files=[{path, old, new}, {path, content}, {path, move}, {path, delete: true}, ...]. "
        "Supports replace_all=true and optional expect_lines when overwriting content."
    ),
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": "File path (optionally with line range like 'app/main.py[10:15]')."},
         "old": {"type": "string", "description": "Exact text to replace (alias: old_text)."},
         "new": {"type": "string", "description": "Replacement text (alias: new_text)."},
         "old_text": {"type": "string"},
         "new_text": {"type": "string"},
         "content": {"type": "string", "description": "Full file content to create or overwrite."},
         "expect_lines": {"type": "integer", "description": "Optional current line count guard when overwriting an existing file with content."},
         "edits": {"type": "array", "items": {"type": "object"}, "description": "Multiple {old, new} replacements in one file."},
         "replace_all": {"type": "boolean"},
         "move": {"type": "string", "description": "Destination path to move/rename the file without re-emitting its content."},
         "delete": {"type": "boolean", "description": "Delete the file (checkpointed for /undo)."},
         "files": {"type": "array", "items": {"type": "object"}, "description": "Batch of file operations: each {path, old/new | edits | content | move | delete}."}}}},
    {"name": "browser", "description": (
        "Interactive Chrome browser returning pages as compact Markdown with element refs (@e1, @e2...). "
        "Pass q as: 'open <url> [visible|headless]' (or '<url>'), 'click @e3', 'hover @e3', 'type @e1 <text> [--enter]', "
        "'select @e4 <option>', 'scroll down|up|top|bottom|@eN', 'press <Key>', 'tabs', 'tab <n>', 'wait <ms>', 'back', 'forward', 'reload', 'snap [full]', or 'close'."
    ),
     "parameters": {"type": "object", "required": ["q"], "properties": {
         "q": {"type": "string", "description": "Browser command, e.g. 'open https://example.com', 'click @e3', 'type @e1 hello --enter', 'scroll down'."}}}},
    {"name": "list_dir", "description": "List what a folder holds, depth 1 to 4.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "depth": {"type": "integer", "description": "1 to 4"}}}},
    {"name": "read_file", "description": "Read a text file with line numbers. offset is 1-based (default 1), limit defaults to 500 lines; the tail says the next offset when more remains. Prefer symbols/search first, then read the exact range.",
     "parameters": {"type": "object", "required": ["path"], "properties": {
         "path": {"type": "string"}, "offset": {"type": "integer", "description": "1-based first line"},
         "limit": {"type": "integer", "description": "lines to read, default 500, max 2000"}}}},
    {"name": "symbols", "description": "List a file's classes and functions, or find where a name is defined.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string"}}}},
    {"name": "view_image", "description": "Look at an image file.",
     "parameters": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
    {"name": "search", "description": "Search files for a regular expression, file:line rows, capped at 80 hits. Narrow path/glob first; files_only lists per-file counts; context adds that many lines around each hit.",
     "parameters": {"type": "object", "required": ["pattern"], "properties": {
         "pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}, "ignore_case": {"type": "boolean"},
         "context": {"type": "integer"}, "files_only": {"type": "boolean"}}}},
    {"name": "glob", "description": "Find files whose path matches a pattern, newest first.",
     "parameters": {"type": "object", "required": ["pattern"], "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}}},
    {"name": "write_file", "description": "Create a file or replace all of its content.",
     "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
    {"name": "edit_file", "description": "Change a file by replacing old_text with new_text; old_text must match one place unless replace_all is set. edits applies several replacements in order.",
     "parameters": {"type": "object", "required": ["path"], "properties": {
         "path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"},
         "replace_all": {"type": "boolean"},
         "edits": {"type": "array", "items": {"type": "object", "required": ["old_text", "new_text"], "properties": {
             "old_text": {"type": "string"}, "new_text": {"type": "string"}}}}}}},
    {"name": "run_command", "description": "Run a shell command and return its output and exit code. Every other harness tool "
                                            "(skills, helper agents, web, MCP, created tools, branch, adopt) is also a shell command, "
                                            "`<name> key=value ...`, that prints its result; `agent-tool --help` lists them.",
     "parameters": {"type": "object", "required": ["command"], "properties": {
         "command": {"type": "string"}, "timeout": {"type": "integer", "description": "Seconds, at most 1800. Defaults to 30s when omitted; if still running after 30s it moves to background so you can inspect or set an explicit timeout."},
         "background": {"type": "boolean", "description": "Start it and return a job id at once; read it with job_output, stop it with job_stop."},
         "tty": {"type": "boolean", "description": "With background: run it on a terminal so job_input can type into it."}}}},
    {"name": "web_fetch", "description": "Fetch a web page as Markdown; offset reads further, find returns the matching lines.",
     "parameters": {"type": "object", "required": ["url"], "properties": {
         "url": {"type": "string"}, "max_chars": {"type": "integer"}, "offset": {"type": "integer"}, "find": {"type": "string"}}}},
    {"name": "web_search", "description": "Search the web.",
     "parameters": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string"}, "count": {"type": "integer"}, "recency": {"type": "string", "enum": ["day", "week", "month", "year"]}}}},
    {"name": "web_download", "description": "Download a file from the web into the workspace.",
     "parameters": {"type": "object", "required": ["url", "path"], "properties": {"url": {"type": "string"}, "path": {"type": "string"}}}},
]


class ToolError(Exception):
    pass


LOOSE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def _loose(line: str, level: int) -> str:
    line = unicodedata.normalize("NFKC", line).translate(LOOSE).rstrip()
    return line.strip() if level == 2 else line


def _replace(text: str, old: str, new: str, replace_all: bool, where: str = "") -> tuple[str, int]:
    count = text.count(old) if old else 0
    if count == 1 or (count > 1 and replace_all):
        return text.replace(old, new), count
    if count > 1:
        raise ToolError(f"{where}old_text matches {count} places; add more surrounding lines or set replace_all")
    lines = text.splitlines(keepends=True)
    want = old.strip("\r\n").splitlines()
    for level in (1,):
        wanted = [_loose(line, level) for line in want]
        have = [_loose(line, level) for line in lines]
        hits = [i for i in range(len(lines) - len(wanted) + 1) if wanted and have[i:i + len(wanted)] == wanted]
        if len(hits) == 1:
            start, end = hits[0], hits[0] + len(wanted)
            ending = "\r\n" if lines[end - 1].endswith("\r\n") else "\n" if lines[end - 1].endswith("\n") else ""
            body = new.strip("\r\n")
            replacement = (body.replace("\n", "\r\n") if ending == "\r\n" else body) + (ending if body or not ending else "")
            return "".join(lines[:start]) + replacement + "".join(lines[end:]), 1
        if len(hits) > 1:
            raise ToolError(f"{where}old_text matches {len(hits)} places once spacing is ignored; add more surrounding lines")
    raise ToolError(f"{where}old_text was not found; read the file again and copy it exactly" + _closest(lines, want))


def _atomic_write_text(path: Path, text: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _closest(lines: list[str], want: list[str]) -> str:
    if not want or len(lines) > 20_000:
        return ""
    size, target, best = len(want), "\n".join(line.strip() for line in want), (0.0, 0)
    for i in range(0, max(1, len(lines) - size + 1)):
        ratio = difflib.SequenceMatcher(None, target, "\n".join(line.strip() for line in lines[i:i + size])).quick_ratio()
        if ratio > best[0]:
            best = (ratio, i)
    if best[0] < 0.6:
        return ""
    start = best[1]
    snippet = "".join(lines[start:start + size]).rstrip("\n")
    return f". The closest text is at lines {start + 1}-{start + size}:\n{snippet[:1500]}"


def _checkers() -> dict:
    found = {".py": ast.parse, ".json": json.loads}
    try:
        import tomllib
        found[".toml"] = tomllib.loads
    except ImportError:
        pass
    try:
        import yaml
        found[".yaml"] = found[".yml"] = lambda text: list(yaml.safe_load_all(text))
    except ImportError:
        pass
    return found


CHECKERS = _checkers()


SHELL_HINTS = ((re.compile(r"^(cat|head|tail|less|more)\s+[^|<>;&]*$"), "read", "read(q='path[start:end]') shows the file with line numbers and marks it read for write"),
               (re.compile(r"^(grep\s+(-\w*r|--recursive)|rg\s|ag\s|ack\s)"), "read", "read(q='search <pattern> [in:dir]') searches the project, skips ignored folders, and lists file:line"),
               (re.compile(r"^find\s.*-i?name\b"), "read", "read(q='all [dir] [-<exclude>]') lists project files while skipping ignored folders"),
               (re.compile(r"^(curl|wget)\s.*https?://"), "read", "read(q='web <url>') fetches a URL as Markdown, marks it untrusted web content, and supports slicing"),
               (re.compile(r"^(sed|perl)\s+(-\w*i|--in-place)"), "write", "write(path=..., old=..., new=...) changes text atomically with diff output and syntax checks"))
SHELL_HINT_LIMIT = 3
SEARCH_STREAK = 3
PAGE_CACHE_S, PAGE_CACHE_SIZE = 600, 20


MAX_SUGGEST_FILES = 20_000
MAX_LINE_CHARS = 2000


def _clip_line(line: str, limit: int = MAX_LINE_CHARS) -> str:
    clean = line.rstrip("\r\n")
    return clean if len(clean) <= limit else f"{clean[:limit]} … [line truncated, {len(clean)} chars]"


def _spill_output(text: str) -> str:
    """Persist oversized tool output so the model can read slices instead of re-running."""
    try:
        import hashlib
        import tempfile
        spill_dir = Path.home() / ".manga-agent" / "outputs" / "spill"
        spill_dir.mkdir(parents=True, exist_ok=True)
        try:
            spill_dir.chmod(0o700)
        except OSError:
            pass
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
        path = spill_dir / f"out-{digest}.txt"
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as handle:
                handle.write(text)
        return str(path)
    except OSError:
        return ""


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    saved = _spill_output(text)
    pointer = f"; full output saved to {saved}" if saved else ""
    return f"{text[:half]}\n… [{len(text) - limit} characters cut{pointer}] …\n{text[-half:]}"


def _path_glob(rel: str, pattern: str) -> bool:
    pattern = pattern.lstrip("./")
    return fnmatch.fnmatch(rel, pattern) or (pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:])) or (
        "/**/" in pattern and fnmatch.fnmatch(rel, pattern.replace("/**/", "/")))


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


class Workspace:

    def __init__(self, root: str | Path):
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Workspace folder does not exist: {root}")
        if (
            root == Path(root.anchor)
            or root == Path.home().resolve()
            or str(root) in BROAD_FOLDERS
            or (os.name == "nt" and os.path.normcase(str(root)) in WIN_BROAD_FOLDERS)
        ):
            raise ValueError(f"Pick a project folder, not {root}: the agent could read and change everything in it")
        self.root = root
        self.seen: dict[Path, int] = {}
        self.hints = 0
        self.searches_in_row = 0
        self.offered: set[str] | None = None
        self.pages: dict[str, tuple[str, list[str], float]] = {}
        self.searched: dict[str, tuple[str, float]] = {}
        self.new_images: list[tuple[str, str]] = []
        self.cancel_check = None
        self.browser = None
        self.browser_images = False
        self.browser_headed = False
        self.browser_profile: Path | None = None
        self.browser_shots: Path | None = None
        self.browser_allow_local = False
        self.access_mode = "full_access"

    def resolve(self, path: str | None, *, write: bool = False) -> Path:
        if path and "\n" in path:
            raise ToolError(f"path holds a line break, so the other arguments ended up inside it: {path.splitlines()[0]!r} … "
                            "Pass each argument (path, old_text, new_text, content) as its own field.")
        target = (self.root / (path or ".")).resolve()
        if getattr(self, "access_mode", "full_access") != "full_access":
            if not target.is_relative_to(self.root):
                raise ToolError(
                    f"Blocked: {path!r} is outside the workspace. "
                    "Read Only / Workspace Write stay inside the workspace; ask the user for Full access for external paths."
                )
            name = target.name.lower()
            secret = (
                (name == ".env" or (name.startswith(".env.") and name not in (".env.example", ".env.sample", ".env.template")))
                or name.startswith(("id_rsa", "id_ed25519", "id_ecdsa"))
                or name.endswith((".pem", ".key", ".p12", ".pfx"))
                or name in ("credentials", "credentials.json", ".netrc")
            )
            if secret:
                raise ToolError(f"Blocked: {target.name} looks like a secret file; Full access is required to read or edit it.")
        return target

    def missing(self, path: str, what: str = "file") -> ToolError:
        want = str(path or "").replace("\\", "/").strip("/").lower()
        name = want.rsplit("/", 1)[-1]
        found = []
        deadline = time.monotonic() + 0.35
        for count, file in enumerate(self._files(self.root)):
            if count >= 2_000 or time.monotonic() > deadline:
                break
            rel = self.rel(file)
            if what == "folder":
                rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if rel and rel not in found:
                found.append(rel)
        names = {r.lower(): r for r in found}
        close = [names[n] for n in difflib.get_close_matches(want, list(names), n=3, cutoff=0.6)]
        close += [r for r in found if r.lower().rsplit("/", 1)[-1] == name and r not in close][:3]
        hint = f"; did you mean {', '.join(close[:4])}?" if close else "; use glob or list_dir to find it"
        return ToolError(f"{path!r} is not a {what}{hint}")

    def skipped(self, folder: Path) -> bool:
        return folder.name in SKIP_DIRS or (folder.parent == self.root and folder.name in ROOT_SKIP_DIRS)

    def rel(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix() or "."
        except ValueError:
            return str(path)

    def run(self, name: str, args: dict) -> str:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            raise ToolError(f"Unknown tool {name!r}")
        if not isinstance(args, dict):
            raise ToolError(f"{name}: arguments must be a JSON object")
        args = self._coerce(name, args)
        try:
            output = handler(**args)
        except TypeError as exc:
            raise ToolError(f"Bad arguments for {name}: {exc}") from exc
        if KIND.get(name) == "edit":
            changed = self.targets(name, args)
            for path in changed:
                self._stamp(path)
            problems = self.diagnose(changed)
            if problems:
                output += f"\nSyntax check failed:\n{problems}"
        return output

    @staticmethod
    def _coerce(name: str, args: dict) -> dict:
        spec = next((s for s in SPECS if s["name"] == name), None)
        props = (spec or {}).get("parameters", {}).get("properties", {})
        fixed = dict(args)
        for key, value in args.items():
            kind = (props.get(key) or {}).get("type")
            if isinstance(value, str) and kind in ("array", "object", "integer", "boolean"):
                try:
                    parsed = json.loads(value)
                except ValueError:
                    continue
                if (kind == "array" and isinstance(parsed, list)) or (kind == "object" and isinstance(parsed, dict)) or (
                        kind == "integer" and isinstance(parsed, int) and not isinstance(parsed, bool)) or (kind == "boolean" and isinstance(parsed, bool)):
                    fixed[key] = parsed
        return fixed

    def targets(self, name: str, args: dict) -> list[Path]:
        args = self._coerce(name, dict(args or {}))
        try:
            if name in ("write_file", "edit_file", "web_download"):
                return [self.resolve(args.get("path"), write=True)]
            if name == "write":
                out: list[Path] = []
                entries = args.get("files") if isinstance(args.get("files"), list) else ([args] if args.get("path") else [])
                for item in entries:
                    if isinstance(item, dict) and item.get("path"):
                        raw_p = re.sub(r"\s*\[[^\]]+\]\s*$", "", str(item["path"]).strip())
                        out.append(self.resolve(raw_p, write=True))
                        if item.get("move"):
                            out.append(self.resolve(str(item["move"]).strip(), write=True))
                return out
        except ToolError:
            pass
        return []

    def _stamp(self, path: Path) -> None:
        try:
            self.seen[path] = path.stat().st_mtime_ns
        except OSError:
            self.seen.pop(path, None)

    def _fresh(self, target: Path, shown: str, overwrite: bool = False) -> None:
        if not target.is_file():
            return
        if target not in self.seen:
            if overwrite:
                raise ToolError(f"{shown} already exists; read_file it first, or use edit_file to change part of it")
            return
        if target.stat().st_mtime_ns != self.seen[target]:
            raise ToolError(f"{shown} changed since you last read it; read it again before changing it")

    def diagnose(self, paths: list[Path]) -> str:
        rows = []
        for path in paths:
            check = CHECKERS.get(path.suffix)
            if check is None or not path.is_file():
                continue
            try:
                check(path.read_text(encoding="utf-8"))
            except SyntaxError as exc:
                rows.append(f"{self.rel(path)}:{exc.lineno}: {exc.msg}")
            except Exception as exc:
                rows.append(f"{self.rel(path)}: {' '.join(str(exc).split())[:240] or type(exc).__name__}")
        return "\n".join(rows)

    def _check_cancel(self) -> None:
        if self.cancel_check and self.cancel_check():
            raise ToolError("Stopped by the user.")

    def _files(self, top: Path, name_glob: str | None = None):
        self._check_cancel()
        if top.is_file():
            yield top
            return
        by_path = bool(name_glob) and "/" in name_glob
        seen = 0
        for folder, dirs, names in os.walk(top):
            self._check_cancel()
            kept_dirs = []
            for d in sorted(dirs):
                sub = Path(folder) / d
                if self.skipped(sub):
                    continue
                if _is_link_or_junction(sub):
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs
            for n in sorted(names):
                seen += 1
                if seen & 63 == 0:
                    self._check_cancel()
                path = Path(folder) / n
                if getattr(self, "access_mode", "full_access") != "full_access" and _is_link_or_junction(path):
                    try:
                        if not path.resolve().is_relative_to(self.root):
                            continue
                    except OSError:
                        continue
                if not name_glob or (_path_glob(path.relative_to(top).as_posix(), name_glob) if by_path else fnmatch.fnmatch(n, name_glob)):
                    yield path

    def _tool_browser(self, q: str = "") -> str:
        from app.agent.browser import BrowserSession
        # Profile/shots are fixed at BrowserSession construction. If /browser
        # set the profile (from session home) after an ephemeral browser was
        # already created, recreate instead of silently ignoring the profile
        # (and its home-derived shots dir) for the rest of the session.
        if self.browser is not None and (
            getattr(self.browser, "_profile_dir", None) != self.browser_profile
            or getattr(self.browser, "_shots_dir_explicit", None) != self.browser_shots
        ):
            try:
                self.browser.close()
            except Exception:
                pass
            self.browser = None
        if self.browser is None:
            self.browser = BrowserSession(
                shots_dir=self.browser_shots,
                profile_dir=self.browser_profile,
                headed_default=bool(getattr(self, "browser_headed", False)),
            )
        from app.agent.browser import parse_steps, step_command
        cmds = [step_command(step) for step in parse_steps(q)]
        if "shot" in cmds and not getattr(self, "browser_images", False):
            return "Browser is in Markdown-only mode (/browser text — images skipped). Use /browser image to enable screenshots."
        try:
            res = self.browser.run(
                q,
                read_only=getattr(self, "access_mode", "full_access") == "read_only",
                allow_local=bool(getattr(self, "browser_allow_local", False)),
            )
        except (ValueError, RuntimeError) as exc:
            raise ToolError(str(exc)) from exc
        if isinstance(res, dict) and res.get("path"):
            p = Path(res["path"])
            try:
                if p.is_file() and p.stat().st_size <= MAX_IMAGE_BYTES:
                    self.new_images.append((p.name, f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"))
            finally:
                p.unlink(missing_ok=True)
            if not self.new_images or self.new_images[-1][0] != p.name:
                return f"Screenshot was larger than {MAX_IMAGE_BYTES // 1_000_000} MB and was not loaded; temporary image cleaned up."
            return f"Screenshot captured ({res.get('title') or ''} — {res.get('url') or ''}); temporary image cleaned up."
        return str(res)

    def _tool_list_dir(self, path: str = ".", depth: int = 1) -> str:
        top = self.resolve(path)
        if not top.is_dir():
            raise self.missing(path, "folder") if not top.exists() else ToolError(f"{path!r} is a file; read it with read_file")
        depth = max(1, min(4, int(depth)))
        rows: list[str] = []

        def walk(folder: Path, level: int) -> None:
            for entry in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if len(rows) >= MAX_LIST_ENTRIES:
                    return
                if entry.is_dir() and self.skipped(entry):
                    continue
                rows.append(f"{'  ' * (level - 1)}{entry.name}{'/' if entry.is_dir() else ''}")
                if entry.is_dir() and not _is_link_or_junction(entry) and level < depth:
                    walk(entry, level + 1)

        walk(top, 1)
        if len(rows) >= MAX_LIST_ENTRIES:
            rows.append(f"… stopped at {MAX_LIST_ENTRIES} entries")
        return "\n".join(rows) or "(empty folder)"

    @staticmethod
    def _read_split_specs(raw: str) -> list[str]:
        parts, buf, depth = [], [], 0
        for ch in raw:
            if ch == "[":
                depth += 1
                buf.append(ch)
            elif ch == "]":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch == "," and depth == 0:
                token = "".join(buf).strip()
                if token:
                    parts.append(token)
                buf = []
            else:
                buf.append(ch)
        token = "".join(buf).strip()
        if token:
            parts.append(token)
        return parts

    @staticmethod
    def _read_parse_ranges(spec: str, total: int) -> list[tuple[int, int]]:
        if total <= 0:
            return []
        ranges: list[tuple[int, int]] = []
        for raw_part in spec.split(","):
            part = raw_part.strip().strip("[] ")
            if not part:
                continue
            if ":" in part:
                left, right = part.split(":", 1)
                left, right = left.strip(), right.strip()
                if left.startswith("-"):
                    n = abs(int(left))
                    start = max(1, total - n + 1)
                    end = total if not right else min(total, int(right))
                else:
                    start = max(1, int(left)) if left else 1
                    if not right:
                        end = total
                    elif right.startswith("-"):
                        end = max(start, total + int(right))
                    else:
                        end = min(total, int(right))
            elif "-" in part and not part.startswith("-"):
                left, right = part.split("-", 1)
                start = max(1, int(left.strip()))
                end = min(total, int(right.strip()))
            else:
                val = int(part)
                if val < 0:
                    start, end = max(1, total + val + 1), total
                else:
                    start, end = 1, min(total, val)
            if start <= end and start <= total:
                ranges.append((start, end))
        return ranges

    @staticmethod
    def _read_excluded(rel: str, excludes: list[str]) -> bool:
        rel_l = rel.lower()
        parts = rel_l.split("/")
        for ex in excludes:
            pat = ex.lstrip("-").strip().strip("/").lower()
            if not pat:
                continue
            if any(c in pat for c in "*?[]"):
                if fnmatch.fnmatch(rel_l, pat) or fnmatch.fnmatch(parts[-1], pat) or any(fnmatch.fnmatch(p, pat) for p in parts):
                    return True
            elif rel_l == pat or rel_l.startswith(pat + "/") or pat in parts:
                return True
        return False

    @staticmethod
    def _read_fmt_size(size: int) -> str:
        if size < 1024:
            return f"{size}B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f}KB"
        return f"{size / (1024 * 1024):.1f}MB"

    def _read_all(self, tokens: list[str], cap: int) -> str:
        excludes: list[str] = []
        dirs: list[str] = []
        in_exclude_flag = False
        for tok in tokens:
            low = tok.lower()
            if low in ("-exclude", "--exclude", "-except", "--except"):
                in_exclude_flag = True
                continue
            if tok.startswith("-"):
                in_exclude_flag = False
                excludes.append(tok)
            elif in_exclude_flag:
                excludes.append("-" + tok)
            else:
                dirs.append(tok)
        top = self.resolve(dirs[0]) if dirs else self.root
        if not top.exists():
            raise self.missing(dirs[0], "folder")
        if top.is_file():
            return self._read_one_file(self.rel(top), None)
        rows: list[str] = []
        total_files = 0
        total_bytes = 0
        deadline = time.monotonic() + 10.0
        timed_out = False
        for file in self._files(top):
            if time.monotonic() > deadline:
                timed_out = True
                break
            rel = self.rel(file)
            if self._read_excluded(rel, excludes):
                continue
            total_files += 1
            try:
                size = file.stat().st_size
            except OSError:
                continue
            total_bytes += size
            if len(rows) < 1000:
                line_info = ""
                if size <= MAX_SEARCH_FILE_BYTES and file.suffix.lower() not in IMAGE_TYPES:
                    try:
                        raw = file.read_bytes()
                        if b"\0" not in raw[:4096]:
                            line_info = f"{len(raw.splitlines())}L, "
                    except OSError:
                        pass
                rows.append(f"  {rel}  ({line_info}{self._read_fmt_size(size)})")
        header = f"Files ({total_files} total, {self._read_fmt_size(total_bytes)})"
        if dirs:
            header += f" in {dirs[0]}"
        if excludes:
            header += f" excluding {' '.join(excludes)}"
        if total_files > 1000:
            rows.append(f"  … {total_files - 1000} more files omitted (narrow directory or add -exclude)")
        if timed_out:
            rows.append("  … scan stopped after 10s (narrow directory or add -exclude)")
        return clip(header + "\n" + ("\n".join(rows) if rows else "  (no files)"), cap)

    _AUTO_RESOLVE_DENY = (
        ".env", ".env.*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx",
        "*credentials*", "id_rsa*", "id_ed25519*", "secrets.json",
        ".netrc", ".npmrc", ".pypirc", ".git-credentials",
    )

    def _resolve_read_target(self, spec: str) -> Path:
        """Resolve a read path; if not found directly, auto-resolve a unique
        basename or relative suffix match inside the workspace."""
        target = self.resolve(spec)
        if target.exists():
            return target
        raw = str(spec or "").strip()
        if not raw or raw.startswith(("/", "\\", "~")) or re.match(r"^[A-Za-z]:", raw) or ".." in Path(raw).parts:
            return target
        want = raw.replace("\\", "/").strip("/").lower()
        base = want.rsplit("/", 1)[-1]
        if any(fnmatch.fnmatch(base, pat) or fnmatch.fnmatch(want, pat) for pat in self._AUTO_RESOLVE_DENY):
            return target
        matches: list[Path] = []
        deadline = time.monotonic() + 0.35
        for count, file in enumerate(self._files(self.root)):
            if count >= 2_000 or time.monotonic() > deadline:
                break
            rel_low = self.rel(file).lower()
            if rel_low == want or rel_low.endswith("/" + want):
                if any(fnmatch.fnmatch(file.name.lower(), pat) for pat in self._AUTO_RESOLVE_DENY):
                    continue
                matches.append(file)
                if len(matches) >= 6:
                    break
        if len(matches) == 1:
            return self.resolve(self.rel(matches[0]))
        if len(matches) > 1:
            shown = ", ".join(self.rel(m) for m in matches[:6])
            raise ToolError(f"Multiple files match {spec!r}: {shown}; pass a more specific path")
        return target

    def _read_outline(self, rest: str, cap: int) -> str:
        specs = self._read_split_specs(rest)
        if not specs:
            raise ToolError("outline needs a file path, e.g. 'outline app/main.py'")
        blocks = []
        for raw in specs:
            target = self._resolve_read_target(raw.strip())
            if not target.is_file():
                blocks.append(f"=== {raw} (not found) ===")
                continue
            rows = self._outline(target)
            blocks.append(f"=== {self.rel(target)} ({len(rows)} symbols) ===\n" + ("\n".join(rows) or "(no definitions found)"))
        return clip("\n\n".join(blocks), cap)

    def _read_search(self, rest: str, cap: int) -> str:
        tokens = rest.split()
        excludes: list[str] = []
        scope_dir = "."
        query_parts: list[str] = []
        for tok in tokens:
            if tok.startswith("-") and len(tok) > 1:
                excludes.append(tok)
            elif tok.lower().startswith(("in:", "path:")):
                scope_dir = tok.split(":", 1)[1].strip() or "."
            else:
                query_parts.append(tok)
        query = " ".join(query_parts).strip()
        if not query:
            raise ToolError("search needs a symbol name or pattern, e.g. 'search compact in:app/agent'")
        try:
            rx = regex_module.compile(query, regex_module.I)
        except regex_module.error:
            rx = regex_module.compile(regex_module.escape(query), regex_module.I)
        top = self.resolve(scope_dir)
        if not top.exists():
            raise self.missing(scope_dir, "folder")
        defs: list[str] = []
        refs: list[str] = []
        def_keys: set[tuple[str, int]] = set()
        deadline = time.monotonic() + 10.0
        timed_out = False
        for file in self._files(top):
            if time.monotonic() > deadline:
                timed_out = True
                break
            rel = self.rel(file)
            if self._read_excluded(rel, excludes):
                continue
            if file.suffix.lower() in IMAGE_TYPES:
                continue
            try:
                if file.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                raw = file.read_bytes()
            except OSError:
                continue
            if b"\0" in raw[:4096]:
                continue
            lines = raw.decode("utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines, 1):
                try:
                    matched = rx.search(line[:4000], timeout=0.05)
                except TimeoutError:
                    timed_out = True
                    break
                if not matched:
                    continue
                m = SYMBOL_LINE.match(line)
                lo, hi = max(1, idx - 2), min(len(lines), idx + 2)
                snippet = "\n".join(f"  {n:>5}{' >' if n == idx else '  '} {lines[n - 1]}" for n in range(lo, hi + 1))
                if m and rx.search(m.group(2), timeout=0.05):
                    def_keys.add((rel, idx))
                    if len(defs) < 40:
                        defs.append(f"{rel}:{idx} ({m.group(1)} {m.group(2)})\n{snippet}")
                elif len(refs) < 60:
                    refs.append(f"{rel}:{idx}\n{snippet}")
        out = [f"Search '{query}'" + (f" in {scope_dir}" if scope_dir != "." else "") + f": {len(defs)} definition(s), {len(refs)} reference(s)"]
        if defs:
            out.append("\n## Definitions\n" + "\n\n".join(defs))
        if refs:
            out.append("\n## References\n" + "\n\n".join(refs))
        if not defs and not refs:
            out.append("(no matches)")
        if timed_out:
            out.append("\n… scan stopped after 10s; narrow with in:<dir> or -<exclude>")
        return clip("\n".join(out), cap)

    def _read_one_file(self, raw_spec: str, fallback_lines: str | None) -> str:
        spec = raw_spec.strip()
        range_spec = fallback_lines
        m_bracket = re.match(r"^(.*?)\s*\[([^\]]+)\]\s*$", spec)
        if m_bracket:
            spec, range_spec = m_bracket.group(1).strip(), m_bracket.group(2).strip()
        else:
            m_colon = re.match(r"^(.*?\.[A-Za-z0-9_]+|[^:]+?):(-?\d+(?::\d*)?|-?\d+-\d+)\s*$", spec)
            if m_colon and not re.match(r"^[A-Za-z]:[\\/]", spec[len(m_colon.group(1)):]):
                spec, range_spec = m_colon.group(1).strip(), m_colon.group(2).strip()
            else:
                m_space = re.match(r"^(.+?)\s+(-?\d+(?::\d*)?)\s*$", spec)
                if m_space:
                    spec, range_spec = m_space.group(1).strip(), m_space.group(2).strip()
        target = self._resolve_read_target(spec)
        if target.is_dir():
            return f"=== {self.rel(target)}/ (folder) ===\n{self._tool_list_dir(spec)}"
        if not target.is_file():
            raise self.missing(spec)
        rel = self.rel(target)
        size = target.stat().st_size
        if size > 10_000_000 and not range_spec:
            return f"=== {rel} (large file, {self._read_fmt_size(size)}; pass a line range like '{rel}[1:200]' or '{rel}[-200:]') ==="
        if range_spec and size > 10_000_000:
            # Stream only the wanted slices; never load a huge log whole.
            # Total line count is unknown without scanning, so negative
            # ranges fall back to a bounded tail scan below.
            head = target.open("rb").read(8192)
            if b"\0" in head or target.suffix.lower() in IMAGE_TYPES:
                return f"=== {rel} (binary, {self._read_fmt_size(size)}) ==="
            self._stamp(target)
            try:
                slices = self._read_parse_ranges(range_spec, 10**12)
            except ValueError as exc:
                raise ToolError(f"Invalid line range {range_spec!r} for {rel}: {exc}") from exc
            slices = [(a, min(b, a + 5000)) for a, b in slices if a < 10**11]
            if not slices:
                return f"=== {rel} (large file; negative ranges need a smaller file or 'search') ==="
            wanted = {}
            last = max(b for _, b in slices)
            with target.open("r", encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    if n > last:
                        break
                    if any(a <= n <= b for a, b in slices):
                        wanted[n] = _clip_line(line)
            parts = []
            for start, end in slices:
                body = "\n".join(f"{n:>6}\t{wanted[n]}" for n in range(start, end + 1) if n in wanted)
                parts.append(f"=== {rel} [{start}:{end} / large file] ===\n{body}")
            return "\n\n".join(parts)
        data = target.read_bytes()
        if b"\0" in data[:8192] or target.suffix.lower() in IMAGE_TYPES:
            return f"=== {rel} (binary, {self._read_fmt_size(len(data))}) ==="
        self._stamp(target)
        lines = data.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        if not total:
            return f"=== {rel} (0 lines) ==="
        if range_spec:
            try:
                slices = self._read_parse_ranges(range_spec, total)
            except ValueError as exc:
                raise ToolError(f"Invalid line range {range_spec!r} for {rel}: {exc}") from exc
            if not slices:
                return f"=== {rel} ({total} lines; range {range_spec!r} out of bounds) ==="
            parts = []
            for start, end in slices:
                head = f"=== {rel} [{start}:{end} / {total}L] ==="
                body = "\n".join(f"{n:>6}\t{_clip_line(lines[n - 1])}" for n in range(start, end + 1))
                parts.append(f"{head}\n{body}")
            return "\n\n".join(parts)
        body = "\n".join(f"{n:>6}\t{_clip_line(line)}" for n, line in enumerate(lines, 1))
        return f"=== {rel} ({total} lines) ===\n{body}"

    def _read_web(self, rest: str, cap: int) -> str:
        raw = rest.strip()
        if not raw:
            raise ToolError("web needs a search query or URL, e.g. 'web fastapi docs' or 'web https://example.com'")
        tokens = raw.split()
        first = tokens[0]
        if first.lower().startswith(("http://", "https://")):
            url = first
            offset = 0
            find_parts: list[str] = []
            for tok in tokens[1:]:
                low = tok.lower()
                if low.startswith("offset:"):
                    try:
                        offset = max(0, int(tok.split(":", 1)[1]))
                    except ValueError:
                        pass
                elif low.startswith("find:"):
                    find_parts.append(tok.split(":", 1)[1])
                else:
                    find_parts.append(tok)
            return self._tool_web_fetch(url=url, max_chars=cap, offset=offset, find=" ".join(find_parts).strip())
        recency = ""
        count = 8
        q_parts: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if low.startswith(("recent:", "recency:")):
                val = low.split(":", 1)[1]
                if val in ("day", "week", "month", "year"):
                    recency = val
            elif low.startswith("count:"):
                try:
                    count = max(1, min(20, int(tok.split(":", 1)[1])))
                except ValueError:
                    pass
            else:
                q_parts.append(tok)
        query = " ".join(q_parts).strip()
        if not query:
            raise ToolError("web search query is empty")
        return self._tool_web_search(query=query, count=count, recency=recency)

    def _tool_read(self, q: str = "", paths: list[str] | None = None, lines: str | None = None, max_chars: int = 32_000) -> str:
        cap = max(2_000, min(120_000, int(max_chars or 32_000)))
        query = str(q or "").strip()
        if not query and not paths:
            return self._read_all([], cap)
        if query and not paths:
            if "|" in query and not query.lower().startswith(("search ", "web ", "http://", "https://")):
                raise ToolError("read does not support shell pipes ('|'); use line ranges like 'file[1:40]' or 'all [dir] [-<pattern>]'")
            lower = query.lower()
            if lower == "all" or lower.startswith("all "):
                return self._read_all(query.split()[1:], cap)
            m_tail_all = re.match(r"^(.+?)[\\/]all(?:\s+(.*))?$", query, re.I)
            if m_tail_all:
                dir_part = m_tail_all.group(1).strip()
                rest_tokens = (m_tail_all.group(2) or "").split()
                return self._read_all([dir_part] + rest_tokens, cap)
            if lower.startswith("outline "):
                return self._read_outline(query[8:].strip(), cap)
            if lower.startswith("search "):
                return self._read_search(query[7:].strip(), cap)
            if lower.startswith("web "):
                return self._read_web(query[4:].strip(), cap)
            if lower.startswith(("http://", "https://")):
                return self._read_web(query, cap)
        specs = [str(p).strip() for p in (paths or []) if str(p).strip()]
        if query:
            try:
                whole = self.resolve(query)
            except ToolError:
                whole = None
            if whole is not None and whole.is_file():
                specs = [query] + specs
            else:
                specs = self._read_split_specs(query) + specs
        if not specs:
            raise ToolError("read needs a file path, 'all', 'outline <file>', 'search <name>', or 'web <query|url>'")
        per_block = max(2_000, cap // len(specs)) if len(specs) > 1 else cap
        blocks: list[str] = []
        for spec in specs:
            try:
                block = self._read_one_file(spec, lines)
                blocks.append(clip(block, per_block) if len(specs) > 1 and len(block) > per_block else block)
            except ToolError as exc:
                if len(specs) == 1:
                    raise
                blocks.append(f"=== {spec} (error: {exc}) ===")
        return clip("\n\n".join(blocks), cap)

    def _tool_read_file(self, path: str, offset: int = 1, limit: int = DEFAULT_READ_LINES) -> str:
        target = self.resolve(path)
        if target.is_dir():
            return f"{path} is a folder; its entries:\n{self._tool_list_dir(path)}"
        if not target.is_file():
            raise self.missing(path)
        with target.open("rb") as fh:
            head = fh.read(8192)
        if b"\0" in head:
            raise ToolError(f"{path!r} is a binary file")
        self._stamp(target)
        start = max(1, int(offset))
        count = max(1, min(MAX_READ_LINES, int(limit)))
        chunk: list[str] = []
        total = 0
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                total = n
                if start <= n < start + count:
                    chunk.append(_clip_line(line))
                if n >= start + count and target.stat().st_size > 10_000_000:
                    total = -1  # unknown without full scan; do not claim a count
                    break
        body = "\n".join(f"{start + i:>6}\t{line}" for i, line in enumerate(chunk))
        if total < 0:
            tail = f"\n… more lines; continue with offset={start + len(chunk)}"
        else:
            more = total - (start - 1 + len(chunk))
            tail = f"\n… {more} more lines; continue with offset={start + len(chunk)}" if more > 0 else ""
        return clip(body + tail) if chunk else f"(file has {max(total, 0)} lines)"

    def _tool_symbols(self, path: str = ".", name: str | None = None) -> str:
        top = self.resolve(path)
        if top.is_file() and not name:
            rows = self._outline(top)
            return "\n".join(rows) or "No definitions found"
        needle = (name or "").lower()
        hits: list[str] = []
        deadline = time.monotonic() + 10.0
        for file in self._files(top):
            if time.monotonic() > deadline:
                return "\n".join(hits) + ("\n" if hits else "") + "… scan stopped after 10s; pass a narrower path"
            if file.suffix in IMAGE_TYPES or file.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            for row in self._outline(file, flat=True):
                if not needle or needle in row.split(" ", 2)[-1].lower():
                    hits.append(f"{self.rel(file)}:{row}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return "\n".join(hits) + f"\n… stopped at {MAX_SEARCH_HITS} matches"
        return "\n".join(hits) or "No definitions found"

    def _outline(self, file: Path, flat: bool = False) -> list[str]:
        try:
            if file.stat().st_size > 2_000_000:
                return []
            data = file.read_bytes()
        except OSError:
            return []
        if b"\0" in data[:8192]:
            return []
        source = data.decode("utf-8", errors="replace")
        rows: list[str] = []
        if file.suffix == ".py":
            try:
                tree = ast.parse(source)
            except SyntaxError:
                tree = None
            if tree is not None:
                def walk(node: ast.AST, prefix: str, level: int) -> None:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            kind = "class" if isinstance(child, ast.ClassDef) else "def"
                            rows.append(f"{child.lineno}: {kind} {prefix}{child.name}" if flat else f"{child.lineno}: {'  ' * level}{kind} {child.name}")
                            walk(child, f"{prefix}{child.name}.", level + 1)
                        else:
                            walk(child, prefix, level)
                walk(tree, "", 0)
                return rows
        for number, line in enumerate(source.splitlines(), 1):
            found = SYMBOL_LINE.match(line)
            if found:
                indent = 0 if flat else (len(line) - len(line.lstrip())) // 2
                rows.append(f"{number}: {'  ' * indent}{found.group(1)} {found.group(2)}")
        return rows

    def _tool_view_image(self, path: str) -> str:
        target = self.resolve(path)
        kind = IMAGE_TYPES.get(target.suffix.lower())
        if not target.is_file() or kind is None:
            raise ToolError(f"{path!r} is not a png, jpg, gif or webp image")
        if target.stat().st_size > MAX_IMAGE_BYTES:
            raise ToolError(f"{path!r} is larger than {MAX_IMAGE_BYTES // 1_000_000} MB; make a smaller copy with a command first")
        data = target.read_bytes()
        magic_ok = (
            (kind == "image/png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
            or (kind == "image/jpeg" and data.startswith(b"\xff\xd8\xff"))
            or (kind == "image/gif" and data[:6] in (b"GIF87a", b"GIF89a"))
            or (kind == "image/webp" and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
        )
        if not magic_ok:
            raise ToolError(f"{path!r} does not contain {kind} data (magic bytes mismatch); refusing to send it as an image")
        self.new_images.append((self.rel(target), f"data:{kind};base64,{base64.b64encode(data).decode()}"))
        return f"Image {self.rel(target)} loaded; it is shown to you in the next message."

    def _tool_search(self, pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False, context: int = 0,
                     files_only: bool = False) -> str:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = regex_module.compile(pattern, flags)
            whole = None if re.search(r"\\[AZ]", pattern) else regex_module.compile(pattern, flags | regex_module.MULTILINE)
        except regex_module.error as exc:
            raise ToolError(f"Bad regular expression: {exc}. Escape literal brackets/dots (\\[, \\.); for plain text use a simple substring.") from exc
        hits: list[str] = []
        around = max(0, min(5, int(context or 0)))
        for file in self._files(self.resolve(path), glob):
            try:
                if file.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                data = file.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:8192]:
                continue
            text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
            try:
                if whole is not None and not whole.search(text, timeout=0.2):
                    continue
            except TimeoutError:
                continue
            lines = text.splitlines()
            matched = []
            for i, line in enumerate(lines):
                try:
                    if regex.search(line[:4000], timeout=0.05):
                        matched.append(i)
                except TimeoutError:
                    break
            if not matched:
                continue
            if files_only:
                hits.append(f"{self.rel(file)} ({len(matched)})")
            elif around:
                shown, last = [], -2
                for i in matched:
                    for j in range(max(0, i - around, last + 1), min(len(lines), i + around + 1)):
                        if shown and j > last + 1:
                            shown.append("--")
                        shown.append(f"{self.rel(file)}:{j + 1}{':' if j in matched else '-'} {lines[j].rstrip()[:300]}")
                        last = j
                hits += shown + ["--"]
            else:
                hits += [f"{self.rel(file)}:{i + 1}: {lines[i].strip()[:300]}" for i in matched]
            if len(hits) >= MAX_SEARCH_HITS * (1 + 2 * around):
                return "\n".join(hits) + f"\n… stopped after {len(hits)} lines; narrow the path or glob"
        return clip("\n".join(hits).rstrip("-\n"), 12_000) if hits else "No matches; try a shorter pattern, wider path, or files_only=true"

    def _tool_glob(self, pattern: str, path: str = ".") -> str:
        top = self.resolve(path)
        pattern = pattern.lstrip("./")
        matched = [f for f in self._files(top) if _path_glob(f.relative_to(top).as_posix(), pattern)
                   or ("/" not in pattern and fnmatch.fnmatch(f.name, pattern))]
        matched.sort(key=lambda f: f.stat().st_mtime if f.exists() else 0, reverse=True)
        rows = [self.rel(f) for f in matched[:MAX_LIST_ENTRIES]]
        return "\n".join(rows) + (f"\n… {len(matched) - len(rows)} more" if len(matched) > len(rows) else "") if rows else "No files"

    def _edit_prepare_one(self, item: dict, default_replace_all: bool = False) -> tuple[Path, str | None, str, Path | None]:
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            raise ToolError("edit entry needs 'path'")
        range_spec = None
        m_br = re.match(r"^(.*?)\s*\[([^\]]+)\]\s*$", raw_path)
        if m_br:
            raw_path, range_spec = m_br.group(1).strip(), m_br.group(2).strip()
        target = self.resolve(raw_path, write=True)
        if target.is_dir():
            raise ToolError(f"{raw_path!r} is a folder")
        rel = self.rel(target)

        if item.get("move"):
            dest_raw = str(item["move"]).strip()
            if not dest_raw:
                raise ToolError(f"{rel}: move destination is empty")
            if not target.is_file():
                raise self.missing(raw_path)
            self._fresh(target, raw_path)
            dest = self.resolve(dest_raw, write=True)
            if dest.is_dir():
                raise ToolError(f"Move destination {dest_raw!r} is a folder; pass full target file path")
            if dest.exists() and dest != target:
                raise ToolError(f"Move destination {self.rel(dest)!r} already exists")
            return target, None, f"Moved {rel} -> {self.rel(dest)}", dest

        if item.get("delete"):
            if not target.is_file():
                raise self.missing(raw_path)
            self._fresh(target, raw_path)
            old_lines = len(target.read_bytes().decode("utf-8", errors="replace").splitlines())
            return target, None, f"Deleted {rel} (-{old_lines}L)", None

        if "content" in item and item["content"] is not None:
            new_text = str(item["content"])
            existed = target.is_file()
            if existed:
                self._fresh(target, raw_path, overwrite=True)
                old_lines = len(target.read_bytes().decode("utf-8", errors="replace").splitlines())
                if item.get("expect_lines") is not None and int(item["expect_lines"]) != old_lines:
                    raise ToolError(
                        f"{rel}: file currently has {old_lines} lines (expected {item['expect_lines']}); "
                        "read it again before overwriting."
                    )
                new_lines = len(new_text.splitlines())
                return target, new_text, f"Wrote {rel} ({new_lines}L, was {old_lines}L)", None
            return target, new_text, f"Created {rel} (+{len(new_text.splitlines())}L)", None

        if not target.is_file():
            raise self.missing(raw_path)
        self._fresh(target, raw_path)
        raw_bytes = target.read_bytes()
        if b"\x00" in raw_bytes[:8192]:
            raise ToolError(f"{rel}: appears to be a binary file; refusing text edit")
        try:
            orig = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"{rel}: file is not valid UTF-8 ({exc}); refusing lossy edit") from exc

        if range_spec:
            replacement = item.get("new") if "new" in item else item.get("new_text")
            if replacement is None:
                raise ToolError(f"{rel}[{range_spec}]: pass 'new' text for line-range edit")
            lines = orig.splitlines(keepends=True)
            total = len(lines)
            slices = self._read_parse_ranges(range_spec, max(1, total))
            if len(slices) != 1:
                raise ToolError(f"{rel}: line-range edit needs a single [start:end] slice")
            start, end = slices[0]
            ending = "\r\n" if (lines and lines[min(end, total) - 1].endswith("\r\n")) else "\n"
            rep_str = str(replacement)
            if rep_str and not rep_str.endswith(("\n", "\r\n")):
                rep_str += ending
            if ending == "\r\n":
                rep_str = rep_str.replace("\r\n", "\n").replace("\n", "\r\n")
            updated = "".join(lines[:start - 1]) + rep_str + "".join(lines[end:])
            added = len(str(replacement).splitlines())
            removed = max(0, end - start + 1)
            return target, updated, f"Edited {rel} [{start}:{end}] (+{added} -{removed})", None

        edits = item.get("edits")
        old_val = item.get("old") if "old" in item else item.get("old_text")
        new_val = item.get("new") if "new" in item else item.get("new_text")
        replace_all = bool(item.get("replace_all", default_replace_all))
        if not edits:
            if old_val is None or new_val is None:
                raise ToolError(f"{rel}: give old & new, edits=[...], path[start:end] & new, content, move, or delete=true")
            edits = [{"old": old_val, "new": new_val}]
        if not isinstance(edits, list):
            raise ToolError(f"{rel}: edits must be a list")
        text, changes = orig, 0
        for idx, e in enumerate(edits, 1):
            where = f"{rel} edit {idx}: " if len(edits) > 1 else f"{rel}: "
            if not isinstance(e, dict):
                raise ToolError(f"{where}each edit must be an object")
            eo = e.get("old") if "old" in e else e.get("old_text")
            en = e.get("new") if "new" in e else e.get("new_text")
            if eo is None or en is None:
                raise ToolError(f"{where}needs old and new")
            text, cnt = _replace(text, str(eo), str(en), replace_all, where)
            changes += cnt
        old_l, new_l = len(orig.splitlines()), len(text.splitlines())
        delta = new_l - old_l
        sign = f"+{delta}" if delta >= 0 else str(delta)
        return target, text, f"Edited {rel} ({changes} change{'s' if changes != 1 else ''}, {sign}L)", None

    def _tool_write(self, path: str | None = None, old: str | None = None, new: str | None = None,
                   old_text: str | None = None, new_text: str | None = None, content: str | None = None,
                   expect_lines: int | None = None, edits: list | None = None, replace_all: bool = False,
                   move: str | None = None, delete: bool = False, files: list | None = None) -> str:
        if files is not None:
            if not isinstance(files, list) or not files:
                raise ToolError("files must be a non-empty list of file edit objects")
            items = files
        else:
            single: dict = {"path": path, "replace_all": replace_all, "delete": delete}
            if old is not None:
                single["old"] = old
            if new is not None:
                single["new"] = new
            if old_text is not None:
                single["old_text"] = old_text
            if new_text is not None:
                single["new_text"] = new_text
            if content is not None:
                single["content"] = content
            if expect_lines is not None:
                single["expect_lines"] = expect_lines
            if edits is not None:
                single["edits"] = edits
            if move is not None:
                single["move"] = move
            items = [single]
        # Phase 1: validate & prepare all edits in memory (all-or-nothing)
        prepared: list[tuple[Path, str | None, str, Path | None]] = []
        seen_targets: set[Path] = set()
        for idx, item in enumerate(items, 1):
            if not isinstance(item, dict):
                raise ToolError(f"files[{idx - 1}] must be an object")
            entry = self._edit_prepare_one(item, default_replace_all=bool(replace_all))
            if entry[0] in seen_targets:
                raise ToolError(f"Duplicate write target {self.rel(entry[0])} in one batch; combine the edits into one entry")
            seen_targets.add(entry[0])
            if entry[3] is not None:
                if entry[3] in seen_targets and entry[3] != entry[0]:
                    raise ToolError(f"Duplicate write target {self.rel(entry[3])} in one batch")
                seen_targets.add(entry[3])
            prepared.append(entry)
        # Phase 2: apply atomically
        summaries: list[str] = []
        for target, new_text, summary, move_dest in prepared:
            if move_dest is not None:
                if move_dest != target or str(move_dest) != str(target):
                    move_dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.replace(target, move_dest)
                    except OSError as exc:
                        import errno as _errno
                        if getattr(exc, "errno", None) == _errno.EXDEV:
                            import shutil as _shutil
                            _shutil.move(str(target), str(move_dest))
                        else:
                            raise
                    self.seen.pop(target, None)
                    self._stamp(move_dest)
            elif new_text is None:
                target.unlink(missing_ok=True)
                self.seen.pop(target, None)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write_text(target, new_text)
            summaries.append(summary)
        return "\n".join(summaries)

    def _tool_write_file(self, path: str, content: str) -> str:
        target = self.resolve(path, write=True)
        if target.is_dir():
            raise ToolError(f"{path!r} is a folder")
        self._fresh(target, path, overwrite=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(target, str(content))
        return f"Wrote {self.rel(target)} ({len(str(content).splitlines())} lines)"

    def _tool_edit_file(self, path: str, old_text: str | None = None, new_text: str | None = None, replace_all: bool = False,
                        edits: list | None = None) -> str:
        target = self.resolve(path, write=True)
        if not target.is_file():
            raise self.missing(path)
        self._fresh(target, path)
        if not edits and old_text is not None:
            edits = None
        if edits is None:
            if old_text is None or new_text is None:
                raise ToolError("give old_text and new_text, or edits")
            edits = [{"old_text": old_text, "new_text": new_text}]
        if not isinstance(edits, list) or not edits:
            raise ToolError("edits must be a non-empty list of {old_text, new_text}")
        text, changes = target.read_bytes().decode("utf-8"), 0
        for number, edit in enumerate(edits, 1):
            where = f"edit {number}: " if len(edits) > 1 else ""
            if not isinstance(edit, dict) or "old_text" not in edit or "new_text" not in edit:
                raise ToolError(f"{where}each edit needs old_text and new_text")
            text, count = _replace(text, str(edit["old_text"]), str(edit["new_text"]), bool(replace_all), where)
            changes += count
        _atomic_write_text(target, text)
        return f"Edited {self.rel(target)} ({changes} change{'s' if changes != 1 else ''})"

    def _tool_run_command(self, command: str, timeout: int = COMMAND_TIMEOUT, background: bool = False, tty: bool = False) -> str:
        if not str(command).strip():
            raise ToolError("command is empty")
        limit = max(1, min(MAX_COMMAND_TIMEOUT, int(timeout)))
        guard = gitguard.snapshot(self.root)
        code, output = process.run(str(command), self.root, limit)
        status = f"[stopped after {limit} s]" if code is None else f"[exit code {code}]"
        undone = gitguard.restore(self.root, guard)
        warning = f"\n[blocked: the command changed {', '.join(undone)}; git hooks and config were put back]" if undone else ""
        return clip(f"{output.strip()}\n{status}{warning}{self._shell_hint(str(command))}", 400_000)

    def _shell_hint(self, command: str) -> str:
        bare = re.sub(r"^\s*cd\s+\S+\s*&&\s*", "", command).strip()
        tip = next((tip for pattern, tool, tip in SHELL_HINTS if pattern.search(bare) and (self.offered is None or tool in self.offered)), "")
        if not tip or self.hints >= SHELL_HINT_LIMIT:
            return ""
        self.hints += 1
        return f"\n[Tip: {tip}.]"

    def _tool_web_download(self, url: str, path: str) -> str:
        target = self.resolve(path, write=True)
        if target.is_dir():
            raise ToolError(f"{path!r} is a folder")
        try:
            response = safe_get(str(url), timeout=(10, 60), headers={"User-Agent": "Mozilla/5.0 manga-translator-agent"})
            body = read_response_limited(response, limit_bytes=MAX_DOWNLOAD_BYTES)
            response.close()
        except Exception as exc:
            raise ToolError(f"Could not download {url}: {getattr(exc, 'detail', exc)}") from exc
        self._fresh(target, path, overwrite=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".dl-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._stamp(target)
        return f"Saved {self.rel(target)} ({len(body)} bytes)"

    def _tool_web_fetch(self, url: str, max_chars: int = MAX_OUTPUT_CHARS, offset: int = 0, find: str = "") -> str:
        self.searches_in_row = 0
        url = str(url)
        page = self.pages.get(url)
        if page is None or time.time() - page[2] > PAGE_CACHE_S:
            text, notes = self._read_page(url)
            self.pages[url] = (text, notes, time.time())
            while len(self.pages) > PAGE_CACHE_SIZE:
                self.pages.pop(next(iter(self.pages)))
        else:
            text, notes = page[0], page[1]
        head = "".join(f"[{note}]\n" for note in notes)
        if find:
            return head + webread.find(text, str(find))
        limit, start = max(1000, min(100_000, int(max_chars))), max(0, int(offset))
        more = len(text) - start - limit
        footer = f"\n[{more} more characters; call again with offset={start + limit}, or find=... to search the page]" if more > 0 else ""
        return head + text[start:start + limit] + footer

    def _read_page(self, url: str) -> tuple[str, list[str]]:
        raw = webread.rewrite(url)
        try:
            body, kind, encoding = self._download(raw)
        except ToolError:
            if raw == url:
                raise
            raw = url
            body, kind, encoding = self._download(url)
        text, notes = webread.readable(body, kind, encoding, raw)
        text = text.strip()
        key = os.environ.get("TINYFISH_API_KEY")
        if notes and key:
            try:
                seen = webread.browsed(url, key)
            except requests.RequestException:
                seen = ""
            if seen and not webread.low_quality(seen) and len(seen) > len(text):
                text, notes = seen, ["This page needs JavaScript; it was read through TinyFish's browser."]
        return text, notes

    def _download(self, url: str) -> tuple[bytes, str, str | None]:
        try:
            response = safe_get(url, timeout=(10, 30), headers={"User-Agent": "Mozilla/5.0 manga-translator-agent", "Accept": "text/html,application/xhtml+xml;q=0.9,text/markdown;q=0.5,*/*;q=0.3"})
            body = read_response_limited(response, limit_bytes=MAX_FETCH_BYTES)
            kind = response.headers.get("Content-Type", "")
            response.close()
        except Exception as exc:
            raise ToolError(f"Could not fetch {url}: {getattr(exc, 'detail', exc)}") from exc
        return body, kind, response.encoding

    def _tool_web_search(self, query: str, count: int = 8, recency: str = "") -> str:
        self.searches_in_row += 1
        key = f"{' '.join(str(query).split()).lower()}|{count}|{recency}"
        cached = self.searched.get(key)
        if cached and time.time() - cached[1] < PAGE_CACHE_S:
            found = cached[0] + "\n[The same search a moment ago; these are its results again.]"
        else:
            try:
                found = websearch.search(query, count, recency)
            except websearch.SearchError as exc:
                raise ToolError(str(exc)) from exc
            self.searched[key] = (found, time.time())
            while len(self.searched) > PAGE_CACHE_SIZE:
                self.searched.pop(next(iter(self.searched)))
        if self.searches_in_row >= SEARCH_STREAK:
            found += (f"\n\n[Tip: this is search {self.searches_in_row} in a row. Open the most promising result with web_fetch, or fetch a page that "
                      "lists what you need (a project's docs, an index page such as https://github.com/trending/python, or an API URL), instead of "
                      "searching again. Short plain queries of 3 to 6 words work best; quotes and stacked terms often return nothing.]")
        return found
