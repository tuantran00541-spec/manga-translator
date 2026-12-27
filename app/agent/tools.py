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

KIND = {"list_dir": "read", "read_file": "read", "symbols": "read", "view_image": "read", "search": "read", "glob": "read", "write_file": "edit",
        "edit_file": "edit", "run_command": "exec", "web_fetch": "net", "web_search": "net", "web_download": "edit"}

SPECS = [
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


SHELL_HINTS = ((re.compile(r"^(cat|head|tail|less|more)\s+[^|<>;&]*$"), "read_file", "read_file shows the file with line numbers and notes that you read it, which edit_file relies on"),
               (re.compile(r"^(grep\s+(-\w*r|--recursive)|rg\s|ag\s|ack\s)"), "search", "search looks through the project for a pattern, skips ignored and data folders and lists file:line"),
               (re.compile(r"^find\s.*-i?name\b"), "glob", "glob finds files by name pattern and skips ignored folders"),
               (re.compile(r"^(curl|wget)\s.*https?://"), "web_fetch", "web_fetch reads a URL (HTML as Markdown, JSON indented), keeps the page for offset and find, and marks it as web content"),
               (re.compile(r"^(sed|perl)\s+(-\w*i|--in-place)"), "edit_file", "edit_file changes text and shows what changed; after sed -i, read the file again before edit_file changes it"))
SHELL_HINT_LIMIT = 3
SEARCH_STREAK = 3
PAGE_CACHE_S, PAGE_CACHE_SIZE = 600, 20


MAX_SUGGEST_FILES = 20_000


def _spill_output(text: str) -> str:
    """Persist oversized tool output so the model can read slices instead of re-running."""
    try:
        import hashlib
        import tempfile
        spill_dir = Path(tempfile.gettempdir()) / "manga-agent-output"
        spill_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
        path = spill_dir / f"out-{digest}.txt"
        if not path.exists():
            path.write_text(text, encoding="utf-8", errors="replace")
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

    def resolve(self, path: str | None, *, write: bool = False) -> Path:
        if path and "\n" in path:
            raise ToolError(f"path holds a line break, so the other arguments ended up inside it: {path.splitlines()[0]!r} … "
                            "Pass each argument (path, old_text, new_text, content) as its own field.")
        target = (self.root / (path or ".")).resolve()
        return target

    def missing(self, path: str, what: str = "file") -> ToolError:
        want = str(path or "").replace("\\", "/").strip("/").lower()
        name = want.rsplit("/", 1)[-1]
        found = []
        for count, file in enumerate(self._files(self.root)):
            if count >= MAX_SUGGEST_FILES:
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
            raise ToolError("Tool arguments must be a JSON object")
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
        try:
            if name in ("write_file", "edit_file", "web_download"):
                return [self.resolve(args.get("path"), write=True)]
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

    def _files(self, top: Path, name_glob: str | None = None):
        if top.is_file():
            yield top
            return
        by_path = bool(name_glob) and "/" in name_glob
        for folder, dirs, names in os.walk(top):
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
                path = Path(folder) / n
                if not name_glob or (_path_glob(path.relative_to(top).as_posix(), name_glob) if by_path else fnmatch.fnmatch(n, name_glob)):
                    yield path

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

    def _tool_read_file(self, path: str, offset: int = 1, limit: int = DEFAULT_READ_LINES) -> str:
        target = self.resolve(path)
        if target.is_dir():
            return f"{path} is a folder; its entries:\n{self._tool_list_dir(path)}"
        if not target.is_file():
            raise self.missing(path)
        data = target.read_bytes()
        if b"\0" in data[:8192]:
            raise ToolError(f"{path!r} is a binary file")
        self._stamp(target)
        lines = data.decode("utf-8", errors="replace").splitlines()
        start = max(1, int(offset))
        count = max(1, min(MAX_READ_LINES, int(limit)))
        chunk = lines[start - 1:start - 1 + count]
        body = "\n".join(f"{start + i:>6}\t{line}" for i, line in enumerate(chunk))
        more = len(lines) - (start - 1 + len(chunk))
        tail = f"\n… {more} more lines; continue with offset={start + len(chunk)}" if more > 0 else ""
        return clip(body + tail) if chunk else f"(file has {len(lines)} lines)"

    def _tool_symbols(self, path: str = ".", name: str | None = None) -> str:
        top = self.resolve(path)
        if top.is_file() and not name:
            rows = self._outline(top)
            return "\n".join(rows) or "No definitions found"
        needle = (name or "").lower()
        hits: list[str] = []
        for file in self._files(top):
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
        self.new_images.append((self.rel(target), f"data:{kind};base64,{base64.b64encode(target.read_bytes()).decode()}"))
        return f"Image {self.rel(target)} loaded; it is shown to you in the next message."

    def _tool_search(self, pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False, context: int = 0,
                     files_only: bool = False) -> str:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(pattern, flags)
            whole = None if re.search(r"\\[AZ]", pattern) else re.compile(pattern, flags | re.MULTILINE)
        except re.error as exc:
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
            if whole is not None and not whole.search(text):
                continue
            lines = text.splitlines()
            matched = [i for i, line in enumerate(lines) if regex.search(line)]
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
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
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
