from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import re


ACTIONS = ("allow", "ask", "deny")
CATEGORY = {"run_command": "bash", "read_file": "read", "list_dir": "read", "search": "read", "glob": "read",
            "read": "read", "view_image": "read", "symbols": "read", "write": "edit",
            "write_file": "edit", "edit_file": "edit", "browser": "webfetch",
            "web_fetch": "webfetch", "web_download": "webfetch", "web_search": "websearch",
            "task": "task", "spawn_agent": "task", "fan_out": "task", "skill": "skill"}
CLAUDE_CATEGORY = {"Bash": "bash", "Read": "read", "Edit": "edit", "Write": "edit", "WebFetch": "webfetch", "Task": "task"}
SETTINGS = {"user": (".manga-agent/settings.json", ".claude/settings.json"),
            "workspace": (".agents/settings.json", ".claude/settings.json", ".claude/settings.local.json")}
DEFAULT = [("read", ".env", "deny"), ("read", ".env.*", "deny"), ("read", "*.env", "deny"),
           ("edit", ".env", "deny"), ("edit", ".env.*", "deny"), ("edit", "*.env", "deny"),
           ("read", ".env.example", "allow"), ("read", ".env.sample", "allow"),
           ("read", "/proc/*/environ", "deny"),
           ("read", "*/.ssh/*", "deny"), ("read", ".ssh/*", "deny"),
           ("read", "*/.aws/*", "deny"), ("read", ".aws/*", "deny"),
           ("read", "*/.gnupg/*", "deny"), ("read", ".gnupg/*", "deny"),
           ("read", "*/.netrc", "deny"), ("read", ".netrc", "deny"),
           ("read", "*/.git-credentials", "deny"), ("read", ".git-credentials", "deny"),
           ("read", "*/.npmrc", "deny"), ("read", ".npmrc", "deny"),
           ("read", "*/.pypirc", "deny"), ("read", ".pypirc", "deny"),
           ("read", "*/.config/manga-translator/*", "deny"),
           ("read", "*/.manga-agent/mcp.json", "deny"),
           ("read", "*/.codex/auth.json", "deny"),
           ("read", "*/.claude/.credentials.json", "deny"),
           ("read", "*.pem", "deny"), ("edit", "*.pem", "deny"),
           ("read", "*.key", "deny"), ("edit", "*.key", "deny"),
           ("read", "*.p12", "deny"), ("read", "*.pfx", "deny"),
           ("read", "*credentials*", "deny"), ("edit", "*credentials*", "deny"),
           ("read", "id_rsa*", "deny"), ("read", "id_ed25519*", "deny"),
           ("read", "secrets.json", "deny"), ("edit", "secrets.json", "deny"),
           ("edit", ".git/*", "deny"), ("edit", "*/.git/*", "deny")] + [
    ("bash", pattern, "ask") for pattern in (
        "rm *-r*", "rm *-R*", "rm *--recursive*", "git reset --hard*", "git clean*", "git push*", "git config*", "git checkout -- *",
        "git restore*", "git branch -D*", "git stash drop*", "git stash clear*", "sudo *", "kill *", "pkill*", "killall*", "chmod -R*",
        "chown*", "dd *", "mkfs*", "*secret-tool*", "*find-generic-password*", "*find-internet-password*", "*cmdkey*", "*keyring.get_*")]
SAFE_COMMANDS = {"ls", "cat", "head", "tail", "wc", "pwd", "echo", "grep", "rg", "tree", "stat", "file", "du", "df", "sort", "uniq", "diff",
                 "which", "whoami", "date", "uname", "basename", "dirname", "realpath", "nl", "cut", "tr", "printf", "true", "id", "env"}
SAFE_GIT = {"status", "log", "diff", "show", "rev-parse", "ls-files", "blame", "describe", "shortlog"}
_GIT_UNSAFE_FLAGS = ("-c", "--config-env", "--ext-diff", "--textconv", "--exec-path", "--git-dir", "--work-tree", "--output", "--paginate")
SPLIT = re.compile(r"&&|\|\||&|;|\||\n")
_SUBST_TRICKS = re.compile(r"`|\$\(|<\(|>\(")
_REDIRECT_OPS = re.compile(r">>|>|<<|<")
_SHELL_OPS = re.compile(r"[><&]")
_GLOB_CHARS = re.compile(r"[*?\[\]]")
_READONLY_UNSAFE_EXPANSION = re.compile(r"[*?\[\]{}~$%]")
_PROC_ENVIRON = re.compile(r"/proc/(?:self|\d+|\$\$)/environ")
_DENY_GLOB_SAMPLES = (".env", ".env.local", ".env.production", "app.env", ".netrc", ".git-credentials", ".npmrc", ".pypirc", "secrets.json", "server.pem", "private.key", "id_rsa", "credentials.json")
_DEFAULT_RULES: list[tuple[str, str, str, str]] = [("default", *r) for r in DEFAULT]


def _mask_quotes(command: str) -> str:
    out: list[str] = []
    i, n, quote = 0, len(command), ""
    while i < n:
        c = command[i]
        if c == "\\" and i + 1 < n:
            out.append("  ")
            i += 2
            continue
        if quote:
            out.append(" ")
            if c == quote:
                quote = ""
        elif c in ("'", '"'):
            quote = c
            out.append(" ")
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _dequote(text: str) -> str:
    return text.replace("'", "").replace('"', "")


def _shell_parts(command: str) -> list[str]:
    masked = _mask_quotes(command)
    parts, start = [], 0
    for m in SPLIT.finditer(masked):
        parts.append(command[start:m.start()])
        start = m.end()
    parts.append(command[start:])
    return parts

Rule = tuple[str, str, str, str]


def _from_opencode(table: dict, scope: str) -> list[Rule]:
    rows = []
    for category, value in table.items():
        if isinstance(value, str) and value in ACTIONS:
            rows.append((scope, str(category), "*", value))
        elif isinstance(value, dict):
            rows += [(scope, str(category), str(pattern), action) for pattern, action in value.items() if action in ACTIONS]
    return rows


def _from_claude(table: dict, scope: str) -> list[Rule]:
    rows = []
    for action in ACTIONS:
        for item in table.get(action) or []:
            match = re.fullmatch(r"(\w+)(?:\((.*)\))?", str(item))
            if not match or match.group(1) not in CLAUDE_CATEGORY:
                continue
            pattern = (match.group(2) or "*").replace(":*", "*").removeprefix("domain:")
            rows.append((scope, CLAUDE_CATEGORY[match.group(1)], pattern, action))
    return rows


def load(workspace: Path, home: Path) -> list[Rule]:
    rows: list[Rule] = [("default", *r) for r in DEFAULT]
    for scope, base in (("user", home), ("workspace", workspace)):
        for name in SETTINGS[scope]:
            try:
                data = json.loads((base / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            found = []
            if isinstance(data.get("permission"), dict):
                found += _from_opencode(data["permission"], scope)
            if isinstance(data.get("permissions"), dict):
                found += _from_claude(data["permissions"], scope)
            rows += [r for r in found if scope == "user" or r[3] != "allow"]
    return rows


def describe(rules: list[Rule]) -> str:
    shown = [r for r in rules if r[0] != "default"]
    return "\n".join(f"{a} {c} {p}   ({s})" for s, c, p, a in shown) or "Chưa có luật nào (.agents/settings.json, ~/.manga-agent/settings.json)."


def _match(category: str, pattern: str, subject: str) -> bool:
    if pattern == "*":
        return True
    if pattern.startswith(("~", "$HOME")):
        pattern = str(Path.home()) + pattern.removeprefix("$HOME").removeprefix("~")
    if category in ("read", "edit"):
        pattern = pattern.replace("\\", "/")
        subject = subject.replace("\\", "/")
        if os.name == "nt":
            pattern = pattern.lower()
            subject = subject.lower()
    if fnmatch.fnmatchcase(subject, pattern):
        return True
    return category in ("read", "edit") and "/" not in pattern and fnmatch.fnmatchcase(subject.rsplit("/", 1)[-1], pattern)


def _verdict(rules: list[Rule], category: str, subject: str) -> str | None:
    found = None
    denied = False
    denied_scope: str | None = None
    allowed_after = False
    for scope, rule_category, pattern, action in rules:
        if rule_category in (category, "*") and _match(category, pattern, subject):
            if action == "deny":
                denied, denied_scope, allowed_after = True, scope, False
            elif action == "allow":
                if denied and scope == denied_scope:
                    allowed_after = True
                found = action
            else:
                found = action
    if denied and not allowed_after:
        return "deny"
    return found


WRITERS = {"cp", "mv", "rm", "ln", "touch", "tee", "chmod", "chown", "install", "truncate", "dd", "rsync", "patch", "sed", "perl", "unzip", "tar"}


def _glob_matches_denied(specific: list[Rule], token: str, categories: tuple[str, ...]) -> bool:
    if not _GLOB_CHARS.search(token):
        return False
    base = token.replace("\\", "/").rsplit("/", 1)[-1]
    for sample in _DENY_GLOB_SAMPLES:
        if fnmatch.fnmatchcase(sample, base) or fnmatch.fnmatchcase(sample, token.replace("\\", "/")):
            if any(_verdict(specific, c, sample) == "deny" for c in categories):
                return True
    for _scope, rule_category, pattern, action in specific:
        if action != "deny" or rule_category not in (*categories, "*"):
            continue
        clean_pat = pattern.replace("\\", "/")
        if not _GLOB_CHARS.search(clean_pat):
            if fnmatch.fnmatchcase(clean_pat, token.replace("\\", "/")) or fnmatch.fnmatchcase(clean_pat.rsplit("/", 1)[-1], base):
                return True
    return False


def _names_denied_path(rules: list[Rule], command: str) -> bool:
    specific = [r for r in rules if r[2] not in ("*", "**")]
    for part in _shell_parts(command):
        masked = _mask_quotes(part)
        words = part.split()
        writes = bool(words) and (words[0].rsplit("/", 1)[-1] in WRITERS or ">" in masked)
        categories = ("edit", "read") if writes else ("read",)
        for token in re.split(r"[\s<>|&;()=]+", part):
            token = _dequote(token).removeprefix("./").replace("\\", "/")
            if not token or token.startswith("-"):
                continue
            if any(_verdict(specific, c, token) == "deny" for c in categories):
                return True
            if _glob_matches_denied(specific, token, categories):
                return True
    return False


def subjects(name: str, args: dict, path_of) -> list[str]:
    if name == "run_command":
        return [part.strip() for part in _shell_parts(str(args.get("command") or "")) if part.strip()]
    if name in ("read_file", "list_dir", "search", "glob", "write_file", "edit_file", "view_image", "symbols"):
        return [path_of(args.get("path") or ".")]
    if name in ("read", "write", "browser"):
        # One-door tools carry paths inside q / paths / files[].path; surface
        # every candidate token so DEFAULT deny (.env, .git/*, *.pem) applies
        # exactly like the legacy tools. Tokens that are not paths simply
        # match no deny pattern.
        def _strip_range(raw_tok: str) -> str:
            t = re.sub(r"\s*\[[^\]]*\]\s*$", "", str(raw_tok).strip().strip("'\""))
            return re.sub(r":(-?\d+(?::\d*)?|-?\d+-\d+)\s*$", "", t)

        out: list[str] = []
        q = str(args.get("q") or "")
        for token in re.split(r"[\s,;]+", q):
            token = _strip_range(token)
            if token and token not in ("all", "search", "outline", "web", "open", "snap", "scroll", "click", "type"):
                out.append(path_of(token))
        for key in ("paths", "files"):
            entries = args.get(key)
            if isinstance(entries, str):
                try:
                    entries = json.loads(entries)
                except ValueError:
                    entries = [entries]
            if isinstance(entries, list):
                for item in entries:
                    raw = item.get("path") if isinstance(item, dict) else item
                    if raw:
                        out.append(path_of(_strip_range(raw)))
                    if isinstance(item, dict) and item.get("move"):
                        out.append(path_of(str(item["move"]).strip()))
        if args.get("path"):
            out.append(path_of(_strip_range(args["path"])))
        if args.get("move"):
            out.append(path_of(str(args["move"]).strip()))
        return out or [path_of(".")]
    if name in ("web_fetch", "web_download"):
        subs = [str(args.get("url") or "")]
        if name == "web_download" and args.get("path"):
            subs.append(path_of(args["path"]))
        return subs
    if name == "web_search":
        return [str(args.get("query") or "")]
    if name in ("task", "spawn_agent"):
        return [str(args.get("agent") or "explore")]
    if name == "skill":
        return [str(args.get("name") or "")]
    return []


def check(rules: list[Rule], name: str, args: dict, path_of) -> str | None:
    category = "mcp" if name.startswith("mcp__") else CATEGORY.get(name)
    if category is None:
        return None
    subs = [name] if category == "mcp" else subjects(name, args, path_of)
    verdicts = [_verdict(rules, category, s) for s in subs]
    if name == "read":
        q_raw = str(args.get("q") or "").strip()
        ql = q_raw.lower()
        if ql.startswith(("http://", "https://")):
            verdicts.append(_verdict(rules, "webfetch", q_raw.split()[0]))
        elif ql.startswith("web "):
            rest = q_raw[4:].strip()
            first = (rest.split()[:1] or [""])[0]
            if first.lower().startswith(("http://", "https://")):
                verdicts.append(_verdict(rules, "webfetch", first))
            elif rest:
                verdicts.append(_verdict(rules, "websearch", rest))
    if name == "run_command" and _names_denied_path(rules, str(args.get("command") or "")):
        verdicts.append("deny")
    if "deny" in verdicts:
        return "deny"
    if "ask" in verdicts:
        return "ask"
    command = str(args.get("command") or "")
    shell_tricks = name == "run_command" and bool(
        _SUBST_TRICKS.search(command) or _SHELL_OPS.search(_mask_quotes(command)))
    if verdicts and all(v == "allow" for v in verdicts):
        return "ask" if shell_tricks else "allow"
    return None


def _git_has_unsafe_flag(words: list[str]) -> bool:
    for w in words[1:]:
        clean = _dequote(w)
        if clean == "-c" or clean.startswith("-c"):
            return True
        if any(clean == flag or clean.startswith(flag + "=") for flag in _GIT_UNSAFE_FLAGS):
            return True
    return False


def safe_readonly(command: str) -> bool:
    masked = _mask_quotes(command)
    if _SUBST_TRICKS.search(command) or _REDIRECT_OPS.search(masked) or _READONLY_UNSAFE_EXPANSION.search(masked):
        return False
    if _PROC_ENVIRON.search(_dequote(command)):
        return False
    if _names_denied_path(_DEFAULT_RULES, command):
        return False
    parts = [p.strip() for p in _shell_parts(command) if p.strip()]
    for part in parts:
        words = part.split()
        if not words:
            continue
        if words[0] == "git" and len(words) > 1 and words[1] in SAFE_GIT and not _git_has_unsafe_flag(words):
            continue
        if words[0] == "env" or words[0] not in SAFE_COMMANDS or _writes_or_runs(words):
            return False
    return bool(parts)


_OUTPUT_FLAG = {"sort": "o", "tree": "o"}


def _writes_or_runs(words: list[str]) -> bool:
    name, rest = words[0], [_dequote(w) for w in words[1:]]
    if name == "rg" and any(w.startswith("--pre") for w in rest):
        return True
    if name in _OUTPUT_FLAG and any(w.startswith("--output") or (re.fullmatch(r"-[A-Za-z]+.*", w) and _OUTPUT_FLAG[name] in w.split("=")[0]) for w in rest):
        return True
    if name == "uniq" and len([w for w in rest if not w.startswith("-")]) > 1:
        return True
    return name == "date" and any(w.startswith(("-s", "--set")) for w in rest)
