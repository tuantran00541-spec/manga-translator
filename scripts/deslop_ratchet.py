#!/usr/bin/env python3
"""Ratchet on deslop-please diagnostics for the app-only scope."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HEADER = (
    "# Deslop architectural-debt ratchet for the app-only scan.\n"
    "# Only the entries below are suppressed; new diagnostics fail CI.\n"
    "# Each entry has a `# reason:` comment explaining why it remains.\n"
)
REASON_RE = re.compile(r"^#\s*reason:\s*(.*)$", re.IGNORECASE)
DEFAULT_ALLOW = Path("tools") / "deslop-allow.txt"
IGNORED_LINTS = "time-in-test,wide-directory"


def resolve_binary(bin_arg: str | None = None) -> str:
    candidate = bin_arg or os.environ.get("DESLOP_PLEASE_BIN")
    if candidate:
        if not Path(candidate).exists():
            found = shutil.which(candidate)
            if not found:
                raise FileNotFoundError(f"deslop-please binary not found: {candidate}")
            candidate = found
        return str(candidate)
    found = shutil.which("deslop-please")
    if not found:
        raise FileNotFoundError(
            "deslop-please binary not found; pass --bin, set DESLOP_PLEASE_BIN, or add it to PATH"
        )
    return found


def parse_allow(text: str) -> list[dict]:
    entries: list[dict] = []
    reason: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            match = REASON_RE.match(line)
            if match:
                reason = match.group(1).strip() or None
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        entries.append({"lint": parts[0], "key": parts[1].strip(), "reason": reason})
        reason = None
    return entries


def render_allow(entries: list[dict]) -> str:
    lines = [HEADER.rstrip("\n")]
    for entry in entries:
        reason = str(entry.get("reason") or "TODO").strip() or "TODO"
        lines.append(f"# reason: {reason}")
        lines.append(f"{entry['lint']} {entry['key']}")
    return "\n".join(lines) + "\n"


def update_allow_file(path: Path, diagnostics: list[dict]) -> list[tuple[str, str]]:
    old = parse_allow(path.read_text(encoding="utf-8")) if path.exists() else []
    reasons = {
        (entry["lint"], entry["key"]): entry["reason"]
        for entry in old
        if entry.get("reason") and str(entry["reason"]).strip().upper() != "TODO"
    }
    entries: list[dict] = []
    missing: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for diagnostic in diagnostics:
        if not isinstance(diagnostic, dict):
            continue
        pair = (str(diagnostic.get("lint") or ""), str(diagnostic.get("key") or ""))
        if not pair[0] or not pair[1] or pair in seen:
            continue
        seen.add(pair)
        reason = reasons.get(pair)
        if not reason:
            reason = "TODO"
            missing.append(pair)
        entries.append({"lint": pair[0], "key": pair[1], "reason": reason})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_allow(entries), encoding="utf-8")
    return missing


def evaluate_payload(payload, stale_entries: list[dict] | None = None) -> tuple[bool, list[str]]:
    if not isinstance(payload, dict):
        return False, ["deslop-please returned a non-object JSON payload"]
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, list):
        return False, ["deslop-please JSON payload is missing diagnostics"]
    try:
        fixed_allowed = int(payload.get("fixed_allowed") or 0)
    except (TypeError, ValueError):
        fixed_allowed = 0
    counts = Counter(
        str(diagnostic.get("lint") or "unknown")
        for diagnostic in diagnostics
        if isinstance(diagnostic, dict)
    )
    lines = [
        "deslop ratchet summary:",
        f"  unallowed diagnostics: {len(diagnostics)}",
    ]
    for lint, count in sorted(counts.items()):
        lines.append(f"    {lint}: {count}")
    lines.append(f"  fixed_allowed: {fixed_allowed}")

    ok = True
    if diagnostics:
        ok = False
        lines.append("Unallowed deslop diagnostics:")
        for diagnostic in diagnostics:
            if not isinstance(diagnostic, dict):
                lines.append(f"- {diagnostic!r}")
                continue
            lines.append(f"- [{diagnostic.get('lint')}] {diagnostic.get('key')}")
            if diagnostic.get("message"):
                lines.append(f"    {diagnostic.get('message')}")
            for note in (diagnostic.get("notes") or [])[:3]:
                lines.append(f"    note: {note}")
    if fixed_allowed > 0:
        ok = False
        lines.append("Stale allow entries (fixed; remove them from the allow file):")
        if stale_entries:
            for entry in stale_entries:
                lines.append(f"- [{entry.get('lint')}] {entry.get('key')}")
        else:
            suffix = "entry" if fixed_allowed == 1 else "entries"
            lines.append(f"  fixed_allowed reports {fixed_allowed} stale {suffix}")
    return ok, lines


def _copy_app(app_dir: Path, work_dir: Path) -> None:
    shutil.copytree(app_dir, work_dir / "app", ignore=shutil.ignore_patterns("__pycache__"))


def _scan_json(binary: str, work_dir: Path, allow_path: Path | None = None):
    command = [binary, "--lang", "py", "--ignore", IGNORED_LINTS]
    if allow_path is not None:
        command += ["--allow", str(allow_path)]
    command += ["--json", "app"]
    try:
        completed = subprocess.run(
            command, cwd=work_dir, capture_output=True, text=True, timeout=600,
        )
    except OSError as exc:
        raise RuntimeError(f"could not run deslop-please: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("deslop-please timed out") from exc
    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if completed.returncode not in (0, 1):
        detail = stderr or stdout
        raise RuntimeError(f"deslop-please failed with exit {completed.returncode}: {detail[:500]}")
    if not stdout:
        raise RuntimeError(
            f"deslop-please produced no JSON output (exit {completed.returncode})"
            + (f": {stderr[:500]}" if stderr else "")
        )
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"deslop-please returned invalid JSON: {exc}: {stdout[:300]}") from exc


def _stale_entries(binary: str, work_dir: Path, allow_path: Path) -> list[dict]:
    all_payload = _scan_json(binary, work_dir, allow_path=None)
    all_diags = all_payload.get("diagnostics") if isinstance(all_payload, dict) else []
    all_keys = {
        (str(diagnostic.get("lint")), str(diagnostic.get("key")))
        for diagnostic in (all_diags or [])
        if isinstance(diagnostic, dict)
    }
    text = allow_path.read_text(encoding="utf-8") if allow_path.exists() else ""
    return [entry for entry in parse_allow(text) if (entry["lint"], entry["key"]) not in all_keys]


def main(argv: list[str] | None = None, repo_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when deslop-please app-only diagnostics drift from the allowlist.")
    parser.add_argument("--bin", dest="binary", help="path to the deslop-please binary")
    parser.add_argument("--update-allow", action="store_true", help="regenerate the allow file entries from current diagnostics")
    parser.add_argument("--allow-file", help="override tools/deslop-allow.txt")
    args = parser.parse_args(argv)

    repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    app_dir = repo / "app"
    allow_path = Path(args.allow_file) if args.allow_file else repo / DEFAULT_ALLOW
    if not app_dir.is_dir():
        print(f"deslop_ratchet: app directory not found: {app_dir}", file=sys.stderr)
        return 2
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as exc:
        print(f"deslop_ratchet: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="deslop-ratchet-") as tmp:
        work_dir = Path(tmp)
        _copy_app(app_dir, work_dir)
        try:
            if args.update_allow:
                payload = _scan_json(binary, work_dir, allow_path=None)
                diagnostics = payload.get("diagnostics") if isinstance(payload, dict) else None
                if not isinstance(diagnostics, list):
                    print("deslop_ratchet: deslop-please payload is missing diagnostics", file=sys.stderr)
                    return 1
                missing = update_allow_file(allow_path, diagnostics)
                print(f"deslop_ratchet: wrote {len(diagnostics)} entries to {allow_path}")
                if missing:
                    print("deslop_ratchet: fill in `# reason:` for these entries:")
                    for lint, key in missing:
                        print(f"- [{lint}] {key}")
                    return 1
                return 0

            payload = _scan_json(binary, work_dir, allow_path=allow_path)
            stale: list[dict] | None = None
            if isinstance(payload, dict):
                try:
                    fixed_allowed = int(payload.get("fixed_allowed") or 0)
                except (TypeError, ValueError):
                    fixed_allowed = 0
                if fixed_allowed > 0:
                    try:
                        stale = _stale_entries(binary, work_dir, allow_path)
                    except RuntimeError:
                        stale = None
            ok, lines = evaluate_payload(payload, stale_entries=stale)
            print("\n".join(lines))
            return 0 if ok else 1
        except Exception as exc:
            print(f"deslop_ratchet: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
