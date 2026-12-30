#!/usr/bin/env python3
"""Watchdog/resume for Academy Veteran project run (VM-reset safe).

Idempotent: python3 watchdog.py resume
Runs next unfinished step only: chapter N (project mode) -> Decision2 6q
score -> chapter N+1. Never re-runs a done chapter, never re-scores a
scored chapter (scores.jsonl checkpoint), never starts N+1 before N is
scored. Logs/state under ~/workspace/project-grandduke-20261229/.
"""
import json, subprocess, sys, time
from pathlib import Path

OUT = Path.home() / "workspace/project-academy-veteran-20261230"
PY = str(Path.home() / "workspace/manga-main/.venv/bin/python")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} watchdog: {msg}"
    print(line, flush=True)
    with open(OUT / "PROGRESS.log", "a") as f:
        f.write(line + "\n")


def state():
    f = OUT / "state.json"
    return json.loads(f.read_text()) if f.exists() else {}


def chapter_done(n):
    info = state().get(f"ch{n}", {})
    return info.get("state") == "done", info


def chapter_scored(n):
    f = OUT / "decision" / f"summary-ch{n}.json"
    if not f.exists():
        return False
    try:
        s = json.loads(f.read_text())
        return s.get("scored", 0) >= s.get("images", 1) and s.get("images", 0) > 0
    except Exception:
        return False


def run(cmd, logname):
    log(f"exec {' '.join(cmd)} -> {logname}")
    with open(OUT / logname, "a") as lf:
        return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode


def resume():
    for n in range(1, 5):
        done, info = chapter_done(n)
        if not done:
            rc = run([PY, str(OUT / "run_chapter.py"), str(n)], f"run-ch{n}.log")
            done, info = chapter_done(n)
            if not done:
                log(f"ch{n} not done after run rc={rc} info={info}; stop")
                return 1
        if not chapter_scored(n):
            cid = info.get("chapter_id") or info.get("source_chapter_id")
            rc = run([PY, str(OUT / "decision6.py"), str(n), cid],
                     f"decision-ch{n}.log")
            if not chapter_scored(n):
                log(f"ch{n} scoring incomplete rc={rc}; stop before ch{n + 1}")
                return 1
        log(f"ch{n} done+scored")
    log("all 4 chapters done+scored")
    return 0


if __name__ == "__main__":
    sys.exit(resume() if (len(sys.argv) > 1 and sys.argv[1] == "resume") else 0)
