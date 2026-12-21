#!/usr/bin/env python3
"""Chunk driver: run an arm in fresh-process segments (default 50 pages),
resume-aware. Usage: drive_arm.py <P|R> [chunk]"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT

arm = sys.argv[1]
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 50
env = dict(os.environ)
env["MANGA_CTD_RS_POST"] = "0" if arm == "P" else "1"

rows_path = OUT / "results" / f"arm_{arm}_pages.jsonl"


def done_pages():
    done = set()
    if rows_path.exists():
        for line in open(rows_path):
            try:
                done.add(json.loads(line)["page"])
            except Exception:
                pass
    return done


fails = {}
while True:
    done = done_pages()
    todo = [i for i in range(146) if i not in done]
    if not todo:
        print(f"[{arm}] ALL DONE", flush=True)
        break
    start = todo[0]
    end = start
    while end + 1 in todo and end - start + 1 < chunk:
        end += 1
    if fails.get(start, 0) >= 2:
        end = start
    print(f"[{arm}] segment {start}-{end} (done={len(done)})", flush=True)
    log = open(OUT / "results" / f"arm_{arm}_{start}_{end}.log", "w")
    t0 = time.time()
    r = subprocess.run([sys.executable, str(HERE / "arm_run.py"), arm, str(start), str(end)],
                       env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    new_done = done_pages()
    gained = len(new_done) - len(done)
    print(f"[{arm}] segment {start}-{end} rc={r.returncode} gained={gained} wall={time.time()-t0:.0f}s", flush=True)
    if gained == 0:
        fails[start] = fails.get(start, 0) + 1
        if fails[start] >= 4:
            print(f"[{arm}] HARD FAIL page {start} after {fails[start]} attempts", flush=True)
            sys.exit(1)
        time.sleep(20)
