#!/usr/bin/env python3
"""Run ONE chapter through project mode (gate: Decision2 before next chapter).

Usage: run_chapter.py <n>
Lane: TokenRouter moonshotai/kimi-k3.2-flash first, with River
deepseek-ai/DeepSeek-V4.1-Flash-1214 configured as both-lane fallback on the
live job (quota 402 -> circuit breaker -> fallback engages mid-job, no
restart, no transcript replay from scratch). Once River serves a request,
state.lane switches and later chapters + memory use River directly.
State: state.json. Logs: server-ch<n>.log, ledger-external.jsonl.
No timeout on the chapter run.
"""
import json, os, subprocess, sys, time, urllib.request, uuid
from pathlib import Path

WT = Path.home() / "workspace/manga-main"
OUT = Path.home() / "workspace/project-academy-veteran-20261230"
PY = str(Path.home() / "workspace/manga-main/.venv/bin/python")
N = int(sys.argv[1])
BASE_URL = "https://asurascans.com/comics/the-academy-veteran-breaks-the-game-c987e2a8/chapter/"
LANES = {
    "tokenrouter": {"provider": "tokenrouter", "model": "moonshotai/kimi-k3.2-flash",
                    "label": "TokenRouter", "api_base": "https://api.tokenrouter.com/v1",
                    "connector": "custom.tokenrouter", "host": "api.tokenrouter.com"},
    "river": {"provider": "river", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
              "label": "River", "api_base": "https://api.river.ai/v1",
              "connector": "custom.river", "host": "api.river.ai"},
}

state_f = OUT / "state.json"
state = json.loads(state_f.read_text()) if state_f.exists() else {}
state.setdefault("lane", "tokenrouter")
state.setdefault("lane_switches", [])


def save_state():
    state_f.write_text(json.dumps(state, indent=1, ensure_ascii=False))


env = dict(os.environ)
env.update({
    "XDG_CONFIG_HOME": str(OUT / "xdg"),
    "MANGA_PROJECT_MODE_STORE": str(OUT / "projects.json"),
    "MANGA_PROJECT_MEMORY_DIR": str(OUT / "project_memory"),
    "AV_CHAPTER": str(N),
    # 6GB cell: production defaults thrash/OOM (2026-12-27 ch1 evidence).
    "MANGA_PIPELINE_DEFAULT_WORKERS": "2",  # bench 2026-12-29: w2/intra1/ser0 5.05s/slice vs w1 7.04, boxes identical
    "WORKERS": "1",
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "MANGA_ORT_OPENVINO_CACHE_DIR": str(OUT / "ov-cache"),
    "MANGA_ORT_SERIALIZE_INFERENCE": "0",
    "MANGA_ORT_CPU_MEM_ARENA": "0",
    "MANGA_ORT_MEM_PATTERN": "0",
    "MANGA_ORT_INTRA_OP_THREADS": "1",
    "MANGA_ORT_OPENVINO_THREADS": "1",
    "MANGA_ORT_OPENVINO_STREAMS": "1",
    "MANGA_OCR_IMAGE_CACHE_MB": "0",
    "MANGA_PARALLEL_CLEAN": "0",
    "MANGA_ORT_PROVIDER": "cpu",
    "PYTHONMALLOC": "malloc",
    "MALLOC_TRIM_THRESHOLD_": "65536",
})

# Configure both custom providers with surrogate credentials (isolated XDG).
setup = f"""
import sys
sys.path.insert(0, {str(WT)!r})
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry
from app.secret_store import set_provider_config, set_provider_api_key, provider_key_status, store_source
for lane in {list(LANES.values())!r}:
    set_provider_config(lane["provider"], label=lane["label"], protocol="openai", api_base=lane["api_base"])
    set_provider_api_key(lane["provider"], dynamic_credential_entry(lane["connector"])["surrogate"], provider_label=lane["label"])
    print(lane["provider"], provider_key_status(lane["provider"], provider_label=lane["label"]))
print("store_source", store_source())
"""
r = subprocess.run([PY, "-c", setup], env=env, capture_output=True, text=True)
print(r.stdout.strip(), flush=True)
if r.returncode != 0:
    print(r.stderr[-2000:], flush=True)
    raise SystemExit("provider setup failed")

log = open(OUT / f"server-ch{N}.log", "a")
server = subprocess.Popen([PY, str(OUT / "server_runner.py")], env=env,
                          stdout=log, stderr=subprocess.STDOUT)


def api(method, path, body=None, timeout=180):
    req = urllib.request.Request(
        "http://127.0.0.1:8127" + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0",
                 "Origin": "http://127.0.0.1:8127"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except Exception as e:
        detail = e.read().decode()[:2000] if hasattr(e, "read") else ""
        raise RuntimeError(f"{method} {path}: {e} {detail}") from e


def upload(files):
    boundary = "----muse" + uuid.uuid4().hex
    parts = []
    for f in files:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; "
            f"filename=\"{f.name}\"\r\nContent-Type: image/webp\r\n\r\n".encode()
            + f.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                 f"name=\"comic_format\"\r\n\r\nmanhwa\r\n".encode())
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        "http://127.0.0.1:8127/api/chapter/upload", method="POST",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "User-Agent": "Mozilla/5.0", "Origin": "http://127.0.0.1:8127"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=900).read())
    except Exception as e:
        detail = e.read().decode()[:2000] if hasattr(e, "read") else ""
        raise RuntimeError(f"upload: {e} {detail}") from e


def ledger_summary():
    agg = {}
    lf = OUT / "ledger-external.jsonl"
    if not lf.exists():
        return agg
    for line in lf.open():
        try:
            row = json.loads(line)
        except Exception:
            continue
        if row.get("phase") != "end":
            continue
        key = (row.get("host", ""), row.get("model", ""))
        a = agg.setdefault(key, {"req": 0, "prompt": 0, "completion": 0,
                                 "cached": 0, "cost": 0.0, "err": 0})
        a["req"] += 1
        u = row.get("usage") or {}
        a["prompt"] += u.get("prompt_tokens") or u.get("input_tokens") or 0
        a["completion"] += u.get("completion_tokens") or u.get("output_tokens") or 0
        a["cached"] += (u.get("cached_tokens") or u.get("prompt_cache_hit_tokens")
                        or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        a["cost"] += u.get("cost") or u.get("total_cost") or u.get("cost_usd") or 0
        if (row.get("status") or 0) >= 400:
            a["err"] += 1
    return agg


try:
    for _ in range(300):
        try:
            cfg = api("GET", "/api/project_mode/config", timeout=3)
            break
        except Exception:
            if server.poll() is not None:
                raise SystemExit(f"server exited rc={server.returncode}; see server-ch{N}.log")
            time.sleep(1)
    else:
        raise SystemExit("server did not start")
    print("server up", json.dumps(cfg)[:200], flush=True)

    lane = LANES[state["lane"]]
    if not state.get("project_id"):
        project = api("POST", "/api/project_mode/projects", {
            "name": "The Academy Veteran Breaks the Game",
            "comic_format": "manhwa", "target_lang": "vi",
            "provider": lane["provider"], "model": lane["model"],
            "story_notes": "Học viện/game: giữ tên riêng, thuật ngữ hệ thống/game nhất quán, xưng hô theo quan hệ học viên-giáo viên.",
        })["project"]
        state["project_id"] = project["id"]
        save_state()
        print("project created", state["project_id"], "lane", state["lane"], flush=True)
    pid = state["project_id"]

    ch_key = f"ch{N}"
    if not state.get(ch_key, {}).get("source_chapter_id"):
        files = sorted(p for p in (OUT / "source" / f"chapter-{N}").iterdir()
                       if p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png"))
        print(f"upload chapter {N}: {len(files)} images", flush=True)
        up = upload(files)
        cid = up["chapter_id"]
        print("uploaded chapter_id", cid, "slices", len(up.get("pages", [])), flush=True)
        ch = api("POST", f"/api/project_mode/projects/{pid}/chapters",
                 {"url": BASE_URL + str(N), "title": f"Chapter {N}",
                  "source_chapter_id": cid})["chapter"]
        state[ch_key] = {"source_chapter_id": cid, "project_chapter_id": ch["id"],
                         "source_images": len(files), "slices": len(up.get("pages", []))}
        save_state()

    proj = api("GET", f"/api/project_mode/projects/{pid}")["project"]
    mine = [c for c in proj["chapters"] if c["title"] == f"Chapter {N}"][0]
    print("chapter state before run:", mine["state"], "project provider",
          proj.get("provider"), proj.get("model"), flush=True)
    if mine["state"] == "done":
        print("already done", json.dumps(mine, ensure_ascii=False), flush=True)
    else:
        if mine["state"] == "error":
            api("PATCH", f"/api/project_mode/projects/{pid}/chapters/{mine['id']}",
                {"state": "todo", "error": ""})
        started = time.time()
        print(api("POST", f"/api/project_mode/projects/{pid}/run"), flush=True)
        fallback_set_for = ""
        last = ""
        while True:  # no timeout: until done/error (user order)
            try:
                proj = api("GET", f"/api/project_mode/projects/{pid}", timeout=60)["project"]
            except Exception as e:
                print("poll retry:", e, flush=True)
                time.sleep(20)
                continue
            mine = [c for c in proj["chapters"] if c["title"] == f"Chapter {N}"][0]
            job_id = mine.get("job_id") or ""
            job = {}
            if job_id:
                try:
                    job = api("GET", f"/api/ai_mode/jobs/{job_id}", timeout=30)
                except Exception:
                    job = {}
                # Configure River fallback on the live job (both lanes).
                if (state["lane"] == "tokenrouter" and fallback_set_for != job_id
                        and job.get("status") not in ("completed", "completed_with_blockers",
                                                      "failed", "error", "cancelled")):
                    target = {"provider": "tokenrouter", "model": LANES["tokenrouter"]["model"],
                              "fallback_provider": "river",
                              "fallback_model": LANES["river"]["model"]}
                    try:
                        res = api("POST", f"/api/ai_mode/jobs/{job_id}/route",
                                  {"vision": target, "text": target}, timeout=60)
                        fallback_set_for = job_id
                        print("fallback configured river DS1214:",
                              json.dumps(res, ensure_ascii=False)[:500], flush=True)
                    except Exception as e:
                        print("fallback config retry:", e, flush=True)
            agg = ledger_summary()
            river_req = sum(v["req"] for (h, _m), v in agg.items() if h == "api.river.ai")
            if river_req and state["lane"] != "river":
                state["lane"] = "river"
                state["lane_switches"].append({
                    "chapter": N, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "from": "tokenrouter/moonshotai/kimi-k3.2-flash",
                    "to": "river/deepseek-ai/DeepSeek-V4.1-Flash-1214",
                    "river_requests_seen": river_req})
                save_state()
                print("LANE SWITCH -> river DS1214", flush=True)
            line = json.dumps({
                "elapsed_s": round(time.time() - started),
                "chapter": mine["state"], "job_status": job.get("status"),
                "stage": job.get("stage") or job.get("current_stage"),
                "progress": job.get("progress"), "message": str(job.get("message") or "")[:160],
                "ledger": {f"{h}/{m}": v for (h, m), v in agg.items()},
            }, ensure_ascii=False)
            if line != last:
                print(line, flush=True)
                last = line
            if mine["state"] in ("done", "error") or (mine["state"] == "todo" and job.get("status") == "cancelled"):
                state[ch_key].update(
                    state=mine["state"], chapter_id=mine.get("chapter_id") or "",
                    job_id=job_id, error=mine.get("error") or "",
                    warning=mine.get("warning") or "",
                    wall_s=round(time.time() - started))
                save_state()
                if job_id:
                    try:
                        snap = api("GET", f"/api/ai_mode/jobs/{job_id}", timeout=60)
                        (OUT / f"job-ch{N}.json").write_text(
                            json.dumps(snap, indent=1, ensure_ascii=False))
                    except Exception as e:
                        print("job snapshot failed:", e, flush=True)
                break
            time.sleep(15)
    md = api("GET", f"/api/project_mode/projects/{pid}/memory-chapter")["markdown"]
    (OUT / f"memory_chapter_after_ch{N}.md").write_text(md, encoding="utf-8")
    (OUT / "memory_chapter.md").write_text(md, encoding="utf-8")
    print("FINAL", json.dumps(state[ch_key], ensure_ascii=False), flush=True)
    print("LEDGER", json.dumps({f"{h}/{m}": v for (h, m), v in ledger_summary().items()},
                               ensure_ascii=False), flush=True)
    print(md, flush=True)
finally:
    server.terminate()
    try:
        server.wait(timeout=30)
    except Exception:
        server.kill()

# If lane switched, point the project at River for later chapters/memory.
if state.get("lane") == "river":
    store_f = OUT / "projects.json"
    if store_f.exists():
        data = json.loads(store_f.read_text())
        for p in data.get("projects", []):
            if p.get("id") == state.get("project_id"):
                p["provider"] = "river"
                p["model"] = LANES["river"]["model"]
        store_f.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        print("project store provider -> river DS1214", flush=True)
