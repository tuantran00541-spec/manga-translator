#!/usr/bin/env python3
"""Real-manga benchmark runner.

Runs one config x one chapter through the app's native AI-mode job
(scripts/ai_mode_run.py, same path as the ai-mode-run workflow) and collects
every intermediate artifact into the proposal's benchmark/ layout.

The server must already be running with this config's env vars exported
(the workflow exports them job-wide before starting uvicorn); this script
verifies the process env matches benchmark/configs.json before running.
Series memory is seeded from --seed (a fresh copy per config chain) and the
job carries it forward via --series-url, which names the series without
downloading from the URL: the chapter pages always come from the local zip.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

TOGGLES = (
    "MANGA_TRANSLATION_LEGACY_PROMPT",
    "MANGA_TRANSLATION_NO_RETRIEVAL",
    "MANGA_TRANSLATION_ADAPTIVE_BUDGET",
    "MANGA_TRANSLATION_STABLE_PREFIX",
)
SECRET_PATTERNS = re.compile(r"minirouter_api_key|nvidia_api_key|gemini_api_key|api_key\s*[:=]\s*\S|sk-[A-Za-z0-9]{8,}", re.I)


def _env_on(name):
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}


def _load_configs(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _check_env(expected):
    mismatches = []
    for name, want in expected.items():
        got = _env_on(name)
        if want.strip() in {"1", "true", "yes"} and not got:
            mismatches.append(f"{name} should be on, is {os.getenv(name, '')!r}")
        if want.strip() not in {"1", "true", "yes"} and got:
            mismatches.append(f"{name} should be off, is {os.getenv(name, '')!r}")
    return mismatches


def _preflight(config_letter, env):
    from app.translation import prompts
    from app.translation.context import ChapterMemory
    system = prompts.system_prompt("Vietnamese", "vi", setting="murim")
    glossary = {"names": [{"source": f"AncientName{i:03d}", "target": f"Name{i:03d}"} for i in range(100)]
                + [{"source": "Merlin", "target": "Merlin"}, {"source": "Arthur", "target": "Arthur"}]}
    memory = ChapterMemory(glossary=glossary)
    prompt = prompts.vision_user_prompt(memory, "English", [{"id": "1", "source_text": "Merlin Arthur"}], slice_number=2)
    checks = {
        "config": config_letter,
        "linear_z_policy": all(rule in system for rule in ("Z order", "original script direction", "in input order", "verified_balloon")),
        "vision_full_glossary": "AncientName099" in prompt,
        "default_experiments_off": not any(_env_on(name) for name in env),
    }
    checks["ok"] = all(value for key, value in checks.items() if key != "config")
    return checks


def _copy_tree(src, dst):
    if not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(src.iterdir()):
        if path.is_file():
            shutil.copy2(path, dst / path.name)
            count += 1
    return count


def _copy_glob(src_dir, dst, patterns):
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    for pattern in patterns:
        for path in sorted(src_dir.glob(pattern)):
            if path.is_file():
                shutil.copy2(path, dst / path.name)
                count += 1
    return count


def _secret_scan(root):
    hits = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".txt", ".md", ".log"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for found in SECRET_PATTERNS.findall(text):
            hits.append({"file": str(path.relative_to(root)), "match": found[:24]})
    return hits


def _percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (rank - low), 3)


def _usage_totals(calls):
    totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
              "reasoning_tokens": 0, "cache_hit_tokens": 0, "cache_miss_tokens": 0,
              "total_tokens": 0, "cost_usd": 0.0}
    missing = {"reasoning_tokens", "cache_hit_tokens", "cache_miss_tokens"}
    cost_seen = False
    latencies = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        totals["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(call.get(key), (int, float)):
                totals[key] += int(call[key])
        for key in ("reasoning_tokens", "cache_hit_tokens", "cache_miss_tokens"):
            if isinstance(call.get(key), (int, float)):
                totals[key] += int(call[key])
                missing.discard(key)
        if isinstance(call.get("cost_usd"), (int, float)):
            totals["cost_usd"] += float(call["cost_usd"])
            cost_seen = True
        if isinstance(call.get("elapsed_s"), (int, float)):
            latencies.append(float(call["elapsed_s"]))
    if not totals["calls"]:
        return None, None
    totals["cost_usd"] = round(totals["cost_usd"], 6) if cost_seen else None
    for key in missing:
        totals[key] = None
    latency = [_percentile(latencies, 50), _percentile(latencies, 95)] if latencies else None
    return totals, latency


def _translation_responses(manifest):
    regions = []
    for page_index, page in enumerate(manifest.get("pages") or []):
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict):
                continue
            region = obj.get("region") or {}
            regions.append({
                "slice": page_index + 1,
                "source_page": page.get("source_page"),
                "slice_index": page.get("slice_index"),
                "id": obj.get("id"),
                "source": obj.get("source_read") or obj.get("auto_ocr_text") or obj.get("ocr_text") or "",
                "translation": obj.get("translation") or obj.get("auto_translation") or "",
                "role": obj.get("typography_role"),
                "container": obj.get("container"),
                "speaker": obj.get("speaker"),
                "box": [region.get("x1"), region.get("y1"), region.get("x2"), region.get("y2")],
                "source_boxes": obj.get("source_boxes") or [],
                "translation_model": obj.get("translation_model"),
                "translation_source": obj.get("translation_source"),
            })
    return regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list("K"))
    parser.add_argument("--chapter", required=True, choices=("336", "337", "338"))
    parser.add_argument("--pages", type=int, default=0, help="first N raw pages; 0 = all")
    parser.add_argument("--configs", default=str(REPO / "benchmark" / "configs.json"))
    parser.add_argument("--data-dir", default=str(REPO / "benchmark" / "data"))
    parser.add_argument("--seed", default=None, help="series_memory.json seed path; written only with --seed-series")
    parser.add_argument("--seed-series", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--translate-provider", default=None)
    parser.add_argument("--translate-model", default=None)
    parser.add_argument("--budget-usd", type=float, default=0.30)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--max-minutes", type=int, default=280)
    args = parser.parse_args()

    configs = _load_configs(args.configs)
    config = configs["configs"][args.config]
    chapter = configs["chapters"][args.chapter]
    model = args.model or configs["model"]
    translate_provider = args.translate_provider or configs["translate_provider"]
    translate_model = (args.translate_model or model) if translate_provider else None
    chapter_url = chapter["url"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mismatches = _check_env(config["env"])
    if mismatches:
        print("config env mismatch: " + "; ".join(mismatches), file=sys.stderr)
        return 2
    preflight = _preflight(args.config, config["env"])
    (out / "preflight.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=1), encoding="utf-8")
    if not preflight["ok"]:
        print(f"preflight failed: {preflight}", file=sys.stderr)
        return 2
    print(f"preflight ok: config {args.config} ({config['label']})", flush=True)

    from app import series_memory
    series_key = series_memory.series_key(chapter_url)
    series_path = Path("data") / "series" / f"{series_key}.json"
    series_before = None
    if series_path.is_file():
        series_before = json.loads(series_path.read_text(encoding="utf-8"))
    if args.seed_series:
        if not args.seed:
            print("--seed-series needs --seed", file=sys.stderr)
            return 2
        seed = json.loads(Path(args.seed).read_text(encoding="utf-8"))
        series_memory.save(series_key, seed)
        series_before = series_memory.load(series_key)
        print(f"seeded series {series_key}: names={len(series_before['names'])} "
              f"terms={len(series_before['terms'])} address={len(series_before['address'])} "
              f"characters={len(series_before['characters'])}", flush=True)
    if series_before is not None:
        (out / "series_memory_before.json").write_text(
            json.dumps(series_before, ensure_ascii=False, indent=1), encoding="utf-8")

    raw_dir = REPO / chapter["raw_dir"]
    pages = sorted(p for p in raw_dir.iterdir() if p.is_file())
    if args.pages > 0:
        pages = pages[: args.pages]
    if not pages:
        print(f"no raw pages in {raw_dir}", file=sys.stderr)
        return 2
    raw_out = out / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    for page in pages:
        shutil.copy2(page, raw_out / page.name)
    zip_path = out / "input" / f"nano-machine-ch{args.chapter}-{len(pages)}pages.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for page in pages:
            zf.write(page, arcname=page.name)
    print(f"input: {len(pages)} raw pages -> {zip_path}", flush=True)

    run_log = out / "run.log"
    cmd = [sys.executable, str(REPO / "scripts" / "ai_mode_run.py"),
           "--chapter-zip", str(zip_path),
           "--provider", "minirouter", "--model", model,
           "--target-lang", configs.get("target_lang", "vi"),
           "--budget-usd", str(args.budget_usd),
           "--execution-mode", "chapter", "--images-per-request", "2",
           "--series-url", chapter_url,
           "--poll-seconds", "30", "--max-minutes", str(args.max_minutes)]
    print("running native job: " + " ".join(cmd), flush=True)
    with open(run_log, "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    log_text = run_log.read_text(encoding="utf-8", errors="replace")
    job_match = re.search(r"^job: (\S+)", log_text, re.M)
    chapter_match = re.search(r"chapter (\S+), \d+ pages", log_text)
    job_id = job_match.group(1) if job_match else None
    chapter_id = chapter_match.group(1) if chapter_match else None
    print(f"native job exit={proc.returncode} job_id={job_id} chapter_id={chapter_id}", flush=True)
    if not chapter_id:
        print("native job failed before chapter upload; see run.log", file=sys.stderr)
        return 1

    snapshot = {}
    if job_id:
        try:
            with urllib.request.urlopen(f"{args.base_url}/api/ai_mode/jobs/{job_id}", timeout=30) as resp:
                snapshot = json.loads(resp.read())
        except Exception as exc:
            print(f"job snapshot fetch failed: {exc}", file=sys.stderr)
    (out / "job_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=1), encoding="utf-8")
    report = (snapshot.get("report") or {})

    processed = Path("data") / "processed" / chapter_id
    raw_chapter = Path("data") / "raw" / chapter_id
    output = Path("data") / "output" / chapter_id
    collected = {}
    manifest = {}
    manifest_path = processed / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        collected["manifest.json"] = True
    collected["detected_slices"] = _copy_tree(raw_chapter / "sliced", out / "detected")
    masks_src = processed / "masks"
    if masks_src.is_dir() and any(masks_src.iterdir()):
        collected["masks"] = _copy_tree(masks_src, out / "masks")
    else:
        (out / "masks").mkdir(parents=True, exist_ok=True)
        (out / "masks" / "NOTE.txt").write_text(
            "No standalone mask files were written by this run; masks live encoded in "
            "manifest.json (boxes[].bubble_mask rows and boxes[].mask @mask references).\n",
            encoding="utf-8")
        collected["masks"] = 0
    collected["cleaned"] = _copy_glob(processed, out / "cleaned", ("clean_*.png", "auto_clean_*.png"))
    ocr_src = processed / "ocr"
    if ocr_src.is_dir() and any(ocr_src.iterdir()):
        collected["ocr"] = _copy_tree(ocr_src, out / "ocr")
    else:
        (out / "ocr").mkdir(parents=True, exist_ok=True)
        (out / "ocr" / "NOTE.txt").write_text(
            "No standalone OCR files were written by this run; OCR text lives in "
            "manifest.json text_objects[].source_read / auto_ocr_text and in "
            "translation_responses.json (source field).\n",
            encoding="utf-8")
        collected["ocr"] = 0
    collected["rendered"] = _copy_glob(output, out / "rendered", ("page_*.png",))
    report_path = output / "ai_mode_report.json"
    if report_path.is_file():
        shutil.copy2(report_path, out / "ai_mode_report.json")
        collected["ai_mode_report.json"] = True
    glossary = report.get("glossary") or {}
    (out / "glossary.json").write_text(json.dumps(glossary, ensure_ascii=False, indent=1), encoding="utf-8")
    series_after = series_memory.load(series_key)
    (out / "series_memory.json").write_text(json.dumps(series_after, ensure_ascii=False, indent=1), encoding="utf-8")
    regions = _translation_responses(manifest)
    (out / "translation_responses.json").write_text(
        json.dumps({"config": args.config, "chapter": args.chapter, "regions": regions},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    stages = snapshot.get("stages") or []
    ledger = snapshot.get("request_ledger") or {}
    (out / "request_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=1), encoding="utf-8")
    usage_calls = snapshot.get("usage_calls") or []
    call_totals, call_latency = _usage_totals(usage_calls)
    hit = (call_totals or {}).get("cache_hit_tokens")
    miss = (call_totals or {}).get("cache_miss_tokens")
    cache_hit_rate = (round(hit / (hit + miss), 4) if isinstance(hit, int) and isinstance(miss, int)
                      and hit + miss > 0 else None)
    api_usage = {
        "provider": "minirouter",
        "model": model,
        "translate_provider": translate_provider,
        "translate_model": translate_model,
        "job_id": job_id,
        "chapter_id": chapter_id,
        "cost_usd": snapshot.get("cost_usd"),
        "budget_usd": snapshot.get("budget_usd"),
        "stages": [{"key": s.get("key"), "elapsed_s": s.get("elapsed_s"),
                    "done": s.get("done"), "total": s.get("total")} for s in stages],
        "translated": report.get("translated"),
        "unreadable": report.get("unreadable"),
        "translate_errors": report.get("translate_errors"),
        "render_errors": report.get("render_errors"),
        "request_ledger_summary": {k: v for k, v in ledger.items() if k != "attempts"},
        "translation_stage_usage": report.get("translation_stage_usage"),
        "translation_stage_cost_usd": report.get("translation_stage_cost_usd"),
        "per_call_usage": usage_calls or None,
        "per_call_totals": call_totals,
        "per_call_latency_p50_p95": call_latency,
        "cache_hit_rate": cache_hit_rate,
        "note": "One record per translate call (vision + re-translate usage merged per slice); "
                "elapsed_s is the slice translate wall time. cache_hit_rate is null when the "
                "provider response carries no cache token counts.",
    }
    (out / "api_usage.json").write_text(json.dumps(api_usage, ensure_ascii=False, indent=1), encoding="utf-8")
    translated_regions = [r for r in regions if (r.get("translation") or "").strip()]
    untranslated_regions = [r for r in regions if not (r.get("translation") or "").strip()]
    cost = snapshot.get("cost_usd")
    metrics = {
        "config": args.config,
        "chapter": args.chapter,
        "raw_pages": len(pages),
        "slices": len(manifest.get("pages") or []),
        "regions_total": len(regions),
        "regions_translated": len(translated_regions),
        "regions_untranslated": len(untranslated_regions),
        "translated": report.get("translated"),
        "unreadable": report.get("unreadable"),
        "review_flags": report.get("review_flags"),
        "cost_usd": cost,
        "cost_per_valid_translation": (cost / len(translated_regions) if cost is not None and translated_regions else None),
        "editorial_blockers": report.get("editorial_blockers"),
        "render_layout_blockers": report.get("render_layout_blockers"),
        "job_status": snapshot.get("status"),
        "execution_mode": snapshot.get("execution_mode"),
        "chapter_plan": report.get("chapter_plan"),
        "chapter_requests_after_primary": report.get("chapter_requests_after_primary"),
        "chapter_requests_used": report.get("chapter_requests_used"),
        "chapter_requests_remaining": report.get("chapter_requests_remaining"),
        "chapter_recovery_batches": report.get("chapter_recovery_batches"),
        "chapter_budget_exceeded": report.get("chapter_budget_exceeded"),
        "chapter_unchecked_slices": report.get("chapter_unchecked_slices"),
        "chapter_recovery_pending": report.get("chapter_recovery_pending"),
        "chapter_local_qc_pending": report.get("chapter_local_qc_pending"),
        "chapter_stop_reasons": report.get("chapter_stop_reasons"),
        "request_ledger_summary": {k: v for k, v in ledger.items() if k != "attempts"},
        "series_memory_deferred": report.get("series_memory_deferred"),
        "series_after": {k: len(series_after[k]) for k in ("names", "terms", "address", "characters", "chapters")},
        "per_call_tokens": call_totals,
        "per_call_latency_p50_p95": call_latency,
        "cache_hit_rate": cache_hit_rate,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    run_config = {
        "config": args.config, "label": config["label"], "env": config["env"],
        "chapter": args.chapter, "chapter_url": chapter_url, "series_key": series_key,
        "model": model, "translate_provider": translate_provider, "translate_model": translate_model,
        "budget_usd": args.budget_usd, "raw_pages": len(pages), "job_id": job_id, "chapter_id": chapter_id,
        "engine_sha": "141f9dff3779199d1febe19f15bfa84843c5489b",
        "execution_mode": "chapter", "images_per_request": 2,
        "dataset_sha": "a343425c40cae9add47ff0a302613daa53a76796",
    }
    (out / "config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=1), encoding="utf-8")
    secret_hits = _secret_scan(out)
    collected["secret_scan_hits"] = secret_hits
    (out / "collection.json").write_text(json.dumps(collected, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"collected: slices={metrics['slices']} regions={metrics['regions_total']} "
          f"translated={metrics['regions_translated']} cost={cost} secret_hits={len(secret_hits)}", flush=True)
    print("DIAGNOSTIC_METRICS=" + json.dumps({k: v for k, v in metrics.items() if k != "series_memory_deferred"}, ensure_ascii=False), flush=True)
    print("DIAGNOSTIC_STAGES=" + json.dumps(api_usage["stages"], ensure_ascii=False), flush=True)
    # Report physical attempts, not per-slice aggregates; reasoning is a
    # subset of completion tokens, not an additional charge.
    from collections import Counter
    import statistics
    groups = {}
    rows = ledger.get("attempts") or []
    for row in rows:
        group = str(row.get("lane") or "unknown")
        groups.setdefault(group, []).append(row)
    groups["all"] = rows
    lane_stats = {}
    for group, attempts in groups.items():
        usage = [r.get("usage") or {} for r in attempts]
        def values(fn):
            return [v for u in usage if isinstance((v := fn(u)), int)]
        def stats(vs):
            if not vs:
                return None
            vs = sorted(vs)
            return {"sum": sum(vs), "min": vs[0], "median": statistics.median(vs),
                    "p95": vs[max(0, (95*len(vs)+99)//100-1)], "max": vs[-1], "n": len(vs)}
        lane_stats[group] = {
            "requests": len(attempts),
            "input_tokens": stats(values(lambda u: u.get("prompt_tokens"))),
            "output_tokens": stats(values(lambda u: u.get("completion_tokens"))),
            "reasoning_tokens": stats(values(lambda u: (u.get("completion_tokens_details") or {}).get("reasoning_tokens"))),
            "cached_tokens": stats(values(lambda u: (u.get("prompt_tokens_details") or {}).get("cached_tokens"))),
            "latency_ms": stats([r["elapsed_ms"] for r in attempts if isinstance(r.get("elapsed_ms"), int)]),
            "finish_reasons": dict(Counter(str(r.get("finish_reason")) for r in attempts)),
            "statuses": dict(Counter(str(r.get("status")) for r in attempts)),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in attempts), 6),
            "unknown_cost_requests": sum(r.get("cost_usd") is None for r in attempts),
        }
    (out / "physical_attempt_stats.json").write_text(json.dumps(lane_stats, indent=1), encoding="utf-8")
    print("DIAGNOSTIC_ATTEMPTS=" + json.dumps(lane_stats), flush=True)
    fault_rows = [{k: r.get(k) for k in ("request_id", "lane", "status", "attempt", "provider_error_code",
                   "billing_state", "cost_usd", "reserved_usd", "retry_after_s", "retryable", "elapsed_ms")}
                  for r in rows if r.get("status") != 200 or r.get("cost_usd") is None]
    print("DIAGNOSTIC_FAULTS=" + json.dumps(fault_rows), flush=True)
    if ledger.get("requests", 0) > 90 or ledger.get("admitted_requests", 0) > 90:
        print("ERROR: chapter request cap violated", file=sys.stderr)
        return 4
    print("DIAGNOSTIC_ERRORS=" + json.dumps({k: len(report.get(k) or []) for k in ("scan_errors","qc_errors","translate_errors","render_errors")}), flush=True)
    if secret_hits:
        return 3
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
