#!/usr/bin/env python3
import argparse
import json
import os
import re
from pathlib import Path
import sys
import time
import urllib.request
import uuid

BASE = "http://127.0.0.1:8000"


def _req(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _upload_zip(path: str) -> str:
    boundary = uuid.uuid4().hex
    with open(path, "rb") as handle:
        data = handle.read()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="files"; filename="{os.path.basename(path)}"\r\n'
        "Content-Type: application/zip\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        BASE + "/api/chapter/upload", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read())
    chapter_id = result.get("chapter_id")
    if not chapter_id:
        raise RuntimeError(f"chapter upload failed: {result}")
    print(f"uploaded {path}: chapter {chapter_id}, {len(result.get('pages') or [])} pages", flush=True)
    return chapter_id


def _checkpoint_dir(explicit, chapter_zip):
    if explicit:
        return Path(explicit)
    # Existing benchmark harness writes its ZIP under benchmark/<run>/input/.
    # Keep ordinary CLI uses opt-in, with no surprise output files elsewhere.
    if chapter_zip:
        path = Path(chapter_zip).resolve()
        root = Path(__file__).resolve().parents[1] / "benchmark"
        if path.parent.name == "input" and path.is_relative_to(root):
            return path.parent.parent
    return None


def _write_checkpoint(directory, job, *, processed_root=Path("data/processed")):
    """Atomic best-effort observation, not a resumable transaction."""
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    chapter = job.get("chapter_id")
    manifest = None
    manifest_status = "not_available"
    if isinstance(chapter, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", chapter):
        try:
            manifest = json.loads((processed_root / chapter / "manifest.json").read_text(encoding="utf-8"))
            manifest_status = "captured"
        except (OSError, ValueError):
            manifest_status = "unavailable"
    checkpoint = {"schema_version": 1, "captured_at": time.time(),
                  "partial": job.get("status") not in ("completed", "completed_with_blockers"),
                  "job_snapshot": job, "manifest": manifest, "manifest_status": manifest_status}
    # One atomic replacement so cancellation cannot truncate the last good file.
    # Job and manifest are observed sequentially, not a shared transaction.
    temp = directory / (".checkpoint-" + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(checkpoint, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, directory / "checkpoint.json")
    finally:
        temp.unlink(missing_ok=True)


def _save_checkpoint(directory, job):
    try:
        _write_checkpoint(directory, job)
    except (OSError, ValueError, TypeError) as exc:
        print("checkpoint unavailable:", type(exc).__name__, file=sys.stderr, flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=None)
    p.add_argument("--chapter-zip", default=None)
    p.add_argument("--series-url", default=None)
    p.add_argument("--execution-mode", choices=("chapter", "legacy"), default="chapter")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--provider", default="nvidia")
    p.add_argument("--model", required=True)
    p.add_argument("--target-lang", default="vi")
    p.add_argument("--budget-usd", type=float, default=0.30)
    p.add_argument("--polish", action="store_true")
    p.add_argument("--images-per-request", type=int, default=2)
    p.add_argument("--translate-provider", default=None)
    p.add_argument("--translate-model", default=None)
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--max-minutes", type=int, default=280)
    args = p.parse_args()
    checkpoint_dir = _checkpoint_dir(args.checkpoint_dir, args.chapter_zip)

    if bool(args.url) == bool(args.chapter_zip):
        print("provide exactly one of --url and --chapter-zip", file=sys.stderr)
        return 2

    payload = {
        "provider": args.provider, "model": args.model,
        "target_lang": args.target_lang, "budget_usd": args.budget_usd,
        "polish": args.polish, "images_per_request": args.images_per_request,
        "execution_mode": args.execution_mode,
    }
    if args.chapter_zip:
        payload["chapter_id"] = _upload_zip(args.chapter_zip)
    else:
        payload["url"] = args.url
    if args.translate_provider and args.translate_model:
        payload["translate_provider"] = args.translate_provider
        payload["translate_model"] = args.translate_model
    if args.series_url:
        payload["series_url"] = args.series_url
    started = _req("POST", "/api/ai_mode/start", payload)
    job_id = started.get("job_id")
    if not job_id:
        print("start failed:", started, file=sys.stderr)
        return 1
    print("job:", job_id, flush=True)
    _save_checkpoint(checkpoint_dir, started)
    deadline = time.time() + args.max_minutes * 60
    while time.time() < deadline:
        job = _req("GET", f"/api/ai_mode/jobs/{job_id}")
        _save_checkpoint(checkpoint_dir, job)
        stages = " ".join(
            f"{s['key']}={s['done']}/{s['total']}" for s in job.get("stages", [])
        )
        phase = (job.get("report") or {}).get("chapter_progress") or {}
        ledger = job.get("request_ledger") or {}
        live = {k: ledger.get(k) for k in ("admitted_requests", "requests", "remaining_requests",
                    "known_cost_usd", "reserved_unknown_usd", "reserved_estimated_usd",
                    "unknown_cost_requests", "lane_requests")}
        print(f"[{time.strftime('%H:%M:%S')}] {job.get('status')} {stages} "
              f"phase={phase.get('phase')} {phase.get('done',0)}/{phase.get('total',0)} "
              f"sweep={phase.get('sweep')} ledger={json.dumps(live)}", flush=True)
        if job.get("status") in ("completed", "completed_with_blockers", "failed", "cancelled"):
            r = job.get("report", {})
            print("translated:", r.get("translated"), "| unreadable:", r.get("unreadable"),
                  "| scan_errors:", len(r.get("scan_errors", [])),
                  "| translate_errors:", len(r.get("translate_errors", [])),
                  "| render_errors:", len(r.get("render_errors", [])),
                  "| editorial_blockers:", r.get("editorial_blockers"))
            print("ledger_summary:", json.dumps({k: v for k, v in ledger.items() if k != "attempts"}, ensure_ascii=False), flush=True)
            return 0 if job.get("status") == "completed" else 1
        time.sleep(args.poll_seconds)
    print("timed out waiting for the job", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
