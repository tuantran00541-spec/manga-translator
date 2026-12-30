#!/usr/bin/env python3
"""App server for Academy Veteran project run, with external physical-request ledger.

Patches requests.post AFTER app.api_proxy import (so api_proxy sees
requests.post is not its captured original and uses the proxy-env sender,
which is how the Muse surrogate credential reaches the registered host).
Every physical POST is logged start+end to ledger-external.jsonl (no payload,
no credentials, no response text beyond a short redacted error snippet).
"""
import json, os, re, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse

WT = Path.home() / "workspace/manga-main"
OUT = Path.home() / "workspace/project-academy-veteran-20261230"
sys.path.insert(0, str(WT))
os.chdir(WT)

import requests  # noqa: E402
import app.api_proxy  # noqa: E402,F401  (captures original requests.post first)

_orig_post = requests.post
_lock = threading.Lock()
_seq = [0]
_ledger = open(OUT / "ledger-external.jsonl", "a", encoding="utf-8")
_chapter = os.environ.get("AV_CHAPTER", "")


def _log(row):
    with _lock:
        _ledger.write(json.dumps(row, ensure_ascii=False) + "\n")
        _ledger.flush()


def _img_dims(url):
    """(w,h,approx_bytes) from a data: URI image header, no payload kept."""
    try:
        import base64, io
        if not isinstance(url, str) or not url.startswith("data:"):
            return None
        b64 = url.split(",", 1)[1]
        raw = base64.b64decode(b64[:200000] + "==", validate=False)
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            return [im.size[0], im.size[1], len(b64) * 3 // 4]
    except Exception:
        return None


def _payload_stats(payload):
    if not isinstance(payload, dict):
        return {}
    msgs = payload.get("messages") or []
    if not isinstance(msgs, list):
        msgs = []
    images = 0
    chars = 0
    img_dims = []
    role_chars = {}
    all_text = []
    per_msg = []  # (role, text_chars, images)
    tools = len(payload.get("tools") or [])
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "?")
        content = m.get("content")
        mc = 0
        mi = 0
        if isinstance(content, str):
            mc = len(content)
            all_text.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "image", "input_image"):
                    images += 1
                    mi += 1
                    u = part.get("image_url")
                    u = u.get("url") if isinstance(u, dict) else (u or part.get("url") or "")
                    d = _img_dims(u)
                    if d:
                        img_dims.append(d)
                elif isinstance(part.get("text"), str):
                    mc += len(part["text"])
                    all_text.append(part["text"])
        chars += mc
        role_chars[role] = role_chars.get(role, 0) + mc
        per_msg.append((role, mc, mi))
    joined = "\n".join(all_text)
    if "Act as a comic reader" in joined:
        stage = "pass1"
    elif "Classify this webtoon" in joined:
        stage = "genre"
    elif "memory_chapter" in joined or "chapter memory" in joined.lower():
        stage = "memory"
    elif "expert" in joined and "translator" in joined:
        stage = "pass2"
    elif images:
        stage = "vision_other"
    else:
        stage = "text_other"
    last_user = 0
    for role, mc, mi in reversed(per_msg):
        if role == "user":
            last_user = mc
            break
    return {"model": str(payload.get("model") or ""), "stage": stage,
            "messages": len(msgs), "images": images, "image_dims": img_dims,
            "image_bytes": sum(d[2] for d in img_dims),
            "image_pixels": sum(d[0] * d[1] for d in img_dims),
            "text_chars": chars, "role_chars": role_chars,
            "system_chars": role_chars.get("system", 0),
            "assistant_chars": role_chars.get("assistant", 0),
            "last_user_chars": last_user,
            "history_chars": max(0, chars - role_chars.get("system", 0) - last_user),
            "tools": tools, "temperature": payload.get("temperature"),
            "reasoning_effort": payload.get("reasoning_effort"),
            "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens")}


def _usage(resp):
    try:
        body = resp.json()
    except Exception:
        return {}, "", ""
    if not isinstance(body, dict):
        return {}, "", ""
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    keep = {}
    for k, v in usage.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            keep[k] = v
        elif isinstance(v, dict):
            keep[k] = {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float))}
    finish = ""
    try:
        finish = str(body["choices"][0].get("finish_reason") or "")
    except Exception:
        pass
    err = ""
    if resp.status_code >= 400:
        err = json.dumps(body, ensure_ascii=False)[:400]
        err = re.sub(r"hsurr:[A-Za-z0-9._-]+", "[surrogate]", err)
        err = re.sub(r"Bearer\s+\S+", "Bearer [redacted]", err)
    return keep, finish, err


def logged_post(url, **kwargs):
    with _lock:
        _seq[0] += 1
        seq = _seq[0]
    host = urlparse(str(url)).hostname or ""
    stats = _payload_stats(kwargs.get("json"))
    started = time.time()
    _log({"seq": seq, "phase": "start", "ts": started, "chapter": _chapter,
          "host": host, **stats})
    try:
        resp = _orig_post(url, **kwargs)
    except BaseException as exc:
        _log({"seq": seq, "phase": "error", "ts": time.time(), "chapter": _chapter,
              "host": host, **stats, "latency_s": round(time.time() - started, 3),
              "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        raise
    usage, finish, err = ({}, "", "") if kwargs.get("stream") else _usage(resp)
    _log({"seq": seq, "phase": "end", "ts": time.time(), "chapter": _chapter,
          "host": host, **stats, "status": resp.status_code,
          "latency_s": round(time.time() - started, 3),
          "usage": usage, "finish_reason": finish, "error_body": err})
    return resp


requests.post = logged_post

import uvicorn  # noqa: E402

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8127, log_level="info")
