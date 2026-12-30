#!/usr/bin/env python3
"""Per-request prompt ledger analysis: provider/model/chapter/stage aggregates,
cache hit, uncached/req, image vs text share estimate, Pass1 slope."""
import json, collections, statistics
from pathlib import Path
OUT = Path.home() / "workspace/project-academy-veteran-20261230"

def cached(u):
    return (u.get("cached_tokens") or u.get("prompt_cache_hit_tokens")
            or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
def reasoning(u):
    return (u.get("reasoning_tokens")
            or (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

rows = []
for line in (OUT / "ledger-external.jsonl").open():
    try: r = json.loads(line)
    except Exception: continue
    if r.get("phase") == "end":
        rows.append(r)

def agg(rs):
    u = [r.get("usage") or {} for r in rs]
    prompt = sum(x.get("prompt_tokens") or x.get("input_tokens") or 0 for x in u)
    comp = sum(x.get("completion_tokens") or x.get("output_tokens") or 0 for x in u)
    cach = sum(cached(x) for x in u)
    return {"req": len(rs), "ok": sum(1 for r in rs if (r.get("status") or 0) < 400),
            "err": sum(1 for r in rs if (r.get("status") or 0) >= 400),
            "prompt": prompt, "completion": comp,
            "reasoning": sum(reasoning(x) for x in u), "cached": cach,
            "cache_hit_pct": round(100 * cach / prompt, 1) if prompt else None,
            "uncached": prompt - cach,
            "uncached_per_req": round((prompt - cach) / len(rs)) if rs else 0,
            "prompt_per_req": round(prompt / len(rs)) if rs else 0,
            "images": sum(r.get("images") or 0 for r in rs),
            "image_pixels": sum(r.get("image_pixels") or 0 for r in rs),
            "text_chars": sum(r.get("text_chars") or 0 for r in rs),
            "system_chars": sum(r.get("system_chars") or 0 for r in rs),
            "history_chars": sum(r.get("history_chars") or 0 for r in rs),
            "assistant_chars": sum(r.get("assistant_chars") or 0 for r in rs),
            "latency_s": round(sum(r.get("latency_s") or 0 for r in rs), 1)}

out = {"total": agg(rows), "by_chapter_provider_model": {}, "by_chapter_stage": {},
       "by_stage": {}, "pass1_series": {}, "pass2_series": {}}
for key, rs in collections.defaultdict(list, {}).items(): pass
groups = collections.defaultdict(list)
for r in rows:
    groups[(r.get("chapter"), r.get("host"), r.get("model"))].append(r)
for k in sorted(groups, key=str):
    out["by_chapter_provider_model"]["|".join(map(str, k))] = agg(groups[k])
groups = collections.defaultdict(list)
for r in rows:
    groups[(r.get("chapter"), r.get("stage"))].append(r)
for k in sorted(groups, key=str):
    out["by_chapter_stage"]["|".join(map(str, k))] = agg(groups[k])
groups = collections.defaultdict(list)
for r in rows:
    groups[r.get("stage")].append(r)
for k in sorted(groups, key=str):
    out["by_stage"][str(k)] = agg(groups[k])
for stage in ("pass1", "pass2"):
    for ch in "1234":
        rs = [r for r in rows if r.get("stage") == stage and str(r.get("chapter")) == ch
              and (r.get("status") or 0) < 400]
        out[f"{stage}_series"][ch] = [
            {"seq": r.get("seq"), "host": r.get("host"), "messages": r.get("messages"),
             "images": r.get("images"), "text_chars": r.get("text_chars"),
             "history_chars": r.get("history_chars"),
             "prompt": (r.get("usage") or {}).get("prompt_tokens"),
             "cached": cached(r.get("usage") or {}),
             "completion": (r.get("usage") or {}).get("completion_tokens")}
            for r in rs]
(OUT / "ledger-analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: out[k] for k in ("total", "by_chapter_provider_model", "by_stage")},
                 indent=1, ensure_ascii=False))
for stage in ("pass1", "pass2"):
    for ch, s in out[f"{stage}_series"].items():
        if s:
            print(stage, "ch" + ch, "n=", len(s),
                  "prompt first/last/max=", s[0]["prompt"], s[-1]["prompt"],
                  max(x["prompt"] or 0 for x in s),
                  "text_chars first/last=", s[0]["text_chars"], s[-1]["text_chars"],
                  "messages first/last=", s[0]["messages"], s[-1]["messages"])
