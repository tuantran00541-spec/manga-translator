#!/usr/bin/env python3
"""Aggregate ledger-external.jsonl + job-ch<N>.json + decision summaries."""
import json, collections
from pathlib import Path

OUT = Path.home() / "workspace/project-academy-veteran-20261230"

rows = [json.loads(l) for l in (OUT / "ledger-external.jsonl").open()]
ends = [r for r in rows if r.get("phase") == "end"]
agg = collections.defaultdict(lambda: {"req": 0, "ok": 0, "err": 0, "prompt": 0,
                                       "completion": 0, "reasoning": 0, "cached": 0,
                                       "cache_write": 0, "latency_s": 0.0})
for r in ends:
    a = agg[(r.get("chapter"), r.get("host"), r.get("model"))]
    a["req"] += 1
    a["ok" if (r.get("status") or 0) < 400 else "err"] += 1
    u = r.get("usage") or {}
    a["prompt"] += u.get("prompt_tokens") or 0
    a["completion"] += u.get("completion_tokens") or 0
    a["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    a["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("cached_tokens") or 0
    a["cache_write"] += (u.get("prompt_tokens_details") or {}).get("cache_write_tokens") or 0
    a["latency_s"] += r.get("latency_s") or 0

print("== external ledger by chapter/host/model (aggregate, all attempts incl. replays)")
for k in sorted(agg, key=lambda x: (str(x[0]), x[1])):
    a = agg[k]
    hit = 100 * a["cached"] / a["prompt"] if a["prompt"] else 0
    print(k, dict(a, cache_hit_pct=round(hit, 1), latency_s=round(a["latency_s"], 1)))

print("\n== per-job ledger (final job only) + stages")
for n in range(1, 5):
    f = OUT / f"job-ch{n}.json"
    if not f.exists():
        print(f"ch{n}: no job snapshot yet")
        continue
    j = json.loads(f.read_text())
    led = j.get("request_ledger") or {}
    print(f"ch{n} status={j.get('status')} provider={j.get('provider')}/{j.get('model')} "
          f"cost_usd={j.get('cost_usd')}")
    print("  stages", [(s["key"], s["done"], s["total"], s["elapsed_s"]) for s in j["stages"]])
    for route, v in (led.get("routes") or {}).items():
        u = v.get("usage") or {}
        print(f"  route {route}: req={v.get('requests')} ok={v.get('ok_requests')} "
              f"prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} "
              f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
              f"reasoning={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}")
    rep = j.get("report") or {}
    print("  report", {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()
                        if k in ("translated", "editorial_blockers", "finish_blockers",
                                 "render_fit_blockers", "render_layout_blockers",
                                 "translate_errors", "clean_errors", "qc_errors",
                                 "render_errors", "unreadable")})

print("\n== decision2")
for n in range(1, 5):
    f = OUT / "decision" / f"summary-ch{n}.json"
    if not f.exists():
        print(f"ch{n}: not scored")
        continue
    s = json.loads(f.read_text())
    print(f"ch{n} images={s['images']} scored={s['scored']} tokens={s['tokens_total']}")
    for q, v in s["questions"].items():
        print(f"  {q}: flagged={v['flagged_p>=0.5']}/{v['n']} mean_p={v['mean_p']} "
              f"worst={[(w['index'], round(w['p'], 3)) for w in v['worst'][:3]]}")
