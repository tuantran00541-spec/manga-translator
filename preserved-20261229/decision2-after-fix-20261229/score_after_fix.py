#!/usr/bin/env python3
"""Google Decision 2 (gemini-decision-2 via custom.gemini) on re-rendered
pages after fix 7c1fadac2. Six simple noul questions, one call per image.
p_yes = defect present for every question. Checkpoint scores.jsonl
resume-safe (key chapter/page/question). TPM pacer 44000 like old audit.
429: wait 65s, retry once; second consecutive 429 -> stop immediately.
400 multi-question -> retry singly (as old script)."""
import base64, io, json, os, sys, time

sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.gemini/bin")
import gemini as g
from PIL import Image

OUT = "/home/hatch/workspace/decision2-after-fix-20261229"
SCORES = f"{OUT}/scores.jsonl"
STATE = f"{OUT}/state.json"
MODEL = "gemini-decision-2"
PROVIDER = "custom.gemini (generativelanguage.googleapis.com/v1beta/decisions)"
TPM_BUDGET = 44000
EST_TOKENS = 2000

def q(instructions, true_d, false_d):
    return {"type": "noul", "instructions": instructions,
            "criteria": {"true_description": true_d, "false_description": false_d}}

QUESTIONS = {
    "overflow": q(
        "Look at the translated text on this page. Does any text overflow its speech bubble or box, "
        "touch or cross the bubble border, or get clipped or cut off?",
        "Some text overflows, crosses the border, or is clipped.",
        "All text fits inside its bubble or box with room to spare."),
    "blurry_unreadable": q(
        "Is any text on this page blurry, smeared, or hard to read?",
        "Some text is blurry, smeared, or hard to read.",
        "All text is sharp and easy to read."),
    "missing_blank": q(
        "Is any speech bubble on this page empty, or is dialogue text missing where speech is clearly expected?",
        "A speech bubble is empty or dialogue text is missing.",
        "Every speech bubble and dialogue area carries its text."),
    "leftover_orig": q(
        "Is there leftover original-language text on this page (English, Japanese, Korean, or Chinese dialogue) "
        "that should have been replaced by the translation? Sound-effect lettering that is part of the artwork does not count.",
        "Leftover original-language dialogue text remains visible.",
        "No leftover original-language dialogue text remains."),
    "ant_or_overlap": q(
        "Is any text on this page far too small to read comfortably (ant-sized), or overlapping other text or characters?",
        "Some text is ant-sized or overlaps other text or characters.",
        "Text size is comfortable and nothing overlaps."),
    "visible_defect": q(
        "Does this page have a clear, obvious quality defect that a normal reader would notice "
        "at normal reading size, without zooming in?",
        "A clear defect is visible at normal reading size.",
        "No clear defect is visible at normal reading size."),
}

class Pacer:
    def __init__(self): self.marks = []
    def wait(self, est):
        now = time.monotonic()
        self.marks = [(t, n) for t, n in self.marks if now - t < 60]
        used = sum(n for _, n in self.marks)
        if used + est > TPM_BUDGET and self.marks:
            sleep_s = 61 - (now - self.marks[0][0])
            if sleep_s > 0:
                print(f"[pace] used={used} sleeping {sleep_s:.0f}s", flush=True)
                time.sleep(sleep_s)
    def mark(self, n): self.marks.append((time.monotonic(), n))

pacer = Pacer()
done = {}
total_tokens = 0
total_calls = 0
blocks = []
consecutive_429 = 0

def load_done():
    if os.path.exists(SCORES):
        for line in open(SCORES):
            try: r = json.loads(line)
            except Exception: continue
            done[(r["chapter"], r["page"], r["question"])] = r["p_yes"]

def ask(path, questions):
    """Returns (answers dict or None, tokens). Raises ApiError on repeated 429/other."""
    global total_tokens, total_calls, consecutive_429
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    body = {"model": MODEL,
            "input": [{"type": "text", "text": "Translated manga/webtoon page image for quality scoring."},
                      {"type": "image", "data": b64, "mime_type": "image/jpeg", "resolution": "high"}],
            "questions": questions}
    while True:
        pacer.wait(EST_TOKENS)
        try:
            resp = g._post("/decisions", body)
            break
        except g.ApiError as e:
            if e.code == 429:
                consecutive_429 += 1
                print(f"[429] consecutive={consecutive_429}: {e.body[:200]}", flush=True)
                if consecutive_429 >= 2:
                    raise
                print("[429] waiting 65s, retry once", flush=True)
                time.sleep(65)
                continue
            if e.code == 400 and len(questions) > 1:
                print(f"[block] multi-q 400, retrying singly: {e.body[:120]}", flush=True)
                blocks.append({"path": path, "code": 400, "body": e.body[:300]})
                merged, toks = {}, 0
                for qid, qq in questions.items():
                    a, t = ask(path, {qid: qq})
                    if a: merged.update(a)
                    toks += t
                return (merged or None), toks
            if e.code == 400:
                print(f"[block] single-q 400 no_answer: {e.body[:120]}", flush=True)
                blocks.append({"path": path, "code": 400, "body": e.body[:300]})
                return None, 0
            raise
    consecutive_429 = 0
    used = resp.get("usage", {}).get("total_input_tokens", EST_TOKENS)
    pacer.mark(used)
    total_tokens += used
    total_calls += 1
    ans = {qid: a.get("noul", a.get("probability"))
           for qid, a in resp.get("answers", {}).items()}
    return ans, used

def main():
    load_done()
    sample = json.load(open(f"{OUT}/sample.json"))
    rows = [r for r in sample["rows"] if not r.get("error")]
    print(f"[start] images={len(rows)} resume_rows={len(done)}", flush=True)
    sf = open(SCORES, "a")
    try:
        for i, r in enumerate(rows):
            missing = [qid for qid in QUESTIONS
                       if (r["chapter"], r["page"], qid) not in done]
            if not missing:
                continue
            ans, toks = ask(r["render"], {qid: QUESTIONS[qid] for qid in missing})
            for qid in missing:
                p = None if ans is None else ans.get(qid)
                row = {"format": r["format"], "chapter": r["chapter"], "cid": r["cid"],
                       "page": r["page"], "question": qid, "p_yes": p, "tokens": toks,
                       "model": MODEL, "provider": PROVIDER, "path": r["render"],
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                sf.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[(r["chapter"], r["page"], qid)] = p
            sf.flush()
            print(f"[{i+1}/{len(rows)}] {r['chapter']} p{r['page']} -> "
                  f"{None if ans is None else {k: round(v,3) if isinstance(v,(int,float)) else v for k,v in ans.items()}} "
                  f"calls={total_calls} tok={total_tokens}", flush=True)
    except g.ApiError as e:
        json.dump({"tokens_this_run": total_tokens, "calls_this_run": total_calls,
                   "model": MODEL, "provider": PROVIDER, "blocks": blocks,
                   "stopped": f"HTTP {e.code}", "body": e.body[:500],
                   "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                  open(STATE, "w"), indent=1)
        print(f"[STOP] HTTP {e.code}: {e.body[:300]}", flush=True)
        raise SystemExit(2)
    finally:
        sf.close()
    json.dump({"tokens_this_run": total_tokens, "calls_this_run": total_calls,
               "model": MODEL, "provider": PROVIDER, "blocks": blocks, "complete": True,
               "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
              open(STATE, "w"), indent=1)
    print(f"[done] calls={total_calls} tok={total_tokens} blocks={len(blocks)}", flush=True)

if __name__ == "__main__":
    main()
