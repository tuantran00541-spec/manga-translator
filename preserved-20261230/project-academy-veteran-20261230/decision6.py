#!/usr/bin/env python3
"""Decision 2, 6 simple questions per rendered slice (user method).

Usage: decision6.py <chapter_n> <chapter_id>
One Decisions request per image: image + 6 noul questions
(fit_box, blur_smear, missing_dialogue, leftover_original, ant_overlap,
clear_defect). Sequential, pacer 44k TPM, checkpoint decision/scores.jsonl,
resume-safe, stop immediately on HTTP 429.
"""
import base64, glob, json, os, sys, time
from pathlib import Path

sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.gemini/bin")
import gemini as g  # noqa: E402

OUT = Path.home() / "workspace/project-academy-veteran-20261230"
WT = Path.home() / "workspace/manga-main"
N = int(sys.argv[1])
CID = sys.argv[2]
MODEL = "gemini-decision-2"
TPM_BUDGET = 44000
EST_TOKENS = 1700
DEC = OUT / "decision"
DEC.mkdir(exist_ok=True)
SCORES = DEC / "scores.jsonl"
CACHE = DEC / "imgcache"
CACHE.mkdir(exist_ok=True)


def q(instructions, true_d, false_d):
    return {"type": "noul", "instructions": instructions,
            "criteria": {"true_description": true_d, "false_description": false_d}}


QUESTIONS = {
    "fit_box": q(
        "Does any translated Vietnamese text on this page overflow its speech bubble, "
        "touch or cross the bubble border, or get clipped?",
        "Translated text overflows, touches the border, or is clipped.",
        "All translated text fits inside its bubbles with clear margin."),
    "blur_smear": q(
        "Does this page show blurry smear patches, mushy blurred areas, or unnatural "
        "smooth blobs left by text removal/inpainting?",
        "Blurry smear patches are visible.",
        "No smear patches; textures look natural."),
    "missing_dialogue": q(
        "Is there a speech bubble or dialogue area on this page that is blank or missing "
        "its translated text where speech is clearly expected?",
        "A dialogue area is blank or missing its text.",
        "Every dialogue area carries its text."),
    "leftover_original": q(
        "Does this translated page still show original English text that should have "
        "been replaced (excluding logos, credits, and sound effects drawn into the art)?",
        "Original English dialogue/narration text remains visible.",
        "No original English dialogue/narration text remains."),
    "ant_overlap": q(
        "Is any translated text on this page tiny/ant-sized, overlapping other text or "
        "artwork, or otherwise hard to read at normal reading size?",
        "Some translated text is ant-sized, overlapping, or hard to read.",
        "All translated text is clearly readable with no overlap."),
    "clear_defect": q(
        "Does this page have any clear quality defect visible at normal reading size: "
        "damaged artwork, erased bubble border/interior, garbled text, or a blank patch?",
        "A clear defect is visible at normal reading size.",
        "The page looks finished with no clear defect."),
}

done = {}
if SCORES.exists():
    for line in SCORES.open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("chapter") == N:
            done[r["index"]] = r

renders = sorted(glob.glob(str(WT / "data" / "output" / CID / "page_*.png")))
print(f"chapter {N} cid={CID} render images={len(renders)} already scored={len(done)}",
      flush=True)
if not renders:
    raise SystemExit("no render images; render chapter first")

marks = []
total_tokens = 0
calls = 0
sf = open(SCORES, "a")


def jpeg_for(png_path, idx):
    out = CACHE / f"ch{N}-{CID}-page_{idx:03d}.jpg"
    if not out.exists():
        from PIL import Image
        Image.open(png_path).convert("RGB").save(out, quality=92)
    return out


for idx, path in enumerate(renders):
    if idx in done:
        continue
    jpg = jpeg_for(path, idx)
    b64 = base64.b64encode(jpg.read_bytes()).decode()
    body = {"model": MODEL,
            "input": [{"type": "text", "text": "Translated manga/webtoon page for quality scoring."},
                      {"type": "image", "data": b64, "mime_type": "image/jpeg",
                       "resolution": "high"}],
            "questions": QUESTIONS}
    now = time.monotonic()
    marks = [(t, n) for t, n in marks if now - t < 60]
    used = sum(n for _t, n in marks)
    if used + EST_TOKENS > TPM_BUDGET and marks:
        sleep_s = 61 - (now - marks[0][0])
        if sleep_s > 0:
            print(f"[pace] used={used} sleeping {sleep_s:.0f}s", flush=True)
            time.sleep(sleep_s)
    t0 = time.time()
    try:
        resp = g._post("/decisions", body)
    except g.ApiError as e:
        if e.code == 429:
            print("HTTP 429: stop immediately (checkpoint kept)", flush=True)
            sf.close()
            raise SystemExit(2)
        if e.code == 400:
            row = {"chapter": N, "chapter_id": CID, "index": idx, "model": MODEL,
                   "answers": {k: None for k in QUESTIONS}, "tokens": 0,
                   "blocked": str(e.body)[:200], "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
            sf.flush()
            print(f"[block] ch{N} page {idx} no_answer", flush=True)
            continue
        raise
    tokens = resp.get("usage", {}).get("total_input_tokens", EST_TOKENS)
    marks.append((time.monotonic(), tokens))
    total_tokens += tokens
    calls += 1
    answers = {}
    for qid, a in (resp.get("answers") or {}).items():
        answers[qid] = a.get("noul", a.get("probability"))
    row = {"chapter": N, "chapter_id": CID, "index": idx, "model": MODEL,
           "answers": answers, "tokens": tokens,
           "latency_s": round(time.time() - t0, 3),
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    sf.write(json.dumps(row, ensure_ascii=False) + "\n")
    sf.flush()
    done[idx] = row
    print(f"[d2] ch{N} page {idx} {answers} tokens={tokens} total={total_tokens}",
          flush=True)

sf.close()
# Summary for this chapter.
rows = [done[i] for i in sorted(done)]
summary = {"chapter": N, "chapter_id": CID, "images": len(renders),
           "scored": len(rows), "model": MODEL, "questions": {}}
for qid in QUESTIONS:
    vals = [r["answers"].get(qid) for r in rows if r["answers"].get(qid) is not None]
    summary["questions"][qid] = {
        "n": len(vals),
        "flagged_p>=0.5": sum(1 for v in vals if v >= 0.5),
        "mean_p": round(sum(vals) / len(vals), 4) if vals else None,
        "worst": sorted(
            ({"index": r["index"], "p": r["answers"].get(qid)} for r in rows
             if r["answers"].get(qid) is not None),
            key=lambda x: -x["p"])[:5],
    }
summary["tokens_total"] = sum(r.get("tokens") or 0 for r in rows)
(DEC / f"summary-ch{N}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, ensure_ascii=False), flush=True)
