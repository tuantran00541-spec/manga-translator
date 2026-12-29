#!/usr/bin/env python3
"""Worker A audit: Google Decision 2 (gemini-decision-2 via custom.gemini)
tier1 defect screen all clean+render, tier2 defect class on flagged,
tier3 quadrant on severe. Adapted from project-final-test-20261227/decision/score.py
(original untouched). Additions: render rotated_text/ant_text/overlap,
leftover_orig wording EN/JP/KO/ZH. JPEG q80 cache, TPM pacer 44000,
checkpoint scores.jsonl resume-safe, stop immediately on HTTP 429."""
import base64, glob, json, os, re, sys, time

sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.gemini/bin")
import gemini as g

OUT = "/home/hatch/workspace/decision2-manga-audit-20261228"
DATA = "/home/hatch/workspace/manga-main/data"
CACHE = f"{OUT}/imgcache"
SCORES = f"{OUT}/scores.jsonl"
STATE = f"{OUT}/state.json"
MODEL = "gemini-decision-2"
PROVIDER = "custom.gemini (generativelanguage.googleapis.com/v1beta/decisions)"
TPM_BUDGET = 44000
EST_TOKENS = 1750
os.makedirs(CACHE, exist_ok=True)

CHAPTERS = ["62826b2f", "7e9a22e3", "8c74c0cd", "d04b98ab"]
MIERUKO_DIR = "/home/hatch/workspace/translator-project-lama-20261228/part2-project-mangadex"

def q(instructions, true_d, false_d):
    return {"type": "noul", "instructions": instructions,
            "criteria": {"true_description": true_d, "false_description": false_d}}

T1_CLEAN = q(
    "This manga page has had its original text removed by an automated clean pass. "
    "Does this image have any quality defect: leftover original text still readable, blurry smear patches "
    "from inpainting, damaged artwork (lost linework, lost screentone, lost detail), or a speech bubble "
    "whose interior or border was wrongly erased?",
    "The image shows at least one defect: readable leftover text, smear/blur patches, damaged art, or a harmed speech bubble.",
    "The image is clean: no readable leftover text, no smear patches, artwork intact, speech bubbles intact.")

T1_RENDER = q(
    "This manga page has been translated and typeset with Vietnamese text. "
    "Does this image have any quality defect: translated text overflowing or clipped by its speech bubble, "
    "a dialogue area left blank or missing its text, leftover original-language text (English/Japanese/Korean/Chinese), "
    "translated text rotated vertically or at an abnormal angle, translated text far too small for its bubble, "
    "translated text overlapping other glyphs or elements, translated text that is hard to read, or damaged artwork?",
    "The image shows at least one defect: text overflow/clipping, missing dialogue text, leftover original text, rotated text, ant-sized text, overlapping text, unreadable text, or damaged art.",
    "The image looks finished: all text fits its bubbles horizontally at readable size, no missing dialogue, no leftover original text, text readable, artwork intact.")

SEV_V = q("Is the most serious defect on this page clearly visible at normal reading size, without zooming in?",
          "The defect is clearly visible at normal reading size.",
          "Any defect is subtle and only visible when zoomed in or compared to the original.")
SEV_C = q("Does any defect on this page cover or obscure important content such as faces, key artwork, or the dialogue area?",
          "A defect obscures important content.", "No important content is obscured.")
ART = q("Is any artwork on this page visibly damaged: lost linework, broken screentone patterns, erased detail, or distorted drawing?",
        "Artwork damage is visible.", "Artwork looks intact.")

T2_CLEAN = {
    "leftover": q("Does this cleaned page still show original-language writing that remains recognizable as text "
                  "(letters or characters not fully removed, including vertical text and partially erased characters)?",
                  "Recognizable original-language text remains.", "No recognizable original-language text remains."),
    "smear": q("Does this cleaned page show blurry smear patches, mushy blurred areas, or unnatural smooth blobs left by inpainting?",
               "Blurry smear patches are visible.", "No smear patches; textures look natural."),
    "glyph": q("Does this cleaned page show character-like marks that look like reconstructed or redrawn letters "
               "(glyph shapes rebuilt by the inpainting model) rather than natural artwork?",
               "Reconstructed glyph-like marks are visible.", "No reconstructed glyph-like marks; marks present are natural artwork."),
    "art_damage": ART,
    "bubble_harm": q("Is any speech bubble on this page harmed: its interior wrongly erased to transparency, its border eaten away, or its fill destroyed?",
                     "A speech bubble interior or border is harmed.", "All speech bubbles have intact interiors and borders."),
    "severity_visible": SEV_V, "severity_covers": SEV_C,
}

T2_RENDER = {
    "overflow": q("Does any translated text on this page overflow its speech bubble, touch or cross the bubble border, or get clipped?",
                  "Translated text overflows or is clipped by a bubble.", "All translated text fits inside its bubbles."),
    "missing": q("Is there a speech bubble or dialogue area on this page that is blank or missing its translated text where speech is clearly expected?",
                 "A dialogue area is blank or missing its text.", "Every dialogue area carries its text."),
    "leftover_orig": q("Does this translated page still show original-language text that should have been replaced "
                       "(leftover English words, or Japanese/Korean/Chinese characters)? Intentional sound-effect lettering that is part of the artwork does not count unless it is clearly dialogue.",
                       "Leftover original-language dialogue text remains visible.", "No leftover original-language dialogue text remains."),
    "unreadable": q("Is any translated text on this page hard to read: low contrast against its background, garbled, or distorted?",
                    "Some translated text is hard to read.", "All translated text is clearly readable."),
    "rotated_text": q("Is any translated Vietnamese text on this page rotated vertically (reading bottom-to-top or top-to-bottom) or at an abnormal angle, instead of normal horizontal lines?",
                      "Some translated text is rotated vertically or at an abnormal angle.", "All translated text is in normal horizontal lines."),
    "ant_text": q("Is any translated text on this page far too small relative to its speech bubble (ant-sized text floating in a much larger bubble, or tiny text that is hard to read at normal page size)?",
                  "Some translated text is ant-sized relative to its bubble.", "Translated text size is proportionate to its bubbles."),
    "overlap": q("Does any translated text on this page overlap other glyphs, other text, or page elements so that characters collide or stack on top of each other?",
                 "Translated text overlaps other glyphs or elements.", "No translated text overlaps other glyphs or elements."),
    "art_damage": ART,
    "severity_visible": SEV_V, "severity_covers": SEV_C,
}

T3_QUAD = {f"quad_{k}": q(f"Is the main defect on this page located in the {v} quadrant of the image?",
                           f"The main defect is in the {v} quadrant.", f"The main defect is not in the {v} quadrant.")
           for k, v in [("tl", "top-left"), ("tr", "top-right"), ("bl", "bottom-left"), ("br", "bottom-right")]}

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
call_seq = 0
total_tokens = 0
total_calls = 0
blocks = []
sf = None

def load_done():
    global call_seq
    if os.path.exists(SCORES):
        for line in open(SCORES):
            try: r = json.loads(line)
            except Exception: continue
            done[(r["chapter"], r["kind"], r["index"], r["tier"], r["question"])] = r["p_yes"]
            call_seq = max(call_seq, r.get("call_id", 0))

def jpeg_b64(path):
    # In-memory JPEG q80: on-disk imgcache hit Errno 122 quota at 99M (2026-12-28);
    # cache dir deleted, no per-image files written anymore.
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()

def ask(chapter, kind, index, path, questions):
    global total_tokens, total_calls
    b64 = jpeg_b64(path)
    body = {"model": MODEL,
            "input": [{"type": "text", "text": "Manga page image for quality scoring."},
                      {"type": "image", "data": b64, "mime_type": "image/jpeg", "resolution": "high"}],
            "questions": questions}
    pacer.wait(EST_TOKENS)
    try:
        resp = g._post("/decisions", body)
    except g.ApiError as e:
        if e.code == 429:
            raise
        if e.code == 400 and len(questions) > 1:
            print(f"[block] multi-q 400, retrying singly: {e.body[:120]}", flush=True)
            blocks.append({"chapter": chapter, "kind": kind, "index": index, "code": 400, "body": e.body[:300]})
            merged, toks = {}, 0
            for qid, qq in questions.items():
                a, t = ask(chapter, kind, index, path, {qid: qq})
                if a: merged.update(a)
                toks += t
            return (merged or None), toks
        if e.code == 400:
            print(f"[block] single-q 400 no_answer: {e.body[:120]}", flush=True)
            blocks.append({"chapter": chapter, "kind": kind, "index": index, "code": 400, "body": e.body[:300]})
            return None, 0
        raise
    used = resp.get("usage", {}).get("total_input_tokens", EST_TOKENS)
    pacer.mark(used)
    total_tokens += used
    total_calls += 1
    ans = {}
    for qid, a in resp.get("answers", {}).items():
        ans[qid] = a.get("noul", a.get("probability"))
    return ans, used

def record(chapter, kind, index, path, tier, answers, tokens, questions):
    global call_seq
    call_seq += 1
    for qid in questions:
        p = None if answers is None else answers.get(qid)
        row = {"call_id": call_seq, "chapter": chapter, "kind": kind, "index": index,
               "tier": tier, "question": qid, "p_yes": p, "tokens": tokens,
               "model": MODEL, "provider": PROVIDER, "path": path,
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        sf.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[(chapter, kind, index, tier, qid)] = p
    sf.flush()

def need(ch, kind, idx, tier, qid): return (ch, kind, idx, tier, qid) not in done
def p_of(ch, kind, idx, tier, qid): return done.get((ch, kind, idx, tier, qid))

def inventory_images():
    """chapter label -> {kind: [(index,path)]}"""
    inv = {}
    for cid in CHAPTERS:
        m = json.load(open(f"{DATA}/processed/{cid}/manifest.json"))
        cleans = [(i, p["clean"]) for i, p in enumerate(m["pages"])
                  if p.get("clean") and os.path.exists(p["clean"])]
        renders = []
        for f in sorted(glob.glob(f"{DATA}/output/{cid}/page_*.png")):
            idx = int(re.search(r"page_(\d+)", os.path.basename(f)).group(1))
            renders.append((idx, f))
        inv[cid] = {"clean": cleans, "render": renders}
    for f in sorted(glob.glob(f"{MIERUKO_DIR}/ch*.jpg")):
        mm = re.search(r"(ch\d+)-p(\d+)", os.path.basename(f))
        label = f"mieruko-{mm.group(1)}"
        inv.setdefault(label, {"clean": [], "render": []})["render"].append((int(mm.group(2)), f))
    return inv

def phase(ch, kind, images, tier, qset_or_single):
    n = 0
    for idx, path in images:
        if tier == 1:
            if not need(ch, kind, idx, 1, "defect"): continue
            ans, toks = ask(ch, kind, idx, path, {"defect": qset_or_single})
            record(ch, kind, idx, path, 1, ans, toks, ["defect"])
            print(f"[t1] {ch} {kind} {idx} p={None if ans is None else ans.get('defect')} calls={total_calls} tok={total_tokens}", flush=True)
            n += 1
        elif tier == 2:
            p1 = p_of(ch, kind, idx, 1, "defect")
            if p1 is None or p1 < 0.5: continue
            missing = [qid for qid in qset_or_single if need(ch, kind, idx, 2, qid)]
            if not missing: continue
            ans, toks = ask(ch, kind, idx, path, {qid: qset_or_single[qid] for qid in missing})
            record(ch, kind, idx, path, 2, ans, toks, missing)
            print(f"[t2] {ch} {kind} {idx} -> {ans}", flush=True)
            n += 1
        elif tier == 3:
            sv = p_of(ch, kind, idx, 2, "severity_visible") or 0
            sc = p_of(ch, kind, idx, 2, "severity_covers") or 0
            if sv < 0.5 and sc < 0.5: continue
            missing = [qid for qid in T3_QUAD if need(ch, kind, idx, 3, qid)]
            if not missing: continue
            ans, toks = ask(ch, kind, idx, path, {qid: T3_QUAD[qid] for qid in missing})
            record(ch, kind, idx, path, 3, ans, toks, missing)
            print(f"[t3] {ch} {kind} {idx} -> {ans}", flush=True)
            n += 1
    return n

def save_state(extra=None):
    st = {"tokens_this_run": total_tokens, "calls_this_run": total_calls, "model": MODEL,
          "provider": PROVIDER, "blocks": blocks,
          "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if extra: st.update(extra)
    json.dump(st, open(STATE, "w"), indent=1)

def main():
    global sf
    load_done()
    inv = inventory_images()
    total_imgs = sum(len(v["clean"]) + len(v["render"]) for v in inv.values())
    print(f"[start] chapters={list(inv)} images={total_imgs} resume_rows={len(done)}", flush=True)
    sf = open(SCORES, "a")
    try:
        for tier in (1, 2, 3):
            for ch, kinds in inv.items():
                for kind in ("clean", "render"):
                    images = kinds[kind]
                    if not images: continue
                    if tier == 1:
                        phase(ch, kind, images, 1, T1_CLEAN if kind == "clean" else T1_RENDER)
                    elif tier == 2:
                        phase(ch, kind, images, 2, T2_CLEAN if kind == "clean" else T2_RENDER)
                    else:
                        phase(ch, kind, images, 3, None)
                save_state({"tier_done": tier})
            print(f"[tier{tier} done] calls={total_calls} tok={total_tokens}", flush=True)
    except g.ApiError as e:
        save_state({"stopped": f"HTTP {e.code}", "body": e.body[:500]})
        print(f"[STOP] HTTP {e.code}: {e.body[:300]}", flush=True)
        raise SystemExit(2)
    finally:
        sf.close()
    save_state({"complete": True})
    print(f"[done] calls={total_calls} tok={total_tokens} blocks={len(blocks)}", flush=True)

if __name__ == "__main__":
    main()
