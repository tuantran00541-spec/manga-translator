#!/usr/bin/env python3
"""Stage 4 judge 1 — Decision 1 (Gemini, free tier) grading.

Reuses the custom.gemini helper's Decisions API (_post / Pacer) with
5 noul questions per pair/cell — the same pattern as the earlier Nano
ch337 full-chapter grading, extended from 1 question/pair to 3 pair
questions + 2 cell questions:

Pair questions (per sampled region):
  semantic     — says what the source says; nothing invented/dropped.
  naturalness  — reads like a translator who read the raw; murim register
                 in ancient setting; no modern pronouns, no stiff calque.
  glossary     — names/terms match the seed glossary (embedded).
Cell questions (per config x chapter cell, judge sees all 8 pairs):
  voice        — same speaker keeps the same voice/address terms.
  pronoun      — xưng hô correct and consistent, no mid-chapter switch.

Score = answers[q]["noul"] = P(yes). Higher = better.
$0 (Gemini free tier). Paced at 45K input TPM (50K cap).
Resume-safe: scores jsonl + progress json; rerun resumes.
"""
import importlib.util, json, sys, time
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
spec = importlib.util.spec_from_file_location(
    "gemini_helper", "/home/hatch/workspace/custom-connectors/custom.gemini/bin/gemini.py")
gh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gh)

WORK = Path("/home/hatch/workspace/manga-benchmark/grading")
SAMPLE = json.load(open(WORK / "sample.json"))
PAIRS = SAMPLE["pairs"]
OUT = WORK / "d1_scores.jsonl"
RAW = WORK / "d1_raw"
RAW.mkdir(exist_ok=True)
PROGRESS = WORK / "d1_progress.json"

GLOSSARY = (
    "DEMON GOD→Ma Thần; SUPREME SABER GOD→Tối Cao Đao Thần; "
    "SUPREME SABER DIVINE MARTIAL ARTS FIRST FORM→Đạo Thuật Cực Tích Kiểu Nhất; "
    "ULTIMATE SWORD MASTERY→Kiếm Thuật Cực Tích; ULTIMATE SWORD NET→Kiếm Lưới Cực Tích; "
    "TIME JET BREAKING→Phá Thời Gian Súc Gió; TIME JET→Tàu Thời Gian; "
    "VOID OF DEATH→Vùng Tử Vong; TRANSIENT HEAVENLY DEMON SWORD→Hư Thiên Ma Kiếm; "
    "BODY-BLADE UNITY→Thân Đao Nhất Thể; FIVE SACRED BEINGS→Ngũ Thánh Thể; "
    "MUN GYU→Mun Gyu; NANO→Nano; WORMHOLE→Kẽm Giun; "
    "INDESTRUCTIBLE ORIGINAL→Nguyên Bản Bất Diệt; HANJOONG WOLYA→HANJOONG WOLYA (kept); "
    "HYUN JEOLMU→HYUN JEOLMU (kept); nature realm→Tự Nhiên Giới; realm→Giới; "
    "immortal→Tiên; god→Thần; system→hệ thống."
)

PREAMBLE = (
    "You are grading English-to-Vietnamese manga translation pairs from "
    "Nano Machine, a murim (ancient martial-arts) manhwa with a futuristic "
    "system layer. Each question gives one English source line and its "
    "Vietnamese translation, plus role/speaker context. Judge each pair on "
    "its own, independently of the others. Answer strictly by the criterion "
    "in each question."
)

PAIR_Q = {
    "semantic": (
        "Is the Vietnamese translation semantically accurate — does it say "
        "what the English source says, with no invented, dropped, or "
        "distorted content?",
        "The translation is semantically accurate: same meaning, nothing invented or dropped.",
        "The translation distorts, invents, or drops content from the source."),
    "naturalness": (
        "Does the Vietnamese read naturally, like a translator who read the "
        "raw — murim register where the setting is ancient, no modern "
        "pronouns (tôi/bạn/cậu/mình...) in ancient-setting dialogue, no "
        "stiff word-by-word calque?",
        "The Vietnamese reads naturally, in the right register for the setting.",
        "The Vietnamese is awkward, literal, translationese, or uses the wrong register/pronouns."),
    "glossary": (
        "Do the names and terms in this translation match the seed glossary "
        "exactly? Glossary: " + GLOSSARY,
        "Names and terms match the seed glossary.",
        "Names or terms contradict the seed glossary or are translated inconsistently."),
}


def pair_questions(p):
    ctx = (f'Role: {p["role"]}; speaker: {p["speaker"]}.\n'
           f'English source: "{p["en"]}"\n'
           f'Vietnamese translation: "{p["vi"]}"\n')
    qs = {}
    for dim, (q, t, f) in PAIR_Q.items():
        qs[dim] = {"type": "noul", "instructions": ctx + q,
                   "criteria": {"true_description": t, "false_description": f}}
    return qs


def cell_lines(cell_pairs):
    out = []
    for i, p in enumerate(cell_pairs):
        out.append(f'{i + 1}. [{p["role"]}; speaker: {p["speaker"]}] '
                   f'EN: "{p["en"]}" || VI: "{p["vi"]}"')
    return "\n".join(out)


CELL_Q = {
    "voice": (
        "Across ALL the lines above, does each speaker keep one consistent "
        "voice and the same address terms (how they call others and are "
        "called) — no speaker randomly changing tone or form of address?",
        "Each speaker keeps one consistent voice and address terms across all lines.",
        "A speaker's voice or address terms change inconsistently across the lines."),
    "pronoun": (
        "Across ALL the lines above, is xưng hô (self/other pronouns) "
        "correct and consistent for each speaker — ancient-setting speakers "
        "do not use modern pronouns, and no speaker switches pronouns "
        "mid-chapter?",
        "Xưng hô is correct and consistent for every speaker.",
        "Xưng hô is wrong or switches mid-chapter for some speaker."),
}


def cell_questions(cell_pairs):
    ctx = ("These are all the sampled translated lines from ONE config on ONE "
           "chapter (same story, consecutive pages):\n" + cell_lines(cell_pairs) + "\n")
    qs = {}
    for dim, (q, t, f) in CELL_Q.items():
        qs[dim] = {"type": "noul", "instructions": ctx + q,
                   "criteria": {"true_description": t, "false_description": f}}
    return qs


def call(questions, tag):
    body = {"model": "gemini-decision-1",
            "input": [{"type": "text", "text": PREAMBLE}],
            "questions": questions}
    t0 = time.time()
    resp = gh.decisions_text(questions, timeout=600)
    dt = time.time() - t0
    used = resp.get("usage", {}).get("total_input_tokens")
    (RAW / f"{tag}.json").write_text(json.dumps(resp, ensure_ascii=False))
    return resp, used, dt


def main():
    done = set()
    total_tokens = 0
    if PROGRESS.exists():
        prog = json.load(open(PROGRESS))
        done = set(prog.get("done", []))
        total_tokens = prog.get("tokens_in", 0)
    print(f"[d1] pairs={len(PAIRS)} already done={len(done)}", flush=True)
    pacer = gh.Pacer()
    out_f = open(OUT, "a", encoding="utf-8")

    def save_progress():
        with open(PROGRESS, "w") as f:
            json.dump({"done": sorted(done), "tokens_in": total_tokens}, f)

    # --- pair batches of 6 (18 questions/call) ---
    todo = [p for p in PAIRS if f"pair:{p['pair_id']}" not in done]
    for start in range(0, len(todo), 6):
        chunk = todo[start:start + 6]
        questions, owners = {}, []
        qi = 0
        for p in chunk:
            for dim, q in pair_questions(p).items():
                qid = f"q{qi}"
                qi += 1
                questions[qid] = q
                owners.append((p, dim, qid))
        pacer.wait(gh.estimate_tokens(questions) * 3)  # 3q/pair, longer prompts
        try:
            resp, used, dt = call(questions, f"d1-pairs-{start}")
        except gh.ApiError as e:
            if e.code == 429:
                print(json.dumps({"STOP": "HTTP 429", "body": e.body[:300]}), flush=True)
                out_f.close()
                save_progress()
                return 2
            raise
        if used:
            pacer.mark(used)
            total_tokens += used
        ans = resp.get("answers", {})
        for p, dim, qid in owners:
            a = ans.get(qid, {})
            v = a.get("noul", a.get("probability"))
            out_f.write(json.dumps({"judge": "decision1", "kind": "pair",
                                    "pair_id": p["pair_id"], "config": p["config"],
                                    "chapter": p["chapter"], "dim": dim,
                                    "p_yes": v}, ensure_ascii=False) + "\n")
            done.add(f"pair:{p['pair_id']}")
        out_f.flush()
        save_progress()
        print(f"[d1] pairs {start + len(chunk)}/{len(todo)} tok_in={used} {dt:.1f}s",
              flush=True)

    # --- cell batches of 5 cells (10 questions/call) ---
    cells = {}
    for p in PAIRS:
        if p["sample_kind"] == "stratified":
            cells.setdefault((p["config"], p["chapter"]), []).append(p)
    cell_keys = sorted(cells)
    todo_cells = [k for k in cell_keys if f"cell:{k[0]}-ch{k[1]}" not in done]
    for start in range(0, len(todo_cells), 5):
        chunk = todo_cells[start:start + 5]
        questions, owners = {}, []
        qi = 0
        for k in chunk:
            for dim, q in cell_questions(cells[k]).items():
                qid = f"q{qi}"
                qi += 1
                questions[qid] = q
                owners.append((k, dim, qid))
        pacer.wait(gh.estimate_tokens(questions) * 3)
        try:
            resp, used, dt = call(questions, f"d1-cells-{start}")
        except gh.ApiError as e:
            if e.code == 429:
                print(json.dumps({"STOP": "HTTP 429", "body": e.body[:300]}), flush=True)
                out_f.close()
                save_progress()
                return 2
            raise
        if used:
            pacer.mark(used)
            total_tokens += used
        ans = resp.get("answers", {})
        for k, dim, qid in owners:
            a = ans.get(qid, {})
            v = a.get("noul", a.get("probability"))
            out_f.write(json.dumps({"judge": "decision1", "kind": "cell",
                                    "cell": f"{k[0]}-ch{k[1]}",
                                    "config": k[0], "chapter": k[1], "dim": dim,
                                    "p_yes": v}, ensure_ascii=False) + "\n")
            done.add(f"cell:{k[0]}-ch{k[1]}")
        out_f.flush()
        save_progress()
        print(f"[d1] cells {start + len(chunk)}/{len(todo_cells)} tok_in={used} {dt:.1f}s",
              flush=True)

    out_f.close()
    print(json.dumps({"DONE": True, "tokens_in": total_tokens}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
