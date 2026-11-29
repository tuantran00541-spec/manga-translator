#!/usr/bin/env python3
"""Stage 4 judge 2 — Jev 1.13-free via 100milionseek, native POST
/v1/systemone {model, state, questions}. Same 5 dimensions as Decision 1:

Pair questions (per sampled region): semantic, naturalness, glossary.
Cell questions (per config x chapter cell): voice, pronoun.

Score = answers[q]["noul"] = P(yes). Higher = better.
$0 (free tier). 2 pairs per call (6 questions) after a --probe check that
batched pairs still get distinct, sensible answers. 1 call per cell.
Resume-safe: scores jsonl + progress json; rerun resumes.
Browser User-Agent required (see connector doc).
"""
import json, sys, time, urllib.request, urllib.error
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request

WORK = Path("/home/hatch/workspace/manga-benchmark/grading")
SAMPLE = json.load(open(WORK / "sample.json"))
PAIRS = SAMPLE["pairs"]
OUT = WORK / "jev_scores.jsonl"
RAW = WORK / "jev_raw"
RAW.mkdir(exist_ok=True)
PROGRESS = WORK / "jev_progress.json"

BASE = "https://100milionseek.top/v1"
MODEL = "jev-1.13-free"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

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

STANDARD = ("Strict grading: judge only what the question asks, on the pair "
            "it names. A single invented/dropped content word, one wrong "
            "name/term, or one modern pronoun in ancient-setting dialogue "
            "counts as a failure on that dimension.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


def post(state, questions, timeout=300):
    body = {"model": MODEL, "state": state, "questions": questions}
    req = urllib.request.Request(
        BASE + "/systemone", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": UA})
    add_surrogate_to_request(req, "custom.100milionseek", allowed_hosts=["100milionseek.top"])
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=timeout) as r:
        return json.loads(r.read())


def pair_state_text(p, n):
    return (f"PAIR {n}: role={p['role']}; speaker={p['speaker']}; "
            f"English source: \"{p['en']}\" || "
            f"Vietnamese translation: \"{p['vi']}\"")


def pair_questions(n):
    return {
        f"p{n}_semantic": {"type": "noul", "instructions": (
            f"For PAIR {n} only: is the Vietnamese translation semantically "
            "accurate — does it say what the English source says, with no "
            "invented, dropped, or distorted content?")},
        f"p{n}_naturalness": {"type": "noul", "instructions": (
            f"For PAIR {n} only: does the Vietnamese read naturally, like a "
            "translator who read the raw — murim register where the setting "
            "is ancient, no modern pronouns (tôi/bạn/cậu/mình...) in "
            "ancient-setting dialogue, no stiff word-by-word calque?")},
        f"p{n}_glossary": {"type": "noul", "instructions": (
            f"For PAIR {n} only: do the names and terms in this translation "
            f"match the seed glossary exactly? Glossary: {GLOSSARY}")},
    }


def grade_pairs(chunk):
    state = {"task": "Grade English-to-Vietnamese manga translation pairs "
                    "from Nano Machine, a murim manhwa with a system layer.",
             "grading_standard": STANDARD,
             "glossary": GLOSSARY,
             "pairs": "\n".join(pair_state_text(p, i + 1)
                                 for i, p in enumerate(chunk))}
    questions = {}
    for i in range(len(chunk)):
        questions.update(pair_questions(i + 1))
    return post(state, questions)


def grade_cell(cell_pairs, cell_id):
    lines = []
    for i, p in enumerate(cell_pairs):
        lines.append(f'{i + 1}. [{p["role"]}; speaker: {p["speaker"]}] '
                     f'EN: "{p["en"]}" || VI: "{p["vi"]}"')
    state = {"task": "Grade voice/pronoun consistency across sampled lines "
                    "from ONE config on ONE chapter of Nano Machine (same "
                    "story, consecutive pages).",
             "grading_standard": STANDARD,
             "cell": cell_id,
             "lines": "\n".join(lines)}
    questions = {
        "voice": {"type": "noul", "instructions": (
            "Across ALL the lines above, does each speaker keep one "
            "consistent voice and the same address terms — no speaker "
            "randomly changing tone or form of address?")},
        "pronoun": {"type": "noul", "instructions": (
            "Across ALL the lines above, is xưng hô (self/other pronouns) "
            "correct and consistent for each speaker — ancient-setting "
            "speakers do not use modern pronouns, and no speaker switches "
            "pronouns mid-chapter?")},
    }
    return post(state, questions)


def probe():
    chunk = PAIRS[:2]
    print("PROBE pairs:", [p["pair_id"] for p in chunk], flush=True)
    for p in chunk:
        print("  ", p["en"][:60], "=>", p["vi"][:60], flush=True)
    t0 = time.time()
    data = grade_pairs(chunk)
    print(f"PROBE {time.time() - t0:.1f}s", json.dumps(data.get("answers", {}),
          ensure_ascii=False), flush=True)
    print("usage:", data.get("usage"), flush=True)
    return 0


def main():
    if "--probe" in sys.argv:
        return probe()
    done = set()
    if PROGRESS.exists():
        done = set(json.load(open(PROGRESS)).get("done", []))
    print(f"[jev] pairs={len(PAIRS)} already done={len(done)}", flush=True)
    out_f = open(OUT, "a", encoding="utf-8")

    def save():
        with open(PROGRESS, "w") as f:
            json.dump({"done": sorted(done)}, f)

    todo = [p for p in PAIRS if f"pair:{p['pair_id']}" not in done]
    for start in range(0, len(todo), 2):
        chunk = todo[start:start + 2]
        tag = f"jev-pairs-{start}"
        ok = False
        for attempt in (1, 2, 3):
            try:
                t0 = time.time()
                data = grade_pairs(chunk)
                dt = time.time() - t0
                (RAW / f"{tag}.json").write_text(json.dumps(data, ensure_ascii=False))
                ans = data.get("answers", {})
                for i, p in enumerate(chunk):
                    for dim in ("semantic", "naturalness", "glossary"):
                        a = ans.get(f"p{i + 1}_{dim}", {})
                        v = a.get("noul", a.get("probability"))
                        out_f.write(json.dumps(
                            {"judge": "jev", "kind": "pair",
                             "pair_id": p["pair_id"], "config": p["config"],
                             "chapter": p["chapter"], "dim": dim,
                             "p_yes": v}, ensure_ascii=False) + "\n")
                        done.add(f"pair:{p['pair_id']}")
                out_f.flush()
                save()
                print(f"[jev] pairs {start + len(chunk)}/{len(todo)} {dt:.1f}s "
                      f"usage={data.get('usage')}", flush=True)
                ok = True
                break
            except urllib.error.HTTPError as e:
                print(f"[jev] HTTP {e.code} attempt {attempt}: "
                      f"{e.read().decode(errors='replace')[:300]}", flush=True)
                time.sleep(10 * attempt)
            except Exception as e:
                print(f"[jev] error attempt {attempt}: {e}", flush=True)
                time.sleep(10 * attempt)
        if not ok:
            print(json.dumps({"STOP": "jev pair batch failed 3x",
                              "at": start}), flush=True)
            out_f.close()
            save()
            return 2

    cells = {}
    for p in PAIRS:
        if p["sample_kind"] == "stratified":
            cells.setdefault((p["config"], p["chapter"]), []).append(p)
    for k in sorted(cells):
        cell_id = f"{k[0]}-ch{k[1]}"
        if f"cell:{cell_id}" in done:
            continue
        ok = False
        for attempt in (1, 2, 3):
            try:
                t0 = time.time()
                data = grade_cell(cells[k], cell_id)
                dt = time.time() - t0
                (RAW / f"jev-cell-{cell_id}.json").write_text(
                    json.dumps(data, ensure_ascii=False))
                ans = data.get("answers", {})
                for dim in ("voice", "pronoun"):
                    a = ans.get(dim, {})
                    v = a.get("noul", a.get("probability"))
                    out_f.write(json.dumps(
                        {"judge": "jev", "kind": "cell", "cell": cell_id,
                         "config": k[0], "chapter": k[1], "dim": dim,
                         "p_yes": v}, ensure_ascii=False) + "\n")
                done.add(f"cell:{cell_id}")
                out_f.flush()
                save()
                print(f"[jev] cell {cell_id} {dt:.1f}s", flush=True)
                ok = True
                break
            except urllib.error.HTTPError as e:
                print(f"[jev] cell {cell_id} HTTP {e.code} attempt {attempt}: "
                      f"{e.read().decode(errors='replace')[:300]}", flush=True)
                time.sleep(10 * attempt)
            except Exception as e:
                print(f"[jev] cell {cell_id} error attempt {attempt}: {e}", flush=True)
                time.sleep(10 * attempt)
        if not ok:
            print(json.dumps({"STOP": "jev cell failed 3x", "cell": cell_id}),
                  flush=True)
            out_f.close()
            save()
            return 2

    out_f.close()
    print(json.dumps({"DONE": True}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
