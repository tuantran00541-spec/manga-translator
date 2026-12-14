"""CTD v4 two-heads routing (Worker A, 2026-12-14).

Deterministic routing from manifest metadata only (type/group/id).
Heads: A = dialogue/narration in bubble/box, B = display/SFX/glow/free text.
route(entry) -> dict(head, wA, wB, neg_wA, neg_wB, note)
  head: 'A' | 'B' | 'AB' | 'NEG'
  wA/wB: positive-supervision weight multiplier per head (0 = not supervised)
  neg_wA/neg_wB: negative-pixel weight multiplier per head for NEG entries
                 (for positives, negative pixels use the head's base neg weight)
Rig contract: per-head loss must be normalised per head (mean over that
head's supervised pixels in the batch), else B pixel mass (~9x A) dominates
the shared backbone gradient. AB entries supervise both heads with the
same mask. NEG entries supervise both heads with target 0, head-weighted.
"""
import re

# --- positive routing by type (eye-checked 2026-12-14, see worker-a.md) ---
TYPE_HEAD = {
    # A: bubble/box typeset text
    "dialogue": "A",        # bubble text (kowloon 'TONK' SFX-in-dialogue noise noted)
    "narration": "A",       # caption boxes
    "dialogue_edge": "A",   # real shout dialogue at bubble edge
    "small": "A",           # eye: tiny dialogue sentences on flat bubble interior
    "flatwhite": "A",       # eye: typeset control text on flat white (POSITIVE masks)
    # B: display / SFX / glow / free text
    "sfx": "B",
    "sfx_hollow": "B",      # real hollow SFX glyphs; synth hollow = ring mask
    "glow": "B",
    "glow_real": "B",       # val-only real glow probe
    "credits": "B",         # eye: tiny typeset on banner/dark, never in bubble
    "harvest_pos": "B",     # eye: display/SFX/watermark/title, fat dilated masks;
                            # ~1/12 bubble dialogue noise accepted (no metadata split)
    "other": "B",           # eye: blue glow title text (1 entry)
    # AB: size/effect classes that cross containers
    "single": "AB",         # single glyphs: bubble '?' and free display glyphs
    "sfx_shadow": "AB",     # eye: shadowed shout dialogue + SFX glyphs mixed
    # NEG
    "hard_negative": "NEG",
    "negative": "NEG",
    "screentone": "NEG",
    "glow_neg": "NEG",      # val-only glow negatives
}

def _neg_weights(e):
    """Head-specific negative weights for NEG entries, by id/group subtype."""
    i, g, t = e["id"], e.get("group", ""), e["type"]
    if "dialogue" in i or "narration" in i:
        # empty bubble / empty caption box: teach A that empty container = 0
        return 1.5, 0.5, "empty-container HN -> A-weighted"
    if g == "synth_glow2" or "glow2neg" in i or t == "glow_neg":
        return 0.5, 1.5, "glow negative (streaks/brightpatch) -> B-weighted"
    if re.search(r"hndark|hn_dark|hntone|hn_tone|hnbanner|hn_banner|hn_busy", i) or t == "screentone":
        return 0.75, 1.5, "dark/tone/banner art HN -> B-weighted (B FP risk on art)"
    if i.startswith(("hn_a_", "sm_hn", "wud_hn", "kow_hn")) or g.startswith("harvest"):
        return 1.0, 1.25, "real-art HN -> both, B slightly higher"
    return 1.0, 1.0, "plain negative -> equal"

def route(e):
    t = e["type"]
    if t not in TYPE_HEAD:
        raise KeyError(f"unrouted type {t!r} entry {e['id']}")
    head = TYPE_HEAD[t]
    if head == "NEG":
        na, nb, note = _neg_weights(e)
        return {"head": "NEG", "wA": 0.0, "wB": 0.0,
                "neg_wA": na, "neg_wB": nb, "note": note}
    wA = 1.0 if head in ("A", "AB") else 0.0
    wB = 1.0 if head in ("B", "AB") else 0.0
    note = ""
    if t == "harvest_pos":
        note = "fat dilated mask: B boundary-ignore band recommended (see report)"
    if t == "glow" and e.get("group", "").startswith("synth"):
        note = "synth glow: anneal + weight cap 0.6 (see report)"
    return {"head": head, "wA": wA, "wB": wB,
            "neg_wA": 1.0, "neg_wB": 1.0, "note": note}

if __name__ == "__main__":
    import json, pathlib, sys
    # Optional self-check against a dataset manifest: argv[1] or the
    # coordinator VM default. On CI runners neither exists — print the
    # routing table and exit 0 (the train rig validates routing on
    # the real dataset it loads).
    cands = [pathlib.Path(sys.argv[1])] if len(sys.argv) > 1 else [
        pathlib.Path.home() / "workspace/data-phe-20261212/work/ctd-a1-v4/worker-a2/dataset-v4.json"]
    p = next((c for c in cands if c.exists()), None)
    if p is None:
        print("head_routing: no dataset manifest found, routing table only")
        for t in sorted(TYPE_HEAD):
            print(f"  {t}: {TYPE_HEAD[t]}")
        raise SystemExit(0)
    entries = json.loads(p.read_text())["entries"]
    from collections import Counter
    c = Counter(route(e)["head"] for e in entries)
    print(c, "total", sum(c.values()))
