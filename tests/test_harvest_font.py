"""Unit tests for the harvested-stroke copy renderer (app/render/harvest_font.py)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.render import harvest_font as hf


def _word_mask(word: str, h: int = 40) -> np.ndarray:
    """Synthetic bold word mask via parametric zero-font rasterizer."""
    from app.render.zero_font import _default_style, _render_word_probe_mask

    m = _render_word_probe_mask(word, _default_style(), height=h)
    assert m is not None and m.any()
    return m.astype(np.uint8)


def _glyph_mask(ch: str, h: int = 40) -> np.ndarray:
    return _word_mask(ch, h)


def test_split_word_chars_exact_count():
    for word in ("HELLO", "WORLD", "TEST"):
        glyphs = hf.split_word_chars(_word_mask(word), len(word))
        assert glyphs is not None, word
        assert len(glyphs) == len(word)
        for gm, _box in glyphs:
            assert gm.sum() >= 3


def test_split_word_chars_dp_fallback():
    # Touching letters (dilated) force the DP fallback path to still split.
    m = _word_mask("HI")
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    glyphs = hf.split_word_chars(m, 2)
    assert glyphs is not None
    assert len(glyphs) == 2


def test_harvest_glyph_roundtrip_iou():
    for ch in ("H", "O", "E", "A"):
        gm = _glyph_mask(ch)
        g = hf.harvest_glyph(gm)
        assert g is not None, ch
        alpha = hf._glyph_box_alpha(g, g.h)
        r = (alpha > 0).astype(np.uint8)
        m = gm[:r.shape[0], :r.shape[1]]
        iou = (r & m).sum() / max(1, (r | m).sum())
        assert iou > 0.55, (ch, iou)


def test_radius_correction_shrinks_halo():
    gm = _glyph_mask("O")
    g = hf.harvest_glyph(gm)
    assert g is not None
    alpha = hf._glyph_box_alpha(g, g.h)
    r = (alpha > 0).astype(np.uint8)
    # Corrected render must not balloon beyond the source ink area.
    assert r.sum() <= gm.sum() * 1.35


def test_dot_stroke_preserved():
    # Hand-built "!": stem + separate dot disk (parametric "!" is one stroke).
    gm = np.zeros((44, 12), np.uint8)
    gm[2:28, 4:8] = 1
    cv2.circle(gm, (6, 38), 3, 1, -1)
    g = hf.harvest_glyph(gm)
    assert g is not None
    assert len(g.strokes) >= 2, "stem + dot strokes expected"
    alpha = hf._glyph_box_alpha(g, g.h)
    r = (alpha > 0).astype(np.uint8)
    n, _lbl = cv2.connectedComponents(r, 8)
    assert n - 1 >= 2, "dot must render as a separate component"


def _bank_from_word(word: str) -> hf.GlyphBank:
    bank = hf.GlyphBank()
    wm = _word_mask(word, 44)
    glyphs = hf.split_word_chars(wm, len(word))
    assert glyphs is not None
    wh = wm.shape[0]
    for ch, (gm, (gx1, gy1, gx2, gy2)) in zip(word, glyphs):
        g = hf.harvest_glyph(gm)
        assert g is not None
        bank.add(ch, hf.BankEntry(glyph=g, rel_h=(gy2 - gy1) / wh,
                                  rel_y0=gy1 / wh, rel_w=(gx2 - gx1) / wh))
    return bank


def test_bank_pick_identity():
    bank = _bank_from_word("BOOM")
    for ch in "BOM":
        e = bank.pick(ch)
        assert e is not None, ch
    # B pick must look like B, not like O: identity to B template beats O template.
    e_b = bank.pick("B")
    ident_b = hf._identity_iou(e_b.glyph.mask, hf._parametric_mask("B"))
    ident_o = hf._identity_iou(e_b.glyph.mask, hf._parametric_mask("O"))
    assert ident_b > ident_o


def test_vi_composition_marks():
    bank = _bank_from_word("AEOUD")
    for ch in ("Ấ", "Ơ", "Đ", "Ụ"):
        alpha, adv, _pad = hf._char_alpha(bank, ch, 40.0, fidelity=False)
        assert alpha is not None and alpha.any(), ch
        assert adv > 0
    # Stacked mark (circ+acute) must place ink above the base cap top.
    alpha, _adv, _pad = hf._char_alpha(bank, "Ấ", 40.0, fidelity=False)
    head = int(round(40 * 0.80))
    assert alpha[:head, :].any(), "stacked marks must render above cap box"
    # Dot below (Ụ) must place ink below the cap box.
    alpha, _adv, _pad = hf._char_alpha(bank, "Ụ", 40.0, fidelity=False)
    assert alpha[head + 40:, :].any(), "dot-below must render under cap box"


def test_vi_coverage_and_fallback_entry():
    bank = _bank_from_word("AEOUD")
    assert hf.vi_coverage(bank, "ĐƯỢC") > 0.0
    entry, how = bank.entry_for("Ấ")
    assert entry is not None and how in ("exact", "base")
    _entry, how = bank.entry_for("Z")
    assert how == "missing"


def test_synth_i_when_bank_lacks_i():
    bank = _bank_from_word("HELO")
    entry, how = bank.entry_for("I")
    assert how == "synth_i"
    alpha, adv, _pad = hf._char_alpha(bank, "Í", 40.0, fidelity=False)
    assert alpha is not None and alpha.any()
    assert adv > 0


def test_word_probe_mask():
    bank = _bank_from_word("HELLO")
    pm = hf.harvest_word_probe_mask(bank, "HELLO", height=28)
    assert pm is not None and pm.any()
    assert hf.harvest_word_probe_mask(bank, "", height=28) is None


def test_face_contract():
    bank = _bank_from_word("HELLOAEOUD")
    from app.render.zero_font import _default_style, zero_font_style_context

    ctx = hf.HarvestContext(bank=bank)
    with zero_font_style_context(_default_style()):
        face = hf.get_harvest_face(48, ctx, dna=_default_style())
        assert face.getlength("HELLO") > 0
        assert face.getlength("HELLO WORLD") > face.getlength("HELLO")
        bb = face.getbbox("HELLO")
        assert bb[2] > bb[0] and bb[3] > bb[1]
        tight, (x0, y0, x1, y1) = face._render_cached("ĐƯỢC")
        assert tight.any()
        assert x1 - x0 == tight.shape[1] and y1 - y0 == tight.shape[0]
        ascent, descent = face.getmetrics()
        assert ascent > 0 and descent > 0
        mask, offset = face.getmask2("HELLO")
        assert mask.size[0] > 0 and mask.size[1] > 0


def test_face_missing_glyph_parametric_fallback():
    bank = _bank_from_word("HELO")
    from app.render.zero_font import _default_style, zero_font_style_context

    ctx = hf.HarvestContext(bank=bank)
    with zero_font_style_context(_default_style()):
        face = hf.get_harvest_face(48, ctx, dna=_default_style())
        # Z is missing from the bank: parametric fallback must still render ink.
        tight, _bbox = face._render_cached("Z")
        assert tight.any()


def test_winner_pick_gate():
    bank = _bank_from_word("HELLO")
    from app.render.zero_font import _default_style

    # Raw page: white bg with the word HELLO drawn dark in a box.
    raw = np.full((120, 300, 3), 255, np.uint8)
    wm = _word_mask("HELLO", 44)
    sub = raw[30:30 + wm.shape[0], 20:20 + wm.shape[1]]
    sub[wm > 0] = 0
    box = (10, 20, 10 + wm.shape[1] + 20, 20 + wm.shape[0] + 20)
    verdict = hf.decide_harvest(raw, box, "HELLO", "XIN CHÀO", _default_style(), bank, kind="speech")
    assert verdict["coverage"] >= 0.0
    assert verdict["use"] in (True, False)
    if verdict["s_harv"] is not None and verdict["s_param"] is not None:
        assert verdict["use"] == (verdict["s_harv"] > verdict["s_param"] + hf.WINNER_MARGIN
                                   and verdict["coverage"] >= hf.COVERAGE_MIN)


def test_env_kill_switch(monkeypatch):
    monkeypatch.setenv("MANGA_HARVEST_FONT", "0")
    assert hf.harvest_env_enabled() is False
    monkeypatch.setenv("MANGA_HARVEST_FONT", "1")
    assert hf.harvest_env_enabled() is True


def test_context_roundtrip():
    bank = _bank_from_word("HELO")
    ctx = hf.HarvestContext(bank=bank, fidelity=True)
    assert hf.get_active_harvest() is None
    with hf.harvest_style_context(ctx):
        assert hf.get_active_harvest() is ctx
    assert hf.get_active_harvest() is None
    with hf.harvest_style_context(None):
        assert hf.get_active_harvest() is None


def test_punctuation_routes_parametric():
    # User-directed: punctuation glyphs take the parametric fallback.
    bank = _bank_from_word("HELO")
    for ch in ("!", "?", ".", ",", "…"):
        alpha, _adv, _pad = hf._char_alpha(bank, ch, 40.0, fidelity=False)
        assert alpha is None, ch
        _entry, how = bank.entry_for(ch)
        assert how == "punct"
    assert hf.is_punct_only("!!!")
    assert hf.is_punct_only("?!")
    assert not hf.is_punct_only("WAIT!")
    assert not hf.is_punct_only("OK")
    # Punctuation counts as covered (parametric renders it by design).
    assert hf.vi_coverage(bank, "HELO!") == 1.0
    # Face still renders punctuation ink via parametric fallback.
    from app.render.zero_font import _default_style, zero_font_style_context

    ctx = hf.HarvestContext(bank=bank)
    with zero_font_style_context(_default_style()):
        face = hf.get_harvest_face(48, ctx, dna=_default_style())
        tight, _bbox = face._render_cached("HELO!!!")
        assert tight.any()
        assert face.getlength("HELO!!!") > face.getlength("HELO")


def test_punct_only_translation_takes_parametric_path():
    bank = _bank_from_word("HELLO")
    from app.render.zero_font import _default_style

    raw = np.full((120, 300, 3), 255, np.uint8)
    wm = _word_mask("HELLO", 44)
    sub = raw[30:30 + wm.shape[0], 20:20 + wm.shape[1]]
    sub[wm > 0] = 0
    box = (10, 20, 10 + wm.shape[1] + 20, 20 + wm.shape[0] + 20)
    verdict = hf.decide_harvest(raw, box, "HELLO", "!!!", _default_style(), bank, kind="speech")
    assert verdict["use"] is False
    assert verdict.get("reason") == "punct_only_parametric"


def test_glyph_bank_uid_and_bank_scoped_face_cache():
    from app.render.harvest_font import GlyphBank, HarvestContext, get_harvest_face

    b1 = GlyphBank()
    b2 = GlyphBank()
    assert b2.uid > b1.uid
    f1 = get_harvest_face(24, HarvestContext(bank=b1, fidelity=False))
    f1_again = get_harvest_face(24, HarvestContext(bank=b1, fidelity=False))
    f2 = get_harvest_face(24, HarvestContext(bank=b2, fidelity=False))
    assert f1 is f1_again
    assert f1 is not f2
    assert f1.bank is b1 and f2.bank is b2


def test_get_chapter_bank_cached_caches_negative_result(tmp_path, monkeypatch):
    from app import config as app_config
    from app.render import harvest_font as hf

    cid = "ch_neg_cache_test"
    proc = tmp_path / "processed" / cid
    proc.mkdir(parents=True)
    (proc / "manifest.json").write_text('{"pages": []}', encoding="utf-8")
    monkeypatch.setattr(app_config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(app_config, "RAW_DIR", tmp_path / "raw")
    hf._BANK_CACHE.clear()

    calls = {"n": 0}
    orig_build = hf.build_chapter_bank

    def counting_build(*args, **kwargs):
        calls["n"] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(hf, "build_chapter_bank", counting_build)
    assert hf.get_chapter_bank_cached(cid) is None
    assert hf.get_chapter_bank_cached(cid) is None
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# Pick consensus / identity gate / splitter stack regressions (2026-12-20
# review of the glyph-poisoning fix on 72e288d3e).
# ---------------------------------------------------------------------------

def _entry_from_mask(gm: np.ndarray, word_h: int = 48) -> hf.BankEntry:
    g = hf.harvest_glyph(gm)
    assert g is not None
    ys, xs = np.nonzero(gm)
    return hf.BankEntry(glyph=g, rel_h=(ys.max() - ys.min() + 1) / word_h,
                        rel_y0=ys.min() / word_h, rel_w=(xs.max() - xs.min() + 1) / word_h)


def _glyph_variant(ch: str, h: int = 44, dilate: int = 0, erode: int = 0) -> np.ndarray:
    m = _glyph_mask(ch, h)
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    if erode:
        m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    return m


def _ident(mask: np.ndarray, ch: str) -> float:
    return hf._identity_iou(mask, hf._parametric_mask(ch))


def test_pick_consensus_rejects_poisoned_minority():
    # 3 true N + 1 X mislabeled as N: consensus must pick an N-like glyph.
    bank = hf.GlyphBank()
    bank.add("N", _entry_from_mask(_glyph_variant("N", 44)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 40, dilate=3)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 48, erode=3)))
    bank.add("N", _entry_from_mask(_glyph_variant("X", 44)))
    pick = bank.pick("N")
    assert pick is not None
    assert _ident(pick.glyph.mask, "N") > _ident(pick.glyph.mask, "X")


def test_pick_below_floor_returns_none():
    # Four unrelated garbage blobs: no coherent median -> parametric fallback.
    bank = hf.GlyphBank()
    rng = np.random.default_rng(11)
    for _ in range(4):
        gm = (rng.random((40, 30)) > 0.9).astype(np.uint8)
        gm = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if gm.sum() < 20:
            gm[5:35, 5:25] = 1
        bank.add("Q", _entry_from_mask(gm))
    assert bank.pick("Q") is None


def test_pick_majority_poison_rejected_by_letter_gate():
    # 3 X + 1 N mislabeled as N (majority poisoning): consensus alone picks
    # an X (its median IS X). The letter gate must reject the letter ->
    # parametric fallback renders a correct N. Fails on pre-gate code.
    bank = hf.GlyphBank()
    bank.add("N", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("N", _entry_from_mask(_glyph_variant("X", 40, dilate=3)))
    bank.add("N", _entry_from_mask(_glyph_variant("X", 48, erode=3)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 42, dilate=3)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 46, erode=3)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 44)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 42, dilate=3)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 44)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 42, dilate=3)))
    bank.add("M", _entry_from_mask(_glyph_variant("M", 44)))
    bank.add("M", _entry_from_mask(_glyph_variant("M", 42, dilate=3)))
    assert bank.pick("N") is None
    # The healthy X letter is unaffected.
    assert bank.pick("X") is not None


def test_pick_two_style_letter_kept():
    # One letter in two styles (thin + bold): votes scatter, gate stays open.
    bank = hf.GlyphBank()
    bank.add("N", _entry_from_mask(_glyph_variant("N", 44)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 44, dilate=5)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 42, dilate=3)))
    bank.add("N", _entry_from_mask(_glyph_variant("N", 46, erode=3)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 44)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 44)))
    bank.add("M", _entry_from_mask(_glyph_variant("M", 44)))
    pick = bank.pick("N")
    assert pick is not None
    assert _ident(pick.glyph.mask, "N") > _ident(pick.glyph.mask, "X")


def test_pick_singleton_poison_rejected_by_gate():
    # One X mislabeled as N (singleton: consensus cannot see it). The
    # cross-letter gate must reject it -> parametric fallback, not render X.
    bank = hf.GlyphBank()
    bank.add("N", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 42, dilate=3)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 44)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 44)))
    assert bank.pick("N") is None


def test_pick_singleton_true_letter_kept():
    # A genuine singleton N must survive the gate.
    bank = hf.GlyphBank()
    bank.add("N", _entry_from_mask(_glyph_variant("N", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 44)))
    bank.add("X", _entry_from_mask(_glyph_variant("X", 42, dilate=3)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 44)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 44)))
    bank.add("M", _entry_from_mask(_glyph_variant("M", 44)))
    pick = bank.pick("N")
    assert pick is not None
    assert _ident(pick.glyph.mask, "N") > _ident(pick.glyph.mask, "X")


def test_pick_wi_contamination_rescued_by_gate():
    # W bank holding one W and one I: consensus alone picks the I (it covers
    # the union median); the gate must fall through to the true W.
    bank = hf.GlyphBank()
    bank.add("W", _entry_from_mask(_glyph_variant("W", 44)))
    bank.add("W", _entry_from_mask(_glyph_variant("I", 44)))
    bank.add("I", _entry_from_mask(_glyph_variant("I", 44)))
    bank.add("I", _entry_from_mask(_glyph_variant("I", 42, dilate=3)))
    bank.add("H", _entry_from_mask(_glyph_variant("H", 44)))
    bank.add("O", _entry_from_mask(_glyph_variant("O", 44)))
    pick = bank.pick("W")
    assert pick is not None
    assert _ident(pick.glyph.mask, "W") > _ident(pick.glyph.mask, "I")


def _bang_mask(h: int = 44, stem_w: int = 4, dot_r: int = 3, dx: int = 0) -> np.ndarray:
    """Hand-built '!': stem + separate dot (dot center shifted dx px)."""
    m = np.zeros((h, 14), np.uint8)
    m[2:h - 12, 5:5 + stem_w] = 1
    cv2.circle(m, (5 + stem_w // 2 + dx, h - 5), dot_r, 1, -1)
    return m


def _qmark_mask(h: int = 44) -> np.ndarray:
    m = np.zeros((h, 20), np.uint8)
    cv2.ellipse(m, (10, 13), (7, 9), 0, 180, 430, 1, 4)
    m[18:26, 8:12] = 1
    cv2.circle(m, (10, h - 5), 3, 1, -1)
    return m


def _hstack(parts, gap: int = 6) -> np.ndarray:
    H = max(p.shape[0] for p in parts)
    W = sum(p.shape[1] for p in parts) + gap * (len(parts) - 1)
    out = np.zeros((H, W), np.uint8)
    x = 0
    for p in parts:
        out[:p.shape[0], x:x + p.shape[1]] |= p
        x += p.shape[1] + gap
    return out


def test_split_bang_counts_one_slot():
    # "HEY!" with a two-piece "!": exactly 4 glyphs, "!" glyph holds both pieces.
    mask = _hstack([_glyph_mask("H"), _glyph_mask("E"), _glyph_mask("Y"), _bang_mask()])
    glyphs = hf.split_word_chars(mask, 4)
    assert glyphs is not None and len(glyphs) == 4
    bang = glyphs[3][0]
    n, _lbl = cv2.connectedComponents((bang > 0).astype(np.uint8), 8)
    assert n - 1 == 2, "stem + dot must land in one glyph slot"


def test_split_double_bang_and_question_bang():
    glyphs = hf.split_word_chars(_hstack([_bang_mask(), _bang_mask()]), 2)
    assert glyphs is not None and len(glyphs) == 2
    glyphs = hf.split_word_chars(_hstack([_qmark_mask(), _bang_mask()]), 2)
    assert glyphs is not None and len(glyphs) == 2


def test_split_quote_not_merged_into_letter():
    # A quote blob hovering over A's right edge is its own glyph: the split
    # must yield A / quote / B with A intact (not A sliced by a valley cut).
    def ink_crop(m):
        ys, xs = np.nonzero(m)
        return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    qm = np.zeros((64, 72), np.uint8)
    ac = ink_crop(_glyph_variant("A", 44))
    qm[10:10 + ac.shape[0], 2:2 + ac.shape[1]] |= ac
    qm[2:8, 31:37] = 1  # quote blob, x-overlaps A's right edge by 2px
    bc = ink_crop(_glyph_variant("B", 44))
    qm[10:10 + bc.shape[0], 39:39 + bc.shape[1]] |= bc
    glyphs = hf.split_word_chars(qm, 3)
    assert glyphs is not None and len(glyphs) == 3
    a_box = glyphs[0][1]
    assert a_box[2] - a_box[0] >= ac.shape[1] - 1, "A must not be sliced"
    q_box = glyphs[1][1]
    assert q_box[3] - q_box[1] <= 8, "middle glyph is the quote blob"


def test_is_vertical_stack_guards():
    # Genuine "!" dot+stem (BB geometry: ratio 0.43, dot 6px in 27px word).
    assert hf._is_vertical_stack([144, 21, 151, 27], [148, 0, 157, 18], 27)
    # Quote blob over a letter: 2px overlap of a 6px piece -> no merge.
    assert not hf._is_vertical_stack([2, 10, 33, 61], [31, 2, 37, 8], 64)
    # Apostrophe next to a letter body: ratio 0.14 -> no merge.
    assert not hf._is_vertical_stack([0, 0, 8, 14], [7, 21, 14, 34], 64)
    # Same x-range but y-overlapping boxes are not a stack.
    assert not hf._is_vertical_stack([0, 0, 10, 20], [2, 10, 8, 30], 40)


def test_self_render_iou_tiny_glyph_no_crash():
    for hh, ww in [(3, 3), (2, 5), (3, 10), (2, 2)]:
        gm = np.ones((hh, ww), np.uint8)
        g = hf.HarvestGlyph(h=hh, w=ww, strokes=[], ink_area=int(gm.sum()), mask=gm)
        e = hf.BankEntry(glyph=g, rel_h=0.1, rel_y0=0.0, rel_w=0.1)
        assert hf._self_render_iou(e) == 0.0
    # Real glyph whose mask is far smaller than its render: padded, no crash.
    g = hf.harvest_glyph(_glyph_mask("O"))
    assert g is not None
    g.mask = np.ones((3, 3), np.uint8)
    e = hf.BankEntry(glyph=g, rel_h=0.9, rel_y0=0.0, rel_w=0.7)
    assert 0.0 <= hf._self_render_iou(e) <= 1.0


def test_pick_norm_and_median_caches():
    bank = _bank_from_word("BOOM")
    e = bank.entries["B"][0]
    assert e.norm_mask() is e.norm_mask()
    m1 = bank.letter_median("B")
    assert m1 is bank.letter_median("B")
    pick1 = bank.pick("B")
    bank.add("B", _entry_from_mask(_glyph_variant("B", 40, dilate=3)))
    assert bank.letter_median("B") is not m1, "add must invalidate medians"
    assert bank.pick("B") is not None and pick1 is not None


def test_bank_entry_self_render_iou_caches(monkeypatch):
    g = hf.harvest_glyph(_glyph_mask("O"))
    assert g is not None
    e = hf.BankEntry(glyph=g, rel_h=0.9, rel_y0=0.0, rel_w=0.7)
    calls = {"n": 0}
    real = hf._glyph_box_alpha

    def counting(glyph, size):
        calls["n"] += 1
        return real(glyph, size)

    monkeypatch.setattr(hf, "_glyph_box_alpha", counting)
    first = e.self_render_iou()
    second = e.self_render_iou()
    assert first == second
    assert calls["n"] == 1
    assert hf._self_render_iou(e) == first
    assert calls["n"] == 1


def test_glyph_bank_face_cache_lru_and_eviction():
    bank = hf.GlyphBank()
    for index in range(hf._BANK_FACE_CACHE_MAX + 2):
        bank.put_cached_face(("key", index), object())
    assert bank.get_cached_face(("key", 0)) is None
    assert bank.get_cached_face(("key", 1)) is None
    assert bank.get_cached_face(("key", hf._BANK_FACE_CACHE_MAX + 1)) is not None

    lru = hf.GlyphBank()
    for index in range(hf._BANK_FACE_CACHE_MAX):
        lru.put_cached_face(index, object())
    assert lru.get_cached_face(0) is not None
    lru.put_cached_face("new", object())
    assert lru.get_cached_face(1) is None
    assert lru.get_cached_face(0) is not None


def test_glyph_bank_set_meta_roundtrip():
    bank = hf.GlyphBank()
    bank.set_meta({"scope": "page", "words": 2})
    assert bank.meta == {"scope": "page", "words": 2}
    built = hf.build_page_bank(np.zeros((12, 12, 3), np.uint8), [])
    assert built.meta["scope"] == "page"


def test_harvest_glyph_source_mask_none_and_empty():
    missing = hf.HarvestGlyph(h=4, w=4, strokes=[], ink_area=0, mask=None)
    assert missing.source_mask() is None
    empty = hf.HarvestGlyph(h=4, w=4, strokes=[], ink_area=0, mask=np.zeros((4, 4), np.uint8))
    assert empty.source_mask() is None
    mask = np.zeros((4, 4), np.uint8)
    mask[1, 1] = 1
    present = hf.HarvestGlyph(h=4, w=4, strokes=[], ink_area=1, mask=mask)
    assert present.source_mask() is mask
    entry = hf.BankEntry(glyph=present, rel_h=0.5, rel_y0=0.0, rel_w=0.5)
    assert entry.norm_mask() is entry.norm_mask()
    maskless_entry = hf.BankEntry(glyph=empty, rel_h=0.5, rel_y0=0.0, rel_w=0.5)
    assert maskless_entry.norm_mask() is None


# ---------------------------------------------------------------------------
# Dig-5 bank admission guards (calibrated on WHA stress-4 banks, 11,320
# glyphs; synthetic BOOM classes from night5 sfx-harvest.md)
# ---------------------------------------------------------------------------

def _boom_canvas(bg=255):
    return np.full((180, 520, 3), bg, np.uint8)


def _boom_text(img, word, thick, color, spacing=None, font=cv2.FONT_HERSHEY_SIMPLEX):
    if spacing is None:
        cv2.putText(img, word, (40, 120), font, 2.2, color, thick, cv2.LINE_AA)
        return img
    x = 40
    for ch in word:
        cv2.putText(img, ch, (x, 120), font, 2.2, color, thick, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(ch, font, 2.2, thick)
        x += tw + spacing
    return img


def _boom_bank(img, **obj_extra):
    obj = {"source_read": "BOOM", "vision_kind": "speech",
           "region": {"x1": 10, "y1": 10, "x2": 510, "y2": 170}}
    obj.update(obj_extra)
    return hf.build_page_bank(img, [obj])


def test_admission_plain_and_glow_white_still_enter_bank():
    plain = _boom_bank(_boom_text(_boom_canvas(), "BOOM", 6, (0, 0, 0)))
    assert plain.instance_count() == 4
    assert sorted(plain.entries) == ["B", "M", "O"]
    # Entries carry provenance tags for future style coherence work.
    assert all(e.source_kind == "speech" for v in plain.entries.values() for e in v)

    im = _boom_canvas(bg=0)
    halo = _boom_text(_boom_canvas(bg=0), "BOOM", 10, (180, 180, 180))
    halo = cv2.GaussianBlur(halo, (0, 0), 6)
    im = cv2.add(im, halo)
    _boom_text(im, "BOOM", 6, (255, 255, 255))
    glow = _boom_bank(im)
    assert glow.instance_count() == 4, "healthy glow-white must not be banned"


def test_admission_rejects_glow_dark_fragmented_word():
    im = _boom_canvas(bg=120)
    halo = _boom_text(_boom_canvas(bg=0), "BOOM", 12, (255, 255, 255))
    halo = cv2.GaussianBlur(halo, (0, 0), 5)
    im = cv2.add(im, (halo * 0.5).astype(np.uint8))
    _boom_text(im, "BOOM", 6, (0, 0, 0))
    bank = _boom_bank(im)
    assert bank.instance_count() == 0


def test_admission_rejects_connected_forced_split_word():
    im = _boom_text(_boom_canvas(), "Boom", 5, (0, 0, 0), spacing=-14,
                    font=cv2.FONT_HERSHEY_SCRIPT_SIMPLEX)
    bank = _boom_bank(im)
    assert bank.instance_count() == 0


def test_admission_rejects_outlined_on_gray_and_hollow_m():
    im = _boom_canvas(bg=160)
    _boom_text(im, "BOOM", 14, (0, 0, 0))
    _boom_text(im, "BOOM", 6, (255, 255, 255))
    bank = _boom_bank(im)
    # B (component dominance) and both O rings (stroke density 3.4-4.7/wh)
    # are rejected. The gray M (1.73 strokes/wh) overlaps healthy glow-white
    # O (1.96), so no calibrated threshold separates it without banning
    # glow; profile stroke_color (test below) is the production catch.
    assert "B" not in bank.entries and "O" not in bank.entries
    assert bank.instance_count() <= 1

    im = _boom_canvas()
    _boom_text(im, "BOOM", 14, (0, 0, 0))
    _boom_text(im, "BOOM", 5, (255, 255, 255))
    bank = _boom_bank(im)
    # Stroke-density guard removes the merged-ring M (176 strokes / 63px);
    # ring-fragment B/O remain a documented residual without profile data.
    assert "M" not in bank.entries
    assert bank.instance_count() < 4


def test_admission_rejects_profile_stroke_objects():
    im = _boom_text(_boom_canvas(), "BOOM", 6, (0, 0, 0))
    bank = _boom_bank(im, ocr_color_profile={"stroke_color": [0, 0, 0]})
    assert bank.instance_count() == 0


def test_admission_vertical_stack_fails_safe():
    im = np.full((520, 200, 3), 255, np.uint8)
    for i, ch in enumerate("BOOM"):
        cv2.putText(im, ch, (60, 110 + i * 110), cv2.FONT_HERSHEY_SIMPLEX,
                    2.2, (0, 0, 0), 6, cv2.LINE_AA)
    obj = {"source_read": "BOOM", "vision_kind": "sfx",
           "region": {"x1": 10, "y1": 10, "x2": 190, "y2": 510}}
    assert hf.build_page_bank(im, [obj]).instance_count() == 0
