"""Reader-First 2-pass chapter translation engine.

Pass 1 (Visual Reading):
  - Session mode (default): sends up to 3 annotated page images per turn in
    reading order and keeps the JSON transcript across turns.
  - Stateless mode (MANGA_READER_FIRST_SESSION=0): packs 4 annotated pages
    per sheet (2x2 grid for manga, 1x4 strip for webtoon).
  - Red numbered `[#seq]` boxes mark text; the model reads `src`, `spk`, `to`,
    and `kind` (`speech | thought | shout | narration | ui | title | sfx | skip`).
  - Runs 1 bounded crop-sheet rescue for any missed `[#seq]` IDs.

Pass 2 (Chapter-Level Translation):
  - Sends the chapter script in chunks of 30 items with character/xưng hô
    context and `char_budget` constraints.
  - Returns the standard `WaterfallResult` contract consumed by `chapter_flow.py`.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
import copy
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from app.ai_mode.checkpoint import state_fingerprint
from app.api_proxy import ImageLimitExceeded
from app.logging_config import logger
from app.translation.genre_menus import GENRE_DESCRIPTIONS, parse_genre
from app.translation.lane_routing import TEXT, VISION
from app.translation.token_budget import ContextOverflow, OutputTruncated
from app.translation.prompts import NON_STORY_SKIP_TAXONOMY, UNTRUSTED_DATA_RULE, compact_translation_menu, shared_rulebook
from app.translation.prompt_cache import (
    extract_cache_counts,
    prompt_cache_report_from_stage_usages,
)
from app.translation.translation_cache import (
    chunk_context_key,
    context_digest as _semantic_context_digest,
    get_translation_cache,
    translation_cache_key,
)
from app.translation.waterfall_session import (
    _WATERMARK_RE,
    VALID_L1_KINDS,
    WATERFALL_CHECKPOINT_VERSION,
    WaterfallItem,
    WaterfallResult,
    WaterfallSessionClient,
    compute_base_content_fingerprint,
    compute_waterfall_fingerprint,
    route_content_fingerprint,
    setting_drift_acceptable,
    effective_char_budget,
    is_state_fresh,
    is_placeholder_translation,
    is_verbatim_non_translatable,
    normalize_speaker_pair,
    page_image_digest,
)

PAGES_PER_SHEET = 4
# Env-tunable: weaker/free models (Qwen4 FPT, verified 2026-12-26) echo
# the script instead of translating at 30 lines/chunk; 10 works.
PASS2_CHUNK_SIZE = max(1, int(os.getenv("MANGA_PASS2_CHUNK_SIZE", "30") or 30))
SESSION_PAGES_PER_TURN = 3
# Generous cap: covers 120-slice chapters without sliding-window prefix churn,
# while bounding context length on 200+ slice mega-chapters.
SESSION_MAX_ARCHIVED_TURNS = 40
# Pass1 history is carried in epoch blocks, not whole-chapter: prompt
# tokens grow O(T^2) when every archived transcript turn is resent
# (Grand Duke ch2-4: 255-299k prompt/chapter, history almost fully
# cache-hit but still prefilled).  Within an epoch the prefix stays
# append-only so KV-cache hits; at an epoch boundary history resets to
# the last seed turns plus a compact cast registry, so label continuity
# survives without resending the whole transcript.  A sliding window
# was rejected: it breaks the cached prefix every turn and raises
# uncached tokens (measured ~3.7k/turn, image-dominated, Grand Duke).
SESSION_EPOCH_TURNS = 12
SESSION_EPOCH_SEED_TURNS = 2
SESSION_MODE_ENV = "MANGA_READER_FIRST_SESSION"
RESCUE_STRIP_MAX_H = 8192  # bug6: cap rescue strip height (provider-safe)


def checkpoint_discard_reason(
    checkpoint_state: Any,
    *,
    state_fresh: bool,
    pass1_ok: bool,
    full_fp_match: bool,
    pass2_route_ok: bool,
    base_ok: bool,
    setting_ok: bool,
) -> dict[str, Any] | None:
    """Why saved Pass 1 rows are about to be thrown away, or None if kept.

    Discarding pass1_by_seq forces a full re-read (re-prefill) of the
    chapter, so it must never happen silently: the caller logs this dict
    at warning level with every fingerprint flag that decided it.
    """
    saved = (
        checkpoint_state.get("pass1_by_seq")
        if isinstance(checkpoint_state, dict) else None
    )
    rows = len(saved) if isinstance(saved, dict) else 0
    # Same content (base fingerprint matches) keeps rows even when only
    # the vision lane changed: mid-job fallback already accepts
    # mixed-model rows without re-reading earlier turns, so a lane swap
    # at a resume boundary must not force a full chapter re-read
    # (Grand Duke ch1 replay: provider store change discarded 39 turns).
    if rows == 0 or (state_fresh and (pass1_ok or base_ok)):
        return None
    return {
        "pass1_rows_discarded": rows,
        "state_fresh": bool(state_fresh),
        "pass1_ok": bool(pass1_ok),
        "full_fp_match": bool(full_fp_match),
        "pass2_route_ok": bool(pass2_route_ok),
        "base_ok": bool(base_ok),
        "setting_ok": bool(setting_ok),
        "completed": bool(
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("completed")
        ),
        "version_ok": bool(
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
        ),
    }


def _pass1_history_window(
    archived_turns: list[dict[str, Any]], turn_idx: int,
) -> list[dict[str, Any]]:
    """Archived turns to carry into Pass1 turn ``turn_idx`` (1-based).

    Epoch blocks of SESSION_EPOCH_TURNS: inside an epoch, carry the
    seed pair from the previous epoch plus this epoch's turns so far;
    older transcript is dropped (cast labels ride the registry line
    injected at the epoch's first turn).
    """
    epoch_start = ((turn_idx - 1) // SESSION_EPOCH_TURNS) * SESSION_EPOCH_TURNS + 1
    seed = [
        rec for rec in archived_turns
        if isinstance(rec.get("turn"), int)
        and epoch_start - SESSION_EPOCH_SEED_TURNS <= rec["turn"] < epoch_start
    ]
    current = [
        rec for rec in archived_turns
        if isinstance(rec.get("turn"), int) and epoch_start <= rec["turn"] < turn_idx
    ]
    # Legacy records without a turn number: keep only inside first epoch.
    if epoch_start == 1 and not current:
        current = [rec for rec in archived_turns if not isinstance(rec.get("turn"), int)]
    return seed + current


def _cast_registry_line(pass1_by_seq: dict[int, dict[str, Any]]) -> str:
    """Compact stable-label registry from rows read so far.

    Injected once at each Pass1 epoch boundary so speaker labels stay
    stable across the history reset without resending the transcript.
    """
    labels: list[str] = []
    seen: set[str] = set()
    for seq in sorted(pass1_by_seq):
        row = pass1_by_seq.get(seq) or {}
        for key in ("spk", "to"):
            label = str(row.get(key) or "").strip()
            if label and label not in {"Reader", "All", "?"} and label not in seen:
                seen.add(label)
                labels.append(label)
    if not labels:
        return ""
    return (
        "Cast labels established so far (reuse exactly, one label per "
        f"character): {', '.join(labels[:80])}."
    )


def _encode_png_b64(img: np.ndarray) -> str:
    """Lossless Pass-1 image at original pixels.

    Pass 1 reads the source text; downscaling/JPEG here destroyed small
    lettering before the model ever saw it. Provider image limits are
    handled reactively in api_proxy (split batch / shrink to the limit
    the provider reports), never by pre-compressing every page.
    """
    ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
    if not ok:
        raise RuntimeError("Failed to encode Reader-First Pass-1 PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _draw_annotated_tile(
    im: np.ndarray,
    page_items: list[WaterfallItem],
    page_num: int,
) -> np.ndarray:
    h, w = im.shape[:2]
    tile = im.copy()
    if tile.ndim == 2:
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    elif tile.shape[2] == 4:
        tile = cv2.cvtColor(tile, cv2.COLOR_BGRA2BGR)
    # Header strip is added above the page so it never covers lettering;
    # box coordinates shift by the strip height.
    header_h = 30
    canvas = np.full((h + header_h, w, 3), 20, dtype=np.uint8)
    canvas[header_h:, :] = tile
    tile = canvas
    tw, th = w, h + header_h
    cv2.putText(tile, f"P{page_num}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for it in page_items:
        r = it.region
        x1 = max(0, min(tw - 1, int(round(r["x1"]))))
        y1 = max(0, min(th - 1, int(round(r["y1"])) + header_h))
        x2 = max(x1 + 2, min(tw, int(round(r["x2"]))))
        y2 = max(y1 + 2, min(th, int(round(r["y2"])) + header_h))
        cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 0, 235), 2)
        label = str(it.seq)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        by2 = max(lh + 6, y1)
        by1 = max(0, by2 - lh - 6)
        bx2 = min(tw, x1 + lw + 8)
        cv2.rectangle(tile, (x1, by1), (bx2, by2), (0, 0, 220), -1)
        cv2.putText(tile, label, (x1 + 4, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def _compose_sheet(tiles: list[np.ndarray], *, rtl: bool, z_layout: bool = False) -> np.ndarray:
    """Compose annotated tiles into one sheet image.

    Manga (rtl=True): 2x2 grid. Default [1|0] / [3|2] puts page 0 top-right
    (mirrored-Z story order). z_layout=True gives [0|1] / [2|3] so a
    left-to-right Z scan follows story order; within-page manga order is
    unchanged and stated in the Pass-1 prompt. Webtoon: 1xN strip.
    """
    if len(tiles) == 1:
        return tiles[0]
    pad = 8
    if rtl and len(tiles) >= 2:
        row_w = max(t.shape[1] for t in tiles)
        rows = []
        for pair in (tiles[:2], tiles[2:4]):
            if not pair:
                continue
            rh = max(t.shape[0] for t in pair)
            canvas_row = np.full((rh, row_w * 2 + pad, 3), 24, dtype=np.uint8)
            if z_layout:
                ordered = [pair[0], pair[1]] if len(pair) == 2 else [pair[0], None]
            else:
                ordered = [pair[1], pair[0]] if len(pair) == 2 else [None, pair[0]]
            for slot, tile in enumerate(ordered):
                if tile is None:
                    continue
                x_off = slot * (row_w + pad)
                canvas_row[: tile.shape[0], x_off : x_off + tile.shape[1]] = tile
            rows.append(canvas_row)
        if len(rows) == 1:
            return rows[0]
        total_h = rows[0].shape[0] + pad + rows[1].shape[0]
        out = np.full((total_h, rows[0].shape[1], 3), 24, dtype=np.uint8)
        out[: rows[0].shape[0], :] = rows[0]
        out[rows[0].shape[0] + pad :, :] = rows[1]
        return out

    # Horizontal 1xN strip for webtoon slices (left-to-right)
    max_h = max(t.shape[0] for t in tiles)
    total_w = sum(t.shape[1] for t in tiles) + pad * (len(tiles) - 1)
    out = np.full((max_h, total_w, 3), 24, dtype=np.uint8)
    x_off = 0
    for tile in tiles:
        out[: tile.shape[0], x_off : x_off + tile.shape[1]] = tile
        x_off += tile.shape[1] + pad
    return out


def _normalize_kind(raw_kind: Any) -> str:
    k = str(raw_kind or "speech").strip().lower()
    if k in VALID_L1_KINDS:
        return k
    if k in ("dialogue", "bubble"):
        return "speech"
    if k in ("system", "status"):
        return "ui"
    if k in ("credit", "credits", "watermark", "ad", "promo", "noise"):
        return "skip"
    return "speech"


def _parse_translations(res: dict[str, Any]) -> dict[int, str]:
    """Parse Pass-2 translations tolerantly (same shapes L4 accepts).

    The shared rulebook names the field `translated_text`, and models
    also emit `lines`/`items` containers and `#id` keys; dropping those
    shapes silently turned valid output into empty speeches. Placeholder
    values are dropped here (the renderer hides them, which would blank
    an already-cleaned bubble with no blocker).
    """
    raw = None
    for key in ("translations", "lines", "items"):
        if isinstance(res.get(key), (list, dict)) and res[key]:
            raw = res[key]
            break
    if raw is None and isinstance(res.get("menu"), list):
        # Some models nest translations inside menu entries (Qwen4 FPT,
        # verified live 2026-12-26); accept that shape instead of
        # silently dropping valid output.
        nested: list = []
        for entry in res["menu"]:
            if isinstance(entry, dict) and isinstance(entry.get("translations"), list):
                nested.extend(entry["translations"])
        if nested:
            raw = nested
    out: dict[int, str] = {}

    def _tid(value: Any) -> int | None:
        try:
            return int(str(value).strip().lstrip("#"))
        except (TypeError, ValueError):
            return None

    def _txt(value: Any) -> str:
        text = re.sub(r"\[code\s*1\]", "", str(value or ""), flags=re.I).strip()
        return "" if not text or is_placeholder_translation(text) else text

    if isinstance(raw, list):
        for tr in raw:
            if isinstance(tr, dict) and "id" in tr:
                tid = _tid(tr["id"])
                txt = _txt(tr.get("text") or tr.get("vi") or tr.get("translation")
                           or tr.get("translated_text") or "")
                if tid is not None and txt:
                    out[tid] = txt
    elif isinstance(raw, dict):
        for k, v in raw.items():
            tid = _tid(k)
            txt = _txt(v.get("text") or v.get("translated_text") if isinstance(v, dict) else v)
            if tid is not None and txt:
                out[tid] = txt
    return out


def _strip_diacritics(text: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFD", str(text or ""))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")


def enforce_glossary_diacritics(text: str, source: str, glossary: dict[str, str] | None) -> str:
    """Restore exact glossary spelling when the model drops diacritics.

    Asura ch1 p22: memory/glossary says Shaolin = Thiếu Lâm, the model
    returned THIÊU LÂM (missing grave) and nothing downstream checked
    the glossary deterministically. Only fires when the source term is
    present in the source line and a diacritic-stripped variant of the
    target appears in the translation; case shape is preserved.
    """
    out = str(text or "")
    if not out or not glossary:
        return out
    src_low = str(source or "").lower()
    for term, target in glossary.items():
        term_s, target_s = str(term or "").strip(), str(target or "").strip()
        if not term_s or not target_s or term_s.lower() not in src_low:
            continue
        stripped = _strip_diacritics(target_s)
        if stripped.lower() == target_s.lower():
            continue
        # Match word-by-word on diacritic-stripped forms: THIÊU keeps
        # the circumflex but loses the grave, so a literal stripped
        # pattern ("Thieu") never matches it.
        target_words = target_s.split()
        tokens = re.split(r"(\s+)", out)
        word_idx = [i for i, tok in enumerate(tokens) if tok and not tok.isspace()]
        for start in range(len(word_idx) - len(target_words) + 1):
            idxs = word_idx[start:start + len(target_words)]
            found_words = [tokens[i] for i in idxs]
            if [_strip_diacritics(w).lower() for w in found_words] != [
                    _strip_diacritics(w).lower() for w in target_words]:
                continue
            if found_words == target_words:
                continue
            for pos, i in enumerate(idxs):
                found, want = found_words[pos], target_words[pos]
                if found.isupper():
                    tokens[i] = want.upper()
                elif found[:1].isupper():
                    tokens[i] = want[:1].upper() + want[1:]
                else:
                    tokens[i] = want
        out = "".join(tokens)
    return out


def _translation_needs_repair(
    text: str,
    source: str,
    target_lang: str = "vi",
    allowed_terms: set[str] | frozenset[str] | None = None,
) -> bool:
    """Leak/truncation guard Reader-First lacked (waterfall has L5 QA).

    Asura ch4 p60: source 27 words, translation 10 words mixing
    untranslated English; ch2 p102 similar. Either signal triggers
    one bounded repair retry instead of silently rendering the leak.
    """
    value, src = str(text or "").strip(), str(source or "").strip()
    if not value or not src:
        return False
    from app.translation.vision import is_untranslated_leak

    if is_untranslated_leak(value, src, target_lang=target_lang, allowed_terms=allowed_terms):
        return True
    src_words = re.findall(r"[^\W_]+", src, flags=re.UNICODE)
    out_words = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
    return len(src_words) >= 12 and len(out_words) < 0.45 * len(src_words)


def _script_line_hash(line: dict[str, Any]) -> str:
    """Hash of everything a Pass 2 translation depends on for one line."""
    return state_fingerprint({
        "id": line.get("id"),
        "src": line.get("src") or "",
        "kind": line.get("kind") or "",
        "spk": line.get("spk") or "",
        "to": line.get("to") or "",
        "max_chars": line.get("max_chars"),
    })


class ReaderFirstClient(WaterfallSessionClient):
    """Reader-First 2-pass client compatible with `WaterfallSessionClient.run_chapter`."""

    def __init__(
        self,
        *args,
        reading_order: str = "rtl_ttb",
        sheet_layout: str = "rtl",
        session_mode: bool | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.reading_order = str(reading_order or "rtl_ttb").strip().lower()
        # Manga sheet layout: "rtl" = mirrored-Z grid (page 0 top-right);
        # "z" = LTR Z grid (page 0 top-left). Webtoon strips ignore this.
        self.sheet_layout = "z" if str(sheet_layout or "rtl").strip().lower() == "z" else "rtl"
        if session_mode is None:
            env_flag = os.getenv(SESSION_MODE_ENV, "").strip().lower()
            self.session_mode = env_flag not in {"0", "false", "no", "off"}
        else:
            self.session_mode = bool(session_mode)
        self._session_image_cap: int | None = None

    def _reading_guidance(self, *, session: bool = False) -> str:
        """Stable Pass-1 reading-order block (cache-friendly prefix).

        Wording reviewed by DS1214 (2026-12-20): APPROVE-WITH-EDITS; the
        edits are applied here (off-panel speakers, double-lobe continuity,
        narration vs thought, whispers, name-reveal discipline, and the
        sheet-LTR/page-RTL separation line for the Z layout).
        """
        if self.reading_order == "rtl_ttb":
            if session:
                sheet_line = (
                    f"This message holds up to {SESSION_PAGES_PER_TURN} separate manga page images "
                    "in reading order: the first image is the earliest page, then the next, then the last.\n"
                    "IMPORTANT: each image is one complete page; read them in the order attached. "
                    "Inside each page, panels and bubbles remain right-to-left Japanese manga order; "
                    "never read panels or bubbles left-to-right.\n"
                )
            elif self.sheet_layout == "z":
                sheet_line = (
                    "This sheet holds 4 manga pages in LTR Z order: top-left page first, "
                    "then top-right, then bottom-left, then bottom-right.\n"
                    "IMPORTANT: the left-to-right rule applies only to the order of the four pages. "
                    "Inside each page, panels and bubbles remain right-to-left Japanese manga order; "
                    "never read panels or bubbles left-to-right to match the page order.\n"
                )
            else:
                sheet_line = (
                    "This sheet holds 4 manga pages in mirrored-Z order: top-right page first, "
                    "then top-left, then bottom-right, then bottom-left.\n"
                )
            return (
                "Read every red numbered box in story order. "
                + sheet_line
                + "Page badges (P<n>) and red box numbers increase in story order; use them to confirm your reading order.\n"
                "How to read manga:\n"
                "- Within a page, read panels right-to-left and top-to-bottom: finish a panel row before dropping to the next. For irregular layouts (panels spanning rows, insets, diagonal gutters), follow the gutters: read a spanning panel where it starts and an inset in its placement order.\n"
                "- Within a panel, read bubbles top-to-bottom and right-to-left: vertically stacked = top first; side-by-side = right first. Tails and question/reply flow override geometry.\n"
                "- Follow each speech balloon's tail to its owner's mouth/face. A tail pointing outside the panel, or a phone/radio/crowd/off-panel voice, is an unseen speaker: use a stable source label (e.g. 'Voice outside', 'Crowd') and never give it to the nearest visible head; set `to` to the visible addressee if any. For a tail-less speech balloon, prefer the character whose mouth is open or who is looking at it, else the nearest/centered head.\n"
                "- Scalloped cloud bubbles are `thought` of the character pointed to by a small-circle trail, or of the panel's centered character if there is none; a trail of small circles works like a tail. Spiky/jagged balloons are `shout`. Only rectangular caption boxes set apart from the art (printed narration style, no balloon outline) are `narration`, with no character `spk` or dialogue `to`; an oval/round balloon is never narration, even when its tail is hard to see at sheet scale — classify tail-less balloons as speech/thought by their content and speaker. Smooth tail-less text near a mouth is speech; internal monologue is `thought`, spoken self-talk is `speech`.\n"
                "- In-panel dialogue is never `skip`: `skip` is only for non-story printed matter (credits, ads, watermarks, promo text), never for a character's words inside the story.\n"
                "- Drawn sound-effect lettering is `sfx` with no `spk`/`to`, whether on the art or inside a bubble/shape, unless clearly a character's vocalized word. Small handwritten asides and whispers that are spoken words are `speech`/`thought`, not `sfx`; attribute whispers like speech, with the whispered-to listener as `to`.\n"
                "- Read in story order: a reply follows its question, but do not force alternation when speakers overlap, interject, or shout together. Set `spk`/`to` from who addresses whom, not box number alone; in a group, a reply may address someone other than the last speaker. One speech split across two boxes (double-lobe bubble or continued text) has the same `spk` and `to` in both; never turn the second lobe into another speaker's reply.\n"
                "- Keep one label per character across the whole sheet. Use a character's exact name only when this sheet explicitly reveals it (dialogue, caption, nameplate) and the match to a visible character is unambiguous; then reuse that exact spelling for that character's earlier and later boxes on this sheet. Never invent names, use outside knowledge, or label a character from a mention of someone absent. Until named, use one stable descriptive label (e.g. 'Disciple', 'Mage') and never switch. Never infer gender from long hair, ponytails, topknots, or back views (men commonly wear long hair in murim/cultivation/historical comics); use a gender-neutral label (e.g. 'Long-haired disciple', 'Student') unless clear facial/body cues or text ('he'/'she', 'brother'/'sister', titles) confirm gender.\n"
                "- Vertical CJK text reads in columns right-to-left, characters top-to-bottom; horizontal English/Latin text reads left-to-right, top-to-bottom. Furigana/ruby is a reading aid, not separate dialogue: transcribe the base text once.\n"
            )
        if session:
            return (
                "Read every red numbered box in story order. "
                f"This message holds up to {SESSION_PAGES_PER_TURN} separate webtoon slice images "
                "in reading order: the first image is earliest, then the next, then the last.\n"
                "Page badges (P<n>) and red box numbers increase in story order.\n"
                "- Within a slice, read panels and bubbles top-to-bottom.\n"
                "- Follow each bubble's tail to the speaker; a reply follows its question, so set `spk`/`to` by who answers whom.\n"
                "- Keep one label per character: once the story reveals a name, use it in every box; before that use one stable descriptive label (e.g. 'Disciple', 'Mage') and never switch labels for the same person. Never assume long hair, ponytails, topknots, or back views mean female (common for male characters in murim/cultivation/historical comics); use a gender-neutral label unless face/build or text ('he'/'she', 'brother'/'sister', titles) confirms gender.\n"
                "- Small handwritten asides that are spoken words are `speech` or `thought`, not `sfx`.\n"
            )
        return (
            "Read every red numbered box in top-to-bottom / left-to-right webtoon order. "
            "The strip reads left to right in story order; page badges (P<n>) and red box numbers increase in story order.\n"
            "- Within a slice, read panels and bubbles top-to-bottom.\n"
            "- Follow each bubble's tail to the speaker; a reply follows its question, so set `spk`/`to` by who answers whom.\n"
            "- Keep one label per character: once the story reveals a name, use it in every box; before that use one stable descriptive label (e.g. 'Disciple', 'Mage') and never switch labels for the same person. Never assume long hair, ponytails, topknots, or back views mean female (common for male characters in murim/cultivation/historical comics); use a gender-neutral label unless face/build or text ('he'/'she', 'brother'/'sister', titles) confirms gender.\n"
            "- Small handwritten asides that are spoken words are `speech` or `thought`, not `sfx`.\n"
        )

    @staticmethod
    def _extract_cache_counts(usage: dict[str, Any]) -> tuple[int, int]:
        return extract_cache_counts(usage)

    def _save_state(self, state: dict[str, Any]) -> None:
        # Keep the checkpoint's route record current so a crash after a
        # mid-job swap resumes with truthful provenance.
        try:
            state["routes"] = self.lane_router.snapshot()
        except Exception:
            pass
        super()._save_state(state)

    @staticmethod
    def _reasoning_effort_for_stage(stage: str) -> str:
        """Resolve Reader-First reasoning effort without hardcoding unbounded 'high'.

        Pass 1 (`l1_read`, reading 3 annotated pages per turn) defaults to
        ``medium`` because transcription/speaker/kind errors propagate across
        the entire chapter; ``scan`` and ``l4_translate`` stay at ``low``.
        """
        valid = {"none", "minimal", "low", "medium", "high"}
        if stage == "l1_read":
            env_l1 = os.getenv("MANGA_READER_FIRST_L1_REASONING_EFFORT", "").strip().lower()
            if env_l1 in valid:
                return env_l1
        env_rf = os.getenv("MANGA_READER_FIRST_REASONING_EFFORT", "").strip().lower()
        if env_rf in valid:
            return env_rf
        env_global = os.getenv("MANGA_TRANSLATION_REASONING_EFFORT", "").strip().lower()
        if env_global in valid:
            return env_global
        return "medium" if stage == "l1_read" else "low"

    def _build_pass1_system_prompt(self, *, session: bool = False) -> str:
        session_note = (
            "You are reading this chapter in one continuous session. Earlier turn images are "
            "archived after you finish reading them, keeping your JSON transcript in context. "
            "Reuse ONE stable label per character across ALL turns and reuse exact names once revealed.\n"
            if session
            else ""
        )
        return (
            session_note
            + self._reading_guidance(session=session)
            + "Act as a comic reader:\n"
            "- `src`: exact verbatim source text inside the box (merge soft line wraps with spaces; keep real line breaks with \\n only for UI/titles).\n"
            "- `spk`: speaker name or clear label (e.g. 'Narrator', 'System', or character name/role) from the art.\n"
            "- `to`: listener name/label (or 'Reader' / 'All' / '?').\n"
            "- `kind`: one of speech | thought | shout | narration | ui | title | sfx | skip.\n"
            "Rules:\n"
            "- `title`: chapter title / subtitle cards (preserve original art, do not translate).\n"
            "- `sfx`: standalone sound effects drawn on art (translated and re-lettered like dialogue). Spoken cries inside speech/shout bubbles are `speech` or `shout`, NOT `sfx`.\n"
            f"- `skip`: {NON_STORY_SKIP_TAXONOMY}.\n"
            "- If the image has clean-up errors (leftover text/ghosting) or is blurry/hard to read, still read everything, then add a line [code 1] at the very end after the JSON object, never inside item text.\n"
            'Return ONLY JSON: {"items": [{"id": 1, "src": "...", "kind": "speech", "spk": "...", "to": "..."}]}'
        )

    def _build_pass2_system_prompt(self, *, session: bool = False) -> str:
        note = (
            " Earlier turns are your archived source-reading transcript for this chapter; "
            "use them as reference only."
            if session
            else ""
        )
        return (
            f"You are an expert {self.target_lang_name} comic/manga translator. "
            "Follow the JSON output schema in the user message exactly." + note
        )

    def _pass2_prompt_skeleton(self) -> str:
        return (
            f"You are an expert {self.target_lang_name} comic/manga translator.\n"
            "1. Set `setting` accurately and lock natural character pronouns/registers (`characters` and `address_matrix` as 'Speaker -> Listener': 'self/other') across the chapter (modern/comedy settings use tôi/cậu/anh/gã/tên kia, never archaic ta/ngươi unless historical/fantasy/villain monologue fits).\n"
            "2. Translate EVERY item in `script` into natural, concise "
            f"{self.target_lang_name} matching `spk`, `to`, `kind`, and staying <= `max_chars`.\n"
            "3. Keep `ui`/`system` impersonal (never use first-person 'tôi/mình/ta'). For ambiguous/neutral speaker or listener labels (or without explicit female evidence), use gender-neutral address ('ngươi'/'kẻ đó' in murim) — never assume 'cô'/'chị'/'nàng'.\n"
            "4. Translate EVERY id given and never return an empty value.\n"
            "5. When an item includes an `ocr` field, cross-check `src` against `ocr` (especially numbers, proper nouns, and unclear words) and translate the most accurate reading.\n"
        )

    @staticmethod
    def _pass2_output_schema() -> str:
        return (
            'Return ONLY JSON with TOP-LEVEL "translations" first: '
            '{"translations": [{"id": 1, "text": "Bản dịch tiếng Việt của dòng 1"}], '
            '"setting": "Modern city, superhero manga", '
            '"characters": {"Saitama": "bald hero"}, '
            '"address_matrix": {"Saitama -> Genos": "tôi/cậu"}, '
            '"glossary": {"hero": "anh hùng"}}\n'
            'One translations entry for EVERY script id, at top level, '
            'never nested inside menu. Replace every example value with '
            'the real chapter content; never copy the example text or '
            'emit "..." placeholders.\n\n'
        )

    @staticmethod
    def _detector_hints_suffix(batch_items: list[WaterfallItem]) -> str:
        hint_parts: list[str] = []
        for it in batch_items:
            c = str(getattr(it, "container_hint", "") or "").strip().lower()
            if c in ("bubble", "spiky"):
                hint_parts.append(f"{it.seq}:{c}")
            elif getattr(it, "verified_balloon", False):
                hint_parts.append(f"{it.seq}:bubble")
        return f" Detector container hints: {', '.join(hint_parts)}." if hint_parts else ""

    @staticmethod
    def _merge_usages(usages: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}

        def _add(target: dict[str, Any], src: dict[str, Any]) -> None:
            for key, value in src.items():
                if isinstance(value, bool):
                    target[key] = value
                elif isinstance(value, (int, float)):
                    target[key] = target.get(key, 0) + value
                elif isinstance(value, dict):
                    sub = target.get(key)
                    if not isinstance(sub, dict):
                        sub = {}
                        target[key] = sub
                    _add(sub, value)
                elif key not in target:
                    target[key] = value

        for usage in usages:
            if isinstance(usage, dict):
                _add(merged, usage)
        return merged

    def _read_session_turn(
        self,
        page_units: list[tuple[str, list[WaterfallItem]]],
        *,
        turn_idx: int,
        total_turns: int,
        session_history: list[dict[str, Any]],
        cast_registry: str = "",
    ) -> tuple[list[dict[str, Any]], str, str, dict[str, Any], dict[str, Any] | None]:
        """Read one 3-page batch, splitting the turn when the provider caps images."""
        self._check_cancel()

        def _call_units(
            units: list[tuple[str, list[WaterfallItem]]],
            history: list[dict[str, Any]],
        ) -> tuple[list[dict[str, Any]], str, str, dict[str, Any], dict[str, Any] | None]:
            batch_items = [it for _b64, items_ in units for it in items_]
            ids = [it.seq for it in batch_items]
            user_text = (
                f"Reading turn {turn_idx}/{total_turns}. Expected box IDs: {ids}."
                + self._detector_hints_suffix(batch_items)
                + (f" {cast_registry}" if cast_registry else "")
            )
            content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for b64, _items in units:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
            messages = [*history, {"role": "user", "content": content}]
            data, raw_text, usage, _ = self._call_chat_json(
                messages,
                reasoning_effort=self._reasoning_effort_for_stage("l1_read"),
                max_tokens=256000,
                reasoning_max_tokens=None,
                stage_tag="l1_read",
            )
            raw_items = data.get("items") if isinstance(data, dict) else None
            if not isinstance(raw_items, list):
                raw_items = []
            # Archive canonical JSON only: raw prose / [code 1] in the
            # transcript is resent every later turn and poisons context.
            assistant_text = json.dumps({"items": raw_items}, ensure_ascii=False)
            return raw_items, user_text, assistant_text, usage, self._last_route_info()

        known_cap = getattr(self, "_session_image_cap", None)
        cap: int | None = None
        if isinstance(known_cap, int) and 1 <= known_cap < len(page_units):
            cap = known_cap
        else:
            try:
                return _call_units(page_units, session_history)
            except ImageLimitExceeded as exc:
                if len(page_units) <= 1:
                    raise
                cap = int(exc.limit) if isinstance(exc.limit, int) and exc.limit >= 1 else max(1, len(page_units) // 2)
                if cap >= len(page_units):
                    raise
                self._session_image_cap = cap
        # Provider image cap below the page count: read each sub-batch in
        # the same turn and merge it into one transcript entry.
        all_rows: list[dict[str, Any]] = []
        usages: list[dict[str, Any]] = []
        local_history = list(session_history)
        last_route: dict[str, Any] | None = None
        for start in range(0, len(page_units), cap):
            chunk_units = page_units[start : start + cap]
            rows, u_txt, a_txt, usage, route_info = _call_units(chunk_units, local_history)
            all_rows.extend(rows)
            if usage:
                usages.append(usage)
            if route_info:
                last_route = route_info
            local_history.append({"role": "user", "content": u_txt})
            local_history.append({"role": "assistant", "content": a_txt})
        all_items = [it for _b64, items_ in page_units for it in items_]
        ids = [it.seq for it in all_items]
        full_user_text = (
            f"Reading turn {turn_idx}/{total_turns}. Expected box IDs: {ids}."
            + self._detector_hints_suffix(all_items)
            + (f" {cast_registry}" if cast_registry else "")
        )
        combined_text = json.dumps({"items": all_rows}, ensure_ascii=False)
        return all_rows, full_user_text, combined_text, self._merge_usages(usages), last_route

    def _read_sheet_batch(
        self,
        sheet_b64: str,
        batch_items: list[WaterfallItem],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
        self._check_cancel()
        ids = [it.seq for it in batch_items]
        # Keep the static instructions in messages[0] (byte-identical across
        # every sheet in the chapter) so provider KV-caches can hit on the
        # prefix instead of diverging at index 0 on every call.
        system_prompt = self._build_pass1_system_prompt(session=False)
        # Provider-agnostic speedup (measured on Frieren ch.2: -44% avg
        # reasoning tokens, -30% latency, -29% cost): pass local detector
        # container facts in the user message so messages[0] stays identical.
        user_text = f"Expected box IDs in this sheet: {ids}." + self._detector_hints_suffix(batch_items)
        data, _, usage, _ = self._call_chat_json(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{sheet_b64}"}},
                    ],
                },
            ],
            reasoning_effort=self._reasoning_effort_for_stage("l1_read"),
            max_tokens=256000,
            reasoning_max_tokens=None,
            stage_tag="l1_read",
        )
        raw_items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(raw_items, list):
            raw_items = []
        return raw_items, usage, self._last_route_info()

    def _rescue_missed_items(
        self,
        missed: list[WaterfallItem],
        image_loader: Callable[[int], np.ndarray | None],
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], dict[int, dict[str, Any]]]:
        if not missed:
            return {}, [], {}
        out_all: dict[int, dict[str, Any]] = {}
        usages: list[dict[str, Any]] = []
        routes: dict[int, dict[str, Any]] = {}
        for bstart in range(0, len(missed), 8):
            rows, usage, route_info = self._rescue_batch(missed[bstart : bstart + 8], image_loader)
            # First real read wins: a later batch must never overwrite a
            # row an earlier batch already produced.
            inserted = [seq for seq, row in rows.items()
                        if out_all.setdefault(seq, row) is row]
            usages.extend(usage)
            if route_info:
                for seq in inserted:
                    routes[seq] = route_info
        return out_all, usages, routes

    def _rescue_batch(self, missed, image_loader):
        # Keep each crop paired with its item: strip groups must advertise
        # (and accept) only the ids whose crops are actually in the strip.
        # Passing the whole batch's ids to every group let a model return
        # fabricated rows for boxes it never saw, overwriting real reads
        # from other groups via out_all.update.
        pairs: list[tuple[Any, np.ndarray]] = []
        for it in missed:
            im = image_loader(it.page_index)
            if im is None:
                continue
            h, w = im.shape[:2]
            r = it.region
            pad = 24
            x1 = max(0, r["x1"] - pad)
            y1 = max(0, r["y1"] - pad)
            x2 = min(w, r["x2"] + pad)
            y2 = min(h, r["y2"] + pad)
            crop = im[y1:y2, x1:x2].copy()
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            elif crop.shape[2] == 4:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
            cv2.rectangle(crop, (r["x1"] - x1, r["y1"] - y1), (r["x2"] - x1, r["y2"] - y1), (0, 0, 235), 2)
            cv2.putText(crop, str(it.seq), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 235), 2, cv2.LINE_AA)
            pairs.append((it, crop))
        if not pairs:
            return {}, [], None
        # Bug6: the rescue strip stacked up to 8 crops with no height cap;
        # tall webtoon crops made a >16k-px strip providers reject/downscale
        # into illegibility. Group crops under a strip-height cap (one call
        # per group) and scale a single over-cap crop down to the cap.
        groups: list[list[tuple[Any, np.ndarray]]] = []
        cur: list[tuple[Any, np.ndarray]] = []
        cur_h = 0
        for it, c in pairs:
            if c.shape[0] > RESCUE_STRIP_MAX_H:
                scale = RESCUE_STRIP_MAX_H / c.shape[0]
                c = cv2.resize(c, (max(1, round(c.shape[1] * scale)), RESCUE_STRIP_MAX_H),
                               interpolation=cv2.INTER_AREA)
            add_h = c.shape[0] + (6 if cur else 0)
            if cur and cur_h + add_h > RESCUE_STRIP_MAX_H:
                groups.append(cur)
                cur, cur_h, add_h = [], 0, c.shape[0]
            cur.append((it, c))
            cur_h += add_h
        if cur:
            groups.append(cur)
        out_all: dict[int, dict[str, Any]] = {}
        usages_all: list[dict[str, Any]] = []
        route_all = None
        for group in groups:
            rows_g, usages_g, route_g = self._rescue_strip_call(
                [c for _it, c in group], [it for it, _c in group])
            for seq, row in rows_g.items():
                out_all.setdefault(seq, row)
            usages_all.extend(usages_g)
            if route_g:
                route_all = route_g
        return out_all, usages_all, route_all

    def _rescue_strip_call(self, crops, missed):
        max_w = max(c.shape[1] for c in crops)
        total_h = sum(c.shape[0] for c in crops) + 6 * (len(crops) - 1)
        strip = np.full((total_h, max_w, 3), 24, dtype=np.uint8)
        y_off = 0
        for c in crops:
            strip[y_off : y_off + c.shape[0], : c.shape[1]] = c
            y_off += c.shape[0] + 6
        b64 = _encode_png_b64(strip)
        ids = [it.seq for it in missed]
        system_prompt = (
            "Read these missed numbered boxes verbatim.\n"
            "Use the crop context for attribution: follow the bubble tail, then open mouth/gaze, else nearest head; an off-frame tail or phone/crowd voice is an off-panel speaker, not a visible character. Spoken asides and whispers are speech/thought, not sfx. Never infer gender from long hair, topknots, or back views; use gender-neutral labels unless face or text confirms gender.\n"
            'Return ONLY JSON: {"items": [{"id": 1, "src": "...", "kind": "speech", "spk": "?", "to": "?"}]}'
        )
        user_text = f"Expected box IDs: {ids}."
        data, _, usage, _ = self._call_chat_json(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
            reasoning_effort=self._reasoning_effort_for_stage("l1_read"),
            max_tokens=256000,
            reasoning_max_tokens=None,
            stage_tag="l1_read",
        )
        # Defensive: only ids whose crops are in this strip may be
        # accepted. A fabricated row for another group's (or a
        # nonexistent) box must never overwrite that box's real read.
        allowed = {it.seq for it in missed}
        out: dict[int, dict[str, Any]] = {}
        for row in (data.get("items") or []):
            if isinstance(row, dict) and "id" in row and not isinstance(row["id"], bool):
                try:
                    seq = int(row["id"])
                except (TypeError, ValueError):
                    continue
                if seq in allowed:
                    out.setdefault(seq, row)
        return out, [usage] if usage else [], self._last_route_info()

    def _pass2_static_prompt(self) -> str:
        return self._pass2_prompt_skeleton() + self._pass2_output_schema()

    def _pass2_prompt_version(self, genre: str | None = None, comic_format: str | None = None) -> str:
        """Prompt identity for semantic-cache keys.

        Hashes the shared rulebook (the static bulk of the Pass 2 prompt)
        so a rulebook edit busts cached translations automatically; bump
        the ``rf-pass2-v4`` prefix when the inline instruction skeleton in
        ``_translate_script_chunk`` changes. Genre and comic_format select
        different rulebook menus, so they are part of the identity: a
        cached line produced under one menu must never replay under
        another. (Setting is covered by the context digest.)
        """
        # Bug3: hash what the model actually receives — skeleton + schema +
        # compact menu carrying the genre menu — plus the shared rulebook.
        # Prefix bumped v3 -> v4: genre menu now reaches Pass 2, so every
        # pre-fix cached translation must miss.
        if not getattr(self, "target_lang_name", None):
            self.target_lang_name = str(getattr(self, "target_lang", "") or "")
        material = "\n".join([
            self._pass2_prompt_skeleton(),
            self._pass2_output_schema(),
            compact_translation_menu(
                self.target_lang, getattr(self, "target_lang_name", None),
                genre=genre, comic_format=comic_format, include_genre=True),
            shared_rulebook(
                self.target_lang, None, genre=genre, comic_format=comic_format,
                include_ingest_rules=False,
            ),
        ])
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]
        return f"rf-pass2-v4:{digest}"

    def _pass2_line_key(self, line: dict[str, Any], ctx_digest: str, model_id: str,
                        genre: str | None = None, comic_format: str | None = None) -> str:
        src_val = str(line.get("src") or "")
        ocr_val = str(line.get("ocr") or "").strip()
        combined_src = f"{src_val}\n[ocr:{ocr_val}]" if ocr_val else src_val
        return translation_cache_key(
            target_lang=self.target_lang,
            source_text=combined_src,
            kind=str(line.get("kind") or ""),
            spk=str(line.get("spk") or ""),
            to=str(line.get("to") or ""),
            context_digest=ctx_digest,
            max_chars=line.get("max_chars"),
            prompt_version=self._pass2_prompt_version(genre, comic_format),
            model=model_id,
            source_lang=str(getattr(self, "source_lang", "") or ""),
            menu_hash=hashlib.sha256(compact_translation_menu(
                self.target_lang, getattr(self, "target_lang_name", None),
                genre=genre, comic_format=comic_format, include_genre=True).encode("utf-8")).hexdigest()[:12],
        )

    def _translate_chunk_resilient(self, chunk, *, history: list[dict[str, Any]] | None = None, **kwargs):
        """Translate a chunk; split on ANY failure down to single lines.

        A provider 524 on a 30-line chunk used to drop the whole chunk,
        then one bounded rescue at the same size 524'd again and the
        lines stayed untranslated forever (Genius ch1: 18 lines, ch3: 5).
        Splitting to per-line calls deletes that acceptance path: a
        transient chunk failure can only lose a line if the single-line
        call itself fails.
        """
        try:
            return self._translate_script_chunk(chunk, history=history, **kwargs)
        except ContextOverflow:
            # L3: drop conversation turns but RETAIN system/developer
            # messages — clearing history wholesale lost the Pass-2 system
            # contract on the overflow retry.
            if history and any(m.get("role") not in ("system", "developer") for m in history):
                history[:] = [m for m in history
                              if m.get("role") in ("system", "developer")]
                return self._translate_chunk_resilient(chunk, history=history, **kwargs)
            raise
        except Exception:
            if len(chunk) <= 1:
                raise
            mid = len(chunk) // 2
            merged: dict[str, Any] = {}
            trans: list[dict[str, Any]] = []
            usages: list[dict[str, Any]] = []
            failures: list[Exception] = []
            for part in (chunk[:mid], chunk[mid:]):
                try:
                    res, part_usages = self._translate_chunk_resilient(part, history=history, **kwargs)
                except Exception as exc:
                    # Keep the successful half's paid output; the failed
                    # half's lines stay missing and reach the rescue.
                    failures.append(exc)
                    continue
                if isinstance(res, dict):
                    for k, v in res.items():
                        if k != "translations":
                            merged.setdefault(k, v)
                    if isinstance(res.get("translations"), list):
                        trans.extend(res["translations"])
                usages.extend(part_usages)
            if failures and not trans:
                raise failures[0]
            merged["translations"] = trans
            return merged, usages

    def _classify_webtoon_genre(
        self,
        script_lines: list[dict[str, Any]],
        story_notes: str = "",
        series_title: str = "",
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Classify a webtoon's genre once from Pass-1 transcript before Pass-2 chunk 1."""
        non_empty = [
            f"{ln.get('spk') or '?'}: {ln.get('src') or ''}"
            for ln in script_lines
            if str(ln.get("src") or "").strip()
        ]
        head = non_empty[:45]
        tail_pool = non_empty[45:]
        if tail_pool:
            step = max(1, len(tail_pool) // 25)
            tail = tail_pool[::step][:25]
        else:
            tail = []
        sample = head + tail
        if not sample and not (story_notes or "").strip() and not (series_title or "").strip():
            return None, []
        options = "\n".join(f"- {k}: {v}" for k, v in GENRE_DESCRIPTIONS.items())
        prompt = (
            "Classify this webtoon/manhwa chapter into ONE specific genre key for Vietnamese localization register:\n"
            f"{options}\n"
            "- Prefer the most specific world genre; ONLY choose 'generic-webtoon' when there are zero world cues.\n"
            "- Cues: sects, clans, alliances, sword/blade/qi/inner energy, elixirs/herbs, Demon Faction/Orthodox -> 'murim'; "
            "ranks/gates/hunters/dungeons/system windows -> 'hunter-gate'; noble/palace/duke/queen/emperor -> 'royal-romance'.\n"
            f"- SECURITY: {UNTRUSTED_DATA_RULE}\n"
            'Return ONLY JSON: {"genre": "<key>"}\n\n'
            + (f"series_title: {series_title}\n" if (series_title or "").strip() else "")
            + (f"story_notes: {story_notes}\n" if (story_notes or "").strip() else "")
            + "lines:\n"
            + "\n".join(sample)
        )
        try:
            data, _, usage, _ = self._call_chat_json(
                [{"role": "user", "content": prompt}],
                reasoning_effort=self._reasoning_effort_for_stage("scan"),
                max_tokens=4096,
                reasoning_max_tokens=None,
                stage_tag="scan",
            )
        except Exception as exc:
            logger.warning("Reader-First webtoon genre classify failed ({}); using fallback", exc)
            return None, []
        raw_genre = data.get("genre") if isinstance(data, dict) else None
        parsed = parse_genre(raw_genre)
        if parsed and parsed != "manga":
            logger.info("Reader-First webtoon genre classified as '{}' (Pass-2 menu)", parsed)
            return parsed, ([usage] if usage else [])
        return None, ([usage] if usage else [])

    def _translate_script_chunk(
        self,
        chunk: list[dict[str, Any]],
        *,
        story_notes: str,
        existing_setting: str | None,
        known_characters: dict[str, str],
        known_address: dict[str, str],
        known_glossary: dict[str, str],
        history: list[dict[str, Any]] | None = None,
        genre: str | None = None,
        comic_format: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self._check_cancel()
        stable = getattr(self, "_stable_pass2_context", None)
        if stable is not None:
            base_block = {
                "target_lang": stable["target_lang"],
                "story_notes": stable["story_notes"],
                "setting": stable["setting"],
                "characters": stable["characters"],
                "address_matrix": stable["address"],
                "glossary": stable["glossary"],
            }
            updates_block: dict[str, Any] = {}
            cur_setting = str(existing_setting or "").strip()
            if cur_setting and cur_setting != stable["setting"]:
                updates_block["setting"] = cur_setting
            for name, current, key in (
                ("characters", known_characters, "characters"),
                ("address_matrix", known_address, "address"),
                ("glossary", known_glossary, "glossary"),
            ):
                added = {k: v for k, v in current.items() if stable[key].get(k) != v}
                if added:
                    updates_block[name] = added
            context_block = base_block
        else:
            context_block = {
                "target_lang": self.target_lang_name,
                "story_notes": story_notes or "",
                "setting": existing_setting or "",
                "characters": known_characters,
                "address_matrix": known_address,
                "glossary": known_glossary,
            }
            updates_block = {}

        stateless = os.getenv("MANGA_PASS2_STATELESS", "") == "1"
        has_prior_translate = not stateless and bool(history) and any(
            m.get("role") == "user" and "script =" in str(m.get("content") or "")
            for m in history
        )
        sent_ctx = getattr(self, "_last_sent_pass2_ctx", None) or stable
        incremental_updates: dict[str, Any] = {}
        if sent_ctx is not None:
            cur_setting = str(existing_setting or "").strip()
            if cur_setting and cur_setting != sent_ctx.get("setting"):
                incremental_updates["setting"] = cur_setting
            for name, current, key in (
                ("characters", known_characters, "characters"),
                ("address_matrix", known_address, "address"),
                ("glossary", known_glossary, "glossary"),
            ):
                base_map = sent_ctx.get(key) or {}
                added = {k: v for k, v in current.items() if base_map.get(k) != v}
                if added:
                    incremental_updates[name] = added
        if has_prior_translate:
            # Multi-turn continuation: prior turns already carry instructions,
            # rulebook, stable context, and earlier translated chunks as a
            # byte-identical prefix so provider KV-caches hit on chunk 2+.
            upd_line = (
                f"Locked chapter_updates (follow strictly): {json.dumps(incremental_updates, ensure_ascii=False)}\n"
                if incremental_updates
                else ""
            )
            user_prompt = (
                "Continue translating the next chunk in the same JSON schema, keeping "
                "established setting, characters, address_matrix, and glossary consistent.\n"
                + upd_line
                + f"script = {json.dumps(chunk, ensure_ascii=False)}"
            )
            messages = [*(history or []), {"role": "user", "content": user_prompt}]
        else:
            # Compact menu prompt, split VI vs other languages: readable
            # complete translation without the heavy tick/evidence menu
            # (Qwen4 FPT nested empty translations inside menu ticks).
            rulebook = compact_translation_menu(
                self.target_lang, self.target_lang_name,
                genre=genre, setting=existing_setting, comic_format=comic_format, include_genre=True)
            user_prompt = (
                self._pass2_prompt_skeleton()
                + f"{rulebook}\n"
                + self._pass2_output_schema()
                + f"context = {json.dumps(context_block, ensure_ascii=False)}\n"
                + (f"chapter_updates = {json.dumps(updates_block, ensure_ascii=False)}\n" if updates_block else "")
                + f"script = {json.dumps(chunk, ensure_ascii=False)}"
            )
            messages = [{"role": "user", "content": user_prompt}] if stateless else [*(history or []), {"role": "user", "content": user_prompt}]

        data, raw_text, usage, _ = self._call_chat_json(
            messages,
            reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
            max_tokens=256000,
            reasoning_max_tokens=None,
            stage_tag="l4_translate",
        )
        # L3: retry/repair usages ACCUMULATE; overwriting `usage` dropped
        # the first (billed) call from cost/cache accounting.
        _usages: list[dict[str, Any]] = [usage] if usage else []
        if sent_ctx is not None:
            cur_s = str(existing_setting or "").strip()
            if cur_s:
                sent_ctx["setting"] = cur_s
            sent_ctx["characters"] = dict(known_characters)
            sent_ctx["address"] = dict(known_address)
            sent_ctx["glossary"] = dict(known_glossary)
        out_dict = data if isinstance(data, dict) else {}
        if out_dict.get("_code_1") or "[code 1]" in str(raw_text or "").lower():
            flags = getattr(self, "_code_1_flags", None)
            if flags is None:
                flags = self._code_1_flags = []
            flags.append({"stage": "pass2", "ids": [line.get("id") for line in chunk]})
            logger.warning("[code 1] model flagged clean/blur image issue in Pass 2 chunk ids={}",
                           [line.get("id") for line in chunk])
        if not _parse_translations(out_dict):
            # Weak/free models (Qwen4 FPT live: ~50% of 10-line chunks
            # echo the script) often succeed on one explicit retry.
            retry_messages = [*messages, {"role": "user", "content":
                "Your previous reply had no translations. Reply ONLY with "
                "top-level JSON {\"translations\": [{\"id\": <id>, "
                "\"text\": \"<Vietnamese translation>\"}]} with one entry "
                "for EVERY script id above. Do not echo the script."}]
            try:
                data2, raw2, usage2, _ = self._call_chat_json(
                    retry_messages,
                    reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
                    max_tokens=256000, reasoning_max_tokens=None,
                    stage_tag="l4_translate",
                )
                if usage2:
                    _usages.append(usage2)
                if isinstance(data2, dict) and _parse_translations(data2):
                    data, raw_text, out_dict = data2, raw2, data2
            except Exception:
                logger.exception("Reader-First Pass 2 retry failed")
        if not _parse_translations(out_dict):
            logger.warning(
                "Reader-First Pass 2 returned no parseable translations; raw[:800]={}",
                str(raw_text or "")[:800],
            )
        # Leak/truncation repair: Reader-First has no L5 QA fork, so a
        # mixed-language or truncated line used to render as-is
        # (Asura ch4 p60, ch2 p102). One bounded retry for bad ids only.
        _parsed_now = _parse_translations(out_dict)
        _allowed_terms: set[str] = set()
        for _d in (known_glossary, known_characters):
            if isinstance(_d, dict):
                for _k, _v in _d.items():
                    if str(_k or "").strip():
                        _allowed_terms.add(str(_k).strip())
                    if str(_v or "").strip():
                        _allowed_terms.add(str(_v).strip())
        _bad_lines = [
            line for line in chunk
            if line.get("id") in _parsed_now
            and _translation_needs_repair(
                _parsed_now[line["id"]],
                str(line.get("src") or ""),
                self.target_lang,
                allowed_terms=_allowed_terms or None,
            )
        ]
        if _bad_lines:
            _bad_ids = [line["id"] for line in _bad_lines]
            logger.warning(
                "Reader-First Pass 2 leak/truncation repair for ids {}", _bad_ids)
            repair_messages = [*messages, {"role": "user", "content": (
                "Some translations above are incomplete or still contain "
                f"untranslated source language: ids {_bad_ids}. "
                "Reply ONLY with top-level JSON {\"translations\": [{\"id\": <id>, "
                "\"text\": \"<complete translation>\"}]} for ONLY those ids. "
                "Translate EVERY word of the source, keep glossary terms "
                "exactly, no source-language words left."
            )}]
            accepted: dict[int, str] = {}
            try:
                data3, _raw3, usage3, _ = self._call_chat_json(
                    repair_messages,
                    reasoning_effort=self._reasoning_effort_for_stage("l4_translate"),
                    max_tokens=256000, reasoning_max_tokens=None,
                    stage_tag="l4_translate",
                )
                repaired = _parse_translations(data3) if isinstance(data3, dict) else {}
                accepted = {
                    seq: text for seq, text in repaired.items()
                    if seq in _bad_ids and not _translation_needs_repair(
                        text,
                        str(next((l.get("src") for l in _bad_lines if l["id"] == seq), "")),
                        self.target_lang,
                        allowed_terms=_allowed_terms or None,
                    )
                }
                if usage3:
                    _usages.append(usage3)
            except Exception:
                logger.exception("Reader-First Pass 2 leak repair failed")
            # A bad line whose repair also leaked (Mieruko ch2 id 81:
            # CJK word survived both calls) must not render as-is.
            # Drop unrepaired ids so the missing-translation rescue
            # retries them at shrinking chunk sizes instead.
            merged = {seq: text for seq, text in _parsed_now.items()
                      if seq not in _bad_ids}
            merged.update(accepted)
            if set(merged) != set(_parsed_now) or accepted:
                out_dict = {**out_dict, "translations": [
                    {"id": seq, "text": text} for seq, text in sorted(merged.items())]}
        _chunk_ids = [line.get("id") for line in chunk]
        _parsed_ids = sorted(_parse_translations(out_dict))
        if set(_parsed_ids) != set(_chunk_ids):
            _raw_log = getattr(self, "_pass2_raw_chunks", None)
            if _raw_log is None:
                _raw_log = self._pass2_raw_chunks = []
            _raw_log.append({
                "chunk_ids": _chunk_ids,
                "parsed_ids": _parsed_ids,
                "missing_ids": [i for i in _chunk_ids if i not in _parsed_ids],
                "raw": str(raw_text or "")[:4000],
            })
            logger.warning(
                "Reader-First Pass 2 partial chunk: ids={} parsed={} raw[:800]={}",
                _chunk_ids, _parsed_ids, str(raw_text or "")[:800])
        menu_entries = out_dict.get("menu")
        if isinstance(menu_entries, list):
            unmet = [
                str(e.get("id") or "?")
                for e in menu_entries
                if isinstance(e, dict) and e.get("done") is False
            ]
            if unmet:
                logger.warning("Reader-First menu self-check reported done=false: {}", ", ".join(unmet))
        # Bug4: history must carry a CLEAN out_dict (parsed translations +
        # learned context only), never raw model text (echoed script, menu
        # ticks, [code 1], leaked lines poison every later chunk), and an
        # empty result appends NOTHING (an empty assistant turn taught the
        # model to keep returning empty).
        _clean_parsed = _parse_translations(out_dict)
        clean_dict: dict[str, Any] = {
            "translations": [{"id": seq, "text": text}
                             for seq, text in sorted(_clean_parsed.items())],
        }
        for _k in ("setting", "characters", "address_matrix", "glossary"):
            if isinstance(out_dict.get(_k), (dict, str)) and out_dict.get(_k):
                clean_dict[_k] = out_dict[_k]
        if history is not None and not stateless and _clean_parsed:
            history.append({"role": "user", "content": user_prompt})
            history.append({"role": "assistant",
                            "content": json.dumps(clean_dict, ensure_ascii=False)})
        merged_usage = self._merge_usages(_usages)
        return clean_dict, ([merged_usage] if merged_usage else [])

    def run_chapter(
        self,
        items: list[WaterfallItem],
        *,
        image_loader: Callable[[int], np.ndarray | None],
        dropped_by_page: dict[int, list[str]] | None = None,
        story_notes: str = "",
        series_title: str = "",
        existing_setting: str | None = None,
        series_characters: dict[str, str] | None = None,
        series_glossary: list[dict[str, str]] | None = None,
        series_address: list[dict[str, str]] | None = None,
        checkpoint_state: dict[str, Any] | None = None,
        genre: str | None = None,
        comic_format: str | None = None,
        on_pass1_complete: Callable[[list[WaterfallItem]], None] | None = None,
        ocr_fn: Callable[[WaterfallItem], str] | None = None,
    ) -> WaterfallResult:
        t_start = time.time()
        dropped_map = dict(dropped_by_page or {})
        errors: list[str] = []
        if not items:
            return WaterfallResult(
                setting=existing_setting or "",
                director={"setting": existing_setting or "", "characters": {}, "address_matrix": {}, "glossary": {}, "speaker_map": {}},
                peek_pages=[],
                items=[],
                applied_fixes={},
                dropped_by_page=dropped_map,
                stage_stats={"reader_first": {"calls": 0, "wall_s": 0.0}},
            )

        vision_route = self.lane_router.route_for(VISION)
        text_route = self.lane_router.route_for(TEXT)
        # Bind fingerprints to page pixels like the waterfall path: item
        # signatures are coordinates only, so replaced raw pages with
        # unchanged detections must not replay stale Pass 1 reads.
        image_digests: dict[str, str] = {}
        for page_index in sorted({it.page_index for it in items}):
            try:
                image_digests[str(page_index)] = page_image_digest(image_loader(page_index))
            except Exception:
                image_digests[str(page_index)] = "load-error"
        rf_pass1_prompts = [
            self._reading_guidance(session=False),
            self._reading_guidance(session=True),
            self._build_pass1_system_prompt(session=False),
            self._build_pass1_system_prompt(session=True),
        ]
        rf_pass2_prompts = [
            self._pass2_static_prompt(),
            self._pass2_prompt_version(genre, comic_format),
            self._build_pass2_system_prompt(session=True),
        ]
        fp_common = {
            "genre": genre,
            "comic_format": comic_format,
            "session_mode": self.session_mode,
            "rulebook_include_ingest_rules": False,
        }
        fp = compute_waterfall_fingerprint(
            items=items,
            provider_id=vision_route.provider_id,
            model=vision_route.model,
            target_lang=self.target_lang,
            story_notes=story_notes,
            existing_setting=existing_setting,
            series_characters=series_characters,
            series_glossary=series_glossary,
            provider_base=vision_route.provider_base,
            image_digests=image_digests,
            extra_prompts=rf_pass1_prompts + rf_pass2_prompts,
            **fp_common,
        )
        # Per-pass fingerprints: Pass 1 cache validity follows the vision
        # lane, Pass 2 follows the text lane, and the route-less base
        # fingerprint proves the checkpoint belongs to this content at all.
        # Legacy single-route checkpoints carry only content_fingerprint,
        # which equals the pass fingerprint of whichever lane still matches.
        pass1_fp = route_content_fingerprint(
            items=items, route=vision_route, target_lang=self.target_lang,
            story_notes=story_notes, image_digests=image_digests,
            extra_prompts=rf_pass1_prompts, **fp_common,
        )
        pass2_fp = route_content_fingerprint(
            items=items, route=text_route, target_lang=self.target_lang,
            story_notes=story_notes, image_digests=image_digests,
            extra_prompts=rf_pass2_prompts, **fp_common,
        )
        content_fp = pass1_fp
        base_fp = compute_base_content_fingerprint(
            items=items, target_lang=self.target_lang, story_notes=story_notes,
            image_digests=image_digests,
            extra_prompts=rf_pass1_prompts + rf_pass2_prompts, **fp_common,
        )
        legacy_content_fp = (
            str(checkpoint_state.get("content_fingerprint") or "")
            if isinstance(checkpoint_state, dict) else ""
        )
        full_fp_match = is_state_fresh(checkpoint_state, fp)
        pass1_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("pass1_fingerprint") or "") == pass1_fp
                or legacy_content_fp == pass1_fp
            )
        )
        pass2_route_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("pass2_fingerprint") or "") == pass2_fp
                or legacy_content_fp == pass2_fp
            )
        )
        base_ok = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and (
                str(checkpoint_state.get("base_content_fingerprint") or "") == base_fp
                or legacy_content_fp in (pass1_fp, pass2_fp)
            )
        )
        # Accept the checkpoint when the full fingerprint matches, or when
        # only setting/series drifted (this chapter's own translate phase
        # writes the inferred setting to the manifest and finish learns
        # series memory; neither may invalidate Pass 1 reads or finished
        # Pass 2 translations after a render-stage crash).  A lane swap is
        # not drift: the base fingerprint still matches, and each pass keeps
        # exactly the cache its own lane fingerprint validates.
        setting_ok = setting_drift_acceptable(checkpoint_state, existing_setting)
        state_fresh = full_fp_match or (
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
            and not checkpoint_state.get("completed")
            and base_ok
            and setting_ok
        )
        discard = checkpoint_discard_reason(
            checkpoint_state,
            state_fresh=state_fresh,
            pass1_ok=pass1_ok,
            full_fp_match=full_fp_match,
            pass2_route_ok=pass2_route_ok,
            base_ok=base_ok,
            setting_ok=setting_ok,
        )
        if discard is not None:
            logger.warning(
                "Reader-First checkpoint Pass 1 discarded (re-read required): {}",
                discard,
            )
        state = copy.deepcopy(checkpoint_state) if state_fresh else {
            "version": WATERFALL_CHECKPOINT_VERSION,
            "fingerprint": fp,
            "mode": "reader_first",
        }
        if state_fresh and not pass1_ok:
            # Vision lane changed but content is identical (base
            # fingerprint matched): keep Pass 1 rows/turns and read only
            # what is missing.  Mid-job fallback already mixes models
            # per row (route_by_seq keeps provenance); wiping here forced
            # a full chapter re-read on a provider-store change
            # (Grand Duke ch1: 39 turns replayed).
            logger.info(
                "Reader-First vision lane changed on resume; keeping {} "
                "Pass 1 rows (same content), reading only missing turns",
                len(state.get("pass1_by_seq") or {}),
            )
        state["fingerprint"] = fp
        state["content_fingerprint"] = content_fp
        state["base_content_fingerprint"] = base_fp
        state["pass1_fingerprint"] = pass1_fp
        state["pass2_fingerprint"] = pass2_fp
        state.setdefault("input_setting", existing_setting)

        pass1_by_seq: dict[int, dict[str, Any]] = {}
        # Pass 1 / Pass 2 cache is measured separately: Pass 1 sheets have
        # little shared prefix, Pass 2 is the append-only history session.
        pass1_usage_records: list[dict[str, Any]] = []
        pass2_usage_records: list[dict[str, Any]] = []
        saved_p1 = state.get("pass1_by_seq")
        if isinstance(saved_p1, dict):
            for k, v in saved_p1.items():
                try:
                    pass1_by_seq[int(k)] = dict(v)
                except (TypeError, ValueError):
                    pass
        pass1_route_by_seq: dict[int, dict[str, Any]] = {}
        saved_p1_routes = state.get("pass1_route_by_seq")
        if isinstance(saved_p1_routes, dict):
            for k, v in saved_p1_routes.items():
                try:
                    if isinstance(v, dict):
                        pass1_route_by_seq[int(k)] = dict(v)
                except (TypeError, ValueError):
                    pass

        # Pass 1: archived-image session (3 pages/turn, sequential) OR default
        # parallel 4-page sheets (skipping batches already in checkpoint).
        pages_map: dict[int, list[WaterfallItem]] = {}
        for it in items:
            pages_map.setdefault(it.page_index, []).append(it)
        ordered_pages = sorted(pages_map.keys())
        sheet_batches: list[tuple[str, list[WaterfallItem]]] = []
        session_turn_count = 0
        archived_session_turns: list[dict[str, Any]] = []
        if self.session_mode and isinstance(state.get("pass1_session_turns"), list):
            for t in state["pass1_session_turns"]:
                if not isinstance(t, dict) or not t.get("user") or not t.get("assistant"):
                    continue
                rec: dict[str, Any] = {
                    "user": str(t["user"]),
                    "assistant": str(t["assistant"]),
                }
                if isinstance(t.get("turn"), int):
                    rec["turn"] = int(t["turn"])
                archived_session_turns.append(rec)
            archived_session_turns = archived_session_turns[-SESSION_MAX_ARCHIVED_TURNS:]

        ocr_results: dict[int, str] = {}
        ocr_stop = threading.Event()
        ocr_pool: ThreadPoolExecutor | None = None
        ocr_future = None
        if ocr_fn is not None:
            ocr_targets = sorted(
                [
                    it for it in items
                    if not (it.ocr_text or "").strip()
                    and (it.region.get("x2", 0) - it.region.get("x1", 0)) >= 14
                    and (it.region.get("y2", 0) - it.region.get("y1", 0)) >= 14
                ],
                key=lambda x: (
                    0 if (getattr(x, "verified_balloon", False)
                          or getattr(x, "container_hint", "") in ("bubble", "spiky")) else 1,
                    x.seq,
                ),
            )
            if ocr_targets:
                def _run_bg_ocr() -> None:
                    for it_o in ocr_targets:
                        if ocr_stop.is_set() or (self.cancel_check and self.cancel_check()):
                            break
                        try:
                            txt = str(ocr_fn(it_o) or "").strip()
                            if txt:
                                ocr_results[it_o.seq] = txt
                        except Exception:
                            continue

                ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rf_ocr")
                ocr_future = ocr_pool.submit(_run_bg_ocr)

        if not state.get("pass1_done"):
            if self.session_mode:
                turn_groups = [
                    ordered_pages[start : start + SESSION_PAGES_PER_TURN]
                    for start in range(0, len(ordered_pages), SESSION_PAGES_PER_TURN)
                ]
                total_turns = len(turn_groups)
                session_turn_count = total_turns
                self._emit_progress(0, max(1, total_turns + 1), "Reader-First Session Pass 1: đang đọc trang truyện...")
                sys_session = self._build_pass1_system_prompt(session=True)
                for t_idx, page_group in enumerate(turn_groups, start=1):
                    group_items = [it for pi in page_group for it in pages_map[pi]]
                    if group_items and all(it.seq in pass1_by_seq for it in group_items):
                        continue
                    page_units: list[tuple[str, list[WaterfallItem]]] = []
                    for pi in page_group:
                        im = image_loader(pi)
                        if im is None:
                            continue
                        p_items = pages_map[pi]
                        tile = _draw_annotated_tile(im, p_items, pi + 1)
                        page_units.append((_encode_png_b64(tile), p_items))
                    if not page_units:
                        continue
                    # Partial-turn resume: drop any stale transcript for a turn about to be re-read.
                    archived_session_turns = [
                        rec for rec in archived_session_turns
                        if rec.get("turn") != t_idx
                        and not str(rec.get("user") or "").startswith(f"Reading turn {t_idx}/")
                    ]
                    window = _pass1_history_window(archived_session_turns, t_idx)
                    cast_registry = (
                        _cast_registry_line(pass1_by_seq)
                        if t_idx > 1 and (t_idx - 1) % SESSION_EPOCH_TURNS == 0
                        else ""
                    )
                    session_history: list[dict[str, Any]] = [{"role": "system", "content": sys_session}]
                    for turn_rec in window:
                        session_history.append({"role": "user", "content": turn_rec["user"]})
                        session_history.append({"role": "assistant", "content": turn_rec["assistant"]})
                    try:
                        rows, u_txt, a_txt, usage, route_info = self._read_session_turn(
                            page_units,
                            turn_idx=t_idx,
                            total_turns=total_turns,
                            session_history=session_history,
                            cast_registry=cast_registry,
                        )
                        if usage:
                            pass1_usage_records.append(usage)
                        for row in rows:
                            if isinstance(row, dict) and "id" in row:
                                try:
                                    seq = int(row["id"])
                                    pass1_by_seq[seq] = row
                                    if route_info:
                                        pass1_route_by_seq[seq] = route_info
                                except (TypeError, ValueError):
                                    pass
                        archived_session_turns.append({
                            "user": f"{u_txt} [{len(page_units)} pages read and archived]",
                            "assistant": a_txt,
                            "turn": t_idx,
                        })
                    except Exception as exc:
                        errors.append(f"Reader-First Session Pass 1 turn {t_idx}: {str(exc)[:180]}")
                    state["pass1_done"] = False
                    state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
                    state["pass1_route_by_seq"] = {str(k): v for k, v in pass1_route_by_seq.items()}
                    state["pass1_session_turns"] = archived_session_turns[-SESSION_MAX_ARCHIVED_TURNS:]
                    self._save_state(state)
                    self._emit_progress(
                        t_idx,
                        total_turns + 1,
                        f"Reader-First Session · {t_idx}/{total_turns} lượt",
                    )
            else:
                self._emit_progress(0, max(1, len(ordered_pages)), "Reader-First Pass 1: đang đọc trang truyện...")
                rtl = self.reading_order == "rtl_ttb"
                for start in range(0, len(ordered_pages), PAGES_PER_SHEET):
                    page_group = ordered_pages[start : start + PAGES_PER_SHEET]
                    group_items = [it for pi in page_group for it in pages_map[pi]]
                    if group_items and all(it.seq in pass1_by_seq for it in group_items):
                        continue
                    tiles: list[np.ndarray] = []
                    batch_items: list[WaterfallItem] = []
                    for pi in page_group:
                        im = image_loader(pi)
                        if im is None:
                            continue
                        p_items = pages_map[pi]
                        tiles.append(_draw_annotated_tile(im, p_items, pi + 1))
                        batch_items.extend(p_items)
                    if tiles and batch_items:
                        sheet_img = _compose_sheet(tiles, rtl=rtl, z_layout=(self.sheet_layout == "z"))
                        sheet_batches.append((_encode_png_b64(sheet_img), batch_items))

                if sheet_batches:
                    max_w = min(3, self.workers, len(sheet_batches))
                    with ThreadPoolExecutor(max_workers=max(1, max_w)) as pool:
                        futs = {
                            pool.submit(copy_context().run, self._read_sheet_batch, b64, b_items): idx
                            for idx, (b64, b_items) in enumerate(sheet_batches)
                        }
                        done_sheets = 0
                        for fut in as_completed(futs):
                            idx = futs[fut]
                            done_sheets += 1
                            try:
                                rows, usage, route_info = fut.result()
                                if usage:
                                    pass1_usage_records.append(usage)
                                for row in rows:
                                    if isinstance(row, dict) and "id" in row:
                                        try:
                                            seq = int(row["id"])
                                            pass1_by_seq[seq] = row
                                            if route_info:
                                                pass1_route_by_seq[seq] = route_info
                                        except (TypeError, ValueError):
                                            pass
                            except Exception as exc:
                                errors.append(f"Reader-First Pass 1 sheet {idx + 1}: {str(exc)[:180]}")
                            # Persist after every sheet: a server/VM death
                            # mid-Pass-1 must not lose sheets already read.
                            state["pass1_done"] = False
                            state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
                            state["pass1_route_by_seq"] = {
                                str(k): v for k, v in pass1_route_by_seq.items()
                            }
                            self._save_state(state)
                            self._emit_progress(
                                done_sheets,
                                len(sheet_batches) + 1,
                                f"Reader-First Pass 1 · {done_sheets}/{len(sheet_batches)} sheet",
                            )

            # Bounded rescue for any missed box IDs (only if no sheet-level transport error)
            missed = [
                it for it in items
                if it.seq not in pass1_by_seq and not is_verbatim_non_translatable(it.ocr_text)
            ]
            if missed:
                try:
                    rescued, rescue_usages, rescue_routes = self._rescue_missed_items(missed, image_loader)
                    pass1_by_seq.update(rescued)
                    pass1_route_by_seq.update(rescue_routes)
                    pass1_usage_records.extend(rescue_usages)
                except Exception as exc:
                    errors.append(f"Reader-First Pass 1 rescue: {str(exc)[:180]}")

            state["pass1_done"] = not bool(errors)
            state["pass1_by_seq"] = {str(k): v for k, v in pass1_by_seq.items()}
            state["pass1_route_by_seq"] = {str(k): v for k, v in pass1_route_by_seq.items()}
            self._save_state(state)

        # Apply Pass 1 results onto WaterfallItem
        pass1_missing_seqs: list[int] = []
        for it in items:
            row = pass1_by_seq.get(it.seq)
            if row is not None:
                it.raw_text = str(row.get("src") or "").strip()
                it.kind = _normalize_kind(row.get("kind"))
                # Punctuation-only reads are dialogue content, never
                # SFX/skip material (waterfall sanitize_l1_item parity):
                # without this, "..."/"?" bubbles never reach Pass 2.
                if it.raw_text and not any(ch.isalnum() for ch in it.raw_text):
                    it.kind = "speech"
                it.spk = str(row.get("spk") or "?").strip() or "?"
                it.to = str(row.get("to") or "?").strip() or "?"
                it.l1_done = True
                if not it.raw_text and it.kind not in ("sfx", "skip", "title"):
                    pass1_missing_seqs.append(it.seq)
            elif is_verbatim_non_translatable(it.ocr_text):
                it.raw_text = str(it.ocr_text).strip()
                it.kind = "speech"
                it.l1_done = True
            else:
                pass1_missing_seqs.append(it.seq)

        if pass1_missing_seqs:
            errors.append(
                "Reader-First Pass 1: "
                f"{len(pass1_missing_seqs)} box(es) unreadable/missing after rescue "
                f"(seq {', '.join(str(seq) for seq in pass1_missing_seqs[:12])})"
            )

        def _merge_bg_ocr() -> None:
            for it in items:
                if not (it.ocr_text or "").strip():
                    txt = ocr_results.get(it.seq)
                    if txt:
                        it.ocr_text = txt

        # Merge whatever background OCR already finished BEFORE the
        # callback: chapter_flow's OCR promotion sync-OCRs any bubble
        # whose ocr_text is still empty, so merging only after the
        # callback re-OCR'd boxes the pool had already read. This is a
        # non-blocking snapshot; the pool keeps running and the final
        # merge below picks up the rest.
        _merge_bg_ocr()

        if on_pass1_complete is not None:
            try:
                on_pass1_complete(items)
            except Exception as exc:
                logger.warning("Reader-First on_pass1_complete callback failed: {}", exc)

        if ocr_future is not None:
            try:
                ocr_future.result(timeout=8.0)
            except Exception:
                pass
            finally:
                ocr_stop.set()
        if ocr_pool is not None:
            ocr_pool.shutdown(wait=False)
        _merge_bg_ocr()

        # Pass 2: Full-chapter translation in 1+ text calls
        known_characters: dict[str, str] = dict(series_characters or {})
        known_address: dict[str, str] = {}
        for row in (series_address or []):
            if isinstance(row, dict) and row.get("from") and row.get("to"):
                pair = normalize_speaker_pair(f"{row['from']} -> {row['to']}")
                known_address[pair] = f"{row.get('self', '')}/{row.get('other', '')}".strip("/")
        known_glossary: dict[str, str] = {}
        for g in (series_glossary or []):
            if isinstance(g, dict) and g.get("source") and g.get("target"):
                known_glossary[str(g["source"]).strip()] = str(g["target"]).strip()

        _norm_ocr_re = re.compile(r"[^\w\u00c0-\u1ef9\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]+")
        script_lines: list[dict[str, Any]] = []
        for it in items:
            # B2 + Group 2b: readable non-watermark text inside a bubble
            # (even if Pass 1 tagged it sfx/title/skip) joins Pass 2 so LaMa
            # never erases it into a blank bubble; standalone art sfx/title/skip
            # outside bubbles stay preserved.
            _is_bubble = (
                getattr(it, "verified_balloon", False)
                or getattr(it, "container_hint", "") in ("bubble", "spiky")
            )
            from app.region_policy import is_non_story_credit_text

            _is_wm = is_non_story_credit_text(str(it.raw_text or ""))
            # A readable sentence tagged skip is dialogue until proven
            # otherwise, bubble evidence or not: gating on _is_bubble made
            # skip terminal and the clean step erased the line into a
            # blank bubble (2026-12-28 manga audit, ch1p5). Credit /
            # watermark matter and short SFX-like reads stay skip; sfx and
            # title keep the bubble gate.
            _src_text = str(it.raw_text or "").strip()
            _word_tokens = re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ']*", _src_text)
            _is_credit = bool(re.search(
                r"\b(?:presented|translated|typeset|proofread|redrawn|scanlated|"
                r"brought\s+to\s+you)\b[^.]{0,40}\bby\b"
                r"|\b(?:www\.|https?://|discord\.gg)|\.com\b",
                _src_text, re.I))
            _skip_sentence = (
                it.kind == "skip" and not _is_wm and not _is_credit
                and len(_word_tokens) >= 3
                and sum(len(t) for t in _word_tokens) >= 12
            )
            _bubble_translatable = (
                (_is_bubble and it.kind in ("sfx", "title", "skip") and not _is_wm)
                or _skip_sentence
            )
            # SFX is reader content: it joins Pass 2 bubble or not
            # (Academy ch5: 21/30 SFX silently preserved blank). Title/
            # skip keep the bubble gate; a watermark read tagged sfx is
            # credit matter and stays out (collect preserves it raw).
            if (it.kind in ("title", "skip") and not _bubble_translatable) or not it.raw_text:
                continue
            if it.kind == "sfx" and _is_wm:
                continue
            if is_verbatim_non_translatable(it.raw_text):
                it.vi_text = it.raw_text
                it.vi_before_qa = it.raw_text
                continue
            line_entry: dict[str, Any] = {
                "id": it.seq,
                "src": it.raw_text,
                "kind": it.kind,
                "spk": it.spk,
                "to": it.to,
                "max_chars": effective_char_budget(it.char_budget, it.raw_text),
            }
            ocr_txt = str(it.ocr_text or "").strip()
            if ocr_txt and _norm_ocr_re.sub("", ocr_txt.lower()) != _norm_ocr_re.sub("", it.raw_text.lower()):
                line_entry["ocr"] = ocr_txt
            script_lines.append(line_entry)

        setting_out = str(existing_setting or "").strip()
        trans_by_id: dict[int, str] = {}
        # Restore Pass 2 progress persisted by a previous (crashed) run:
        # finished translations and the context accumulated alongside them.
        saved_p2 = state.get("pass2_by_id")
        if isinstance(saved_p2, dict):
            for k, v in saved_p2.items():
                try:
                    text = v.strip() if isinstance(v, str) else ""
                    if text:
                        trans_by_id[int(k)] = text
                except (TypeError, ValueError):
                    pass
        # A finished translation survives a lane swap only when the script
        # line it was translated from is unchanged.  New checkpoints prove
        # that per line with script hashes; legacy checkpoints (no hashes)
        # keep translations only when both pass fingerprints still match.
        script_hashes = {line["id"]: _script_line_hash(line) for line in script_lines}
        saved_hashes = state.get("pass2_script_hashes")
        if isinstance(saved_hashes, dict) and saved_hashes:
            trans_by_id = {
                seq: text for seq, text in trans_by_id.items()
                if str(saved_hashes.get(str(seq)) or "") == script_hashes.get(seq)
            }
        elif not ((pass1_ok or state_fresh) and pass2_route_ok):
            trans_by_id = {}
        pass2_route_by_id: dict[int, dict[str, Any]] = {}
        saved_p2_routes = state.get("pass2_route_by_id")
        if isinstance(saved_p2_routes, dict):
            for k, v in saved_p2_routes.items():
                try:
                    seq = int(k)
                    if seq in trans_by_id and isinstance(v, dict):
                        pass2_route_by_id[seq] = dict(v)
                except (TypeError, ValueError):
                    pass
        # Pass 2 context (setting/cast/glossary) is script-derived: keep it
        # across a text-lane swap, drop it when the vision lane re-read the
        # chapter and no translation survived the hash filter.
        keep_pass2_context = pass1_ok or state_fresh or bool(trans_by_id)
        if keep_pass2_context and str(state.get("pass2_setting") or "").strip():
            setting_out = str(state["pass2_setting"]).strip()
        if keep_pass2_context:
            for state_key, target in (
                ("pass2_characters", known_characters),
                ("pass2_address", known_address),
                ("pass2_glossary", known_glossary),
            ):
                saved_ctx = state.get(state_key)
                if isinstance(saved_ctx, dict):
                    for k, v in saved_ctx.items():
                        if str(k).strip() and str(v).strip():
                            target[str(k).strip()] = str(v).strip()

        def _persist_pass2() -> None:
            state["pass2_by_id"] = {str(k): v for k, v in trans_by_id.items()}
            state["pass2_script_hashes"] = {
                str(seq): script_hashes[seq] for seq in trans_by_id if seq in script_hashes
            }
            state["pass2_route_by_id"] = {
                str(k): v for k, v in pass2_route_by_id.items() if k in trans_by_id
            }
            state["pass2_setting"] = setting_out
            state["pass2_characters"] = dict(known_characters)
            state["pass2_address"] = dict(known_address)
            state["pass2_glossary"] = dict(known_glossary)
            self._save_state(state)

        self._p2_persist_final = _persist_pass2
        pass2_story_notes = story_notes or ""
        clean_title = str(series_title or "").strip()
        if clean_title and clean_title.lower() not in pass2_story_notes.lower():
            pass2_story_notes = f"Title: {clean_title}" + (f"\n{pass2_story_notes}" if pass2_story_notes else "")

        if script_lines:
            if (
                str(comic_format or "").strip().lower() == "manhwa"
                and str(self.target_lang or "").lower() in {"vi", "vie", "vietnamese"}
                and not parse_genre(genre)
            ):
                saved_genre = parse_genre(state.get("pass2_genre")) if keep_pass2_context else None
                if saved_genre and saved_genre != "manga":
                    genre = saved_genre
                elif not setting_out:
                    classified_genre, g_usages = self._classify_webtoon_genre(
                        script_lines, story_notes, series_title=clean_title
                    )
                    if g_usages:
                        pass2_usage_records.extend(g_usages)
                    if classified_genre:
                        genre = classified_genre
                        state["pass2_genre"] = classified_genre
                        self._save_state(state)
            saved_stable = state.get("pass2_stable_context")
            if keep_pass2_context and isinstance(saved_stable, dict) and saved_stable.get("target_lang"):
                self._stable_pass2_context = {
                    "target_lang": str(saved_stable.get("target_lang") or self.target_lang_name),
                    "story_notes": str(saved_stable.get("story_notes") or ""),
                    "setting": str(saved_stable.get("setting") or ""),
                    "characters": dict(saved_stable.get("characters") or {}),
                    "address": dict(saved_stable.get("address") or {}),
                    "glossary": dict(saved_stable.get("glossary") or {}),
                }
            else:
                self._stable_pass2_context = {
                    "target_lang": self.target_lang_name,
                    "story_notes": pass2_story_notes,
                    "setting": setting_out,
                    "characters": dict(known_characters),
                    "address": dict(known_address),
                    "glossary": dict(known_glossary),
                }
                state["pass2_stable_context"] = copy.deepcopy(self._stable_pass2_context)
                _persist_pass2()
            self._last_sent_pass2_ctx = copy.deepcopy(self._stable_pass2_context)
            # P2-10 semantic cache: lines whose translation inputs are
            # unchanged since a previous run are restored without an AI
            # call. The context digest covers the stable Pass 2 context
            # (setting/cast/address/glossary incl. series memory, story
            # notes); glossary or model changes miss by construction.
            # Chunk-context entries restore the context a cached chunk
            # established, so skipping a chunk does not lose its learning.
            _tcache = get_translation_cache()
            _p2_ctx_digest = _semantic_context_digest(self._stable_pass2_context)
            _p2_model_id = self._text_route_model_id()
            _p2_prompt_version = self._pass2_prompt_version(genre, comic_format)
            _line_by_id = {line["id"]: line for line in script_lines}
            _p2_line_keys = {
                line["id"]: self._pass2_line_key(line, _p2_ctx_digest, _p2_model_id, genre, comic_format)
                for line in script_lines
            }

            def _p2_range_context_key(range_lines: list[dict[str, Any]]) -> str:
                return chunk_context_key(
                    item_keys=[_p2_line_keys[line["id"]] for line in range_lines],
                    context_digest=_p2_ctx_digest,
                    prompt_version=_p2_prompt_version,
                    model=_p2_model_id,
                )

            def _p2_apply_chunk_context(updates: dict[str, Any]) -> None:
                nonlocal setting_out
                new_setting = str(updates.get("setting") or "").strip()
                if new_setting and not setting_out:
                    setting_out = new_setting
                for name, target in (
                    ("characters", known_characters),
                    ("address_matrix", known_address),
                    ("glossary", known_glossary),
                ):
                    added = updates.get(name)
                    if isinstance(added, dict):
                        for k, v in added.items():
                            if str(k).strip() and str(v).strip():
                                target[str(k).strip()] = str(v).strip()

            def _p2_store_translations(parsed: dict[int, str]) -> None:
                # exposed for the post-glossary-enforce re-store (bug12)
                self._p2_store_final = _p2_store_translations
                if _tcache is None or not parsed:
                    return
                try:
                    produced = self._produced_model_id()
                    route_info = self._last_route_info()
                    for seq, text in parsed.items():
                        line = _line_by_id.get(seq)
                        if line is not None:
                            _tcache.put(
                                self._pass2_line_key(line, _p2_ctx_digest, produced, genre, comic_format),
                                text, route=route_info,
                            )
                except Exception:
                    pass  # cache trouble never fails a translation

            if _tcache is not None:
                try:
                    _cache_allowed: set[str] = set()
                    for _d in (known_glossary, known_characters):
                        if isinstance(_d, dict):
                            for _k, _v in _d.items():
                                if str(_k or "").strip():
                                    _cache_allowed.add(str(_k).strip())
                                if str(_v or "").strip():
                                    _cache_allowed.add(str(_v).strip())
                    for line in script_lines:
                        seq = line["id"]
                        if seq in trans_by_id:
                            continue
                        hit = _tcache.get(_p2_line_keys[seq])
                        if hit is not None and not _translation_needs_repair(
                                hit["translation"],
                                str(line.get("src") or ""),
                                self.target_lang,
                                allowed_terms=_cache_allowed or None):
                            trans_by_id[seq] = hit["translation"]
                            route = hit.get("route")
                            if isinstance(route, dict) and route.get("model"):
                                pass2_route_by_id[seq] = route
                except Exception:
                    pass

            pass2_chunk_count = max(1, (len(script_lines) + PASS2_CHUNK_SIZE - 1) // PASS2_CHUNK_SIZE)
            if self.session_mode:
                self._emit_progress(
                    0,
                    pass2_chunk_count + 1,
                    f"Reader-First Pass 2: đang dịch {len(script_lines)} câu...",
                )
            else:
                self._emit_progress(
                    max(1, len(sheet_batches)),
                    max(2, len(sheet_batches) + 1),
                    f"Reader-First Pass 2: đang dịch {len(script_lines)} câu...",
                )
            pass2_history: list[dict[str, Any]] = []
            if self.session_mode:
                # Do NOT seed Pass 2 with the archived Pass-1 transcript:
                # script_lines already carry src/kind/spk/to per line and
                # the stable context carries setting/cast/address/
                # glossary, so the transcript was pure duplication resent
                # on every chunk (Grand Duke: ~10k uncached tokens on
                # chunk 1 + ~70k prompt/chapter).  Chunk appends below
                # still give append-only prefix-cache continuity.
                pass2_history.append({"role": "system", "content": self._build_pass2_system_prompt(session=False)})
            for start in range(0, len(script_lines), PASS2_CHUNK_SIZE):
                range_lines = script_lines[start : start + PASS2_CHUNK_SIZE]
                chunk = [line for line in range_lines if line["id"] not in trans_by_id]
                if not chunk:
                    # Fully restored range (checkpoint and/or semantic
                    # cache): replay the context this range established in
                    # the run that produced it, when cached.
                    if _tcache is not None:
                        try:
                            cached_ctx = _tcache.get_chunk_context(
                                _p2_range_context_key(range_lines)
                            )
                            if cached_ctx:
                                _p2_apply_chunk_context(cached_ctx)
                        except Exception:
                            pass
                    continue
                _pre_setting = setting_out
                _pre_characters = dict(known_characters)
                _pre_address = dict(known_address)
                _pre_glossary = dict(known_glossary)
                try:
                    res, chunk_usages = self._translate_chunk_resilient(
                        chunk,
                        history=pass2_history,
                        story_notes=story_notes,
                        existing_setting=setting_out or existing_setting,
                        known_characters=known_characters,
                        known_address=known_address,
                        known_glossary=known_glossary,
                        genre=genre,
                        comic_format=comic_format,
                    )
                    pass2_usage_records.extend(chunk_usages)
                    if str(res.get("setting") or "").strip() and not setting_out:
                        setting_out = str(res["setting"]).strip()
                    if isinstance(res.get("characters"), dict):
                        for k, v in res["characters"].items():
                            if str(k).strip() and str(v).strip():
                                known_characters[str(k).strip()] = str(v).strip()
                    if isinstance(res.get("address_matrix"), dict):
                        for k, v in res["address_matrix"].items():
                            if str(k).strip() and str(v).strip():
                                known_address[normalize_speaker_pair(k)] = str(v).strip()
                    if isinstance(res.get("glossary"), dict):
                        for k, v in res["glossary"].items():
                            if str(k).strip() and str(v).strip():
                                known_glossary[str(k).strip()] = str(v).strip()
                    parsed_trans = _parse_translations(res)
                    trans_by_id.update(parsed_trans)
                    route_info = self._last_route_info()
                    if route_info:
                        for seq in parsed_trans:
                            pass2_route_by_id[seq] = route_info
                    _p2_store_translations(parsed_trans)
                    if _tcache is not None:
                        try:
                            _tcache.put_chunk_context(
                                _p2_range_context_key(range_lines),
                                {
                                    "setting": setting_out if setting_out != _pre_setting else "",
                                    "characters": {
                                        k: v for k, v in known_characters.items()
                                        if _pre_characters.get(k) != v
                                    },
                                    "address_matrix": {
                                        k: v for k, v in known_address.items()
                                        if _pre_address.get(k) != v
                                    },
                                    "glossary": {
                                        k: v for k, v in known_glossary.items()
                                        if _pre_glossary.get(k) != v
                                    },
                                },
                            )
                        except Exception:
                            pass
                    # Persist after every chunk: a death mid-Pass-2 must
                    # not re-translate finished chunks on resume.
                    _persist_pass2()
                except Exception as exc:
                    errors.append(f"Reader-First Pass 2 chunk {start // PASS2_CHUNK_SIZE + 1}: {str(exc)[:180]}")

            # Rescue missing translations at shrinking chunk sizes down
            # to per-line calls. The old single bounded round at full
            # chunk size turned a transient provider 524 / model omission
            # into permanently untranslated dialogue (Genius ch1 18 lines,
            # ch3 5 lines); there is no round cap here, only smaller
            # chunks until every line has had a single-line attempt.
            for rescue_size in (PASS2_CHUNK_SIZE, 10, 3, 1):
                missed_lines = [line for line in script_lines if line["id"] not in trans_by_id]
                if not missed_lines:
                    break
                for rstart in range(0, len(missed_lines), rescue_size):
                    rchunk = missed_lines[rstart : rstart + rescue_size]
                    try:
                        rescue_res, rescue_usages = self._translate_chunk_resilient(
                            rchunk,
                            history=pass2_history,
                            story_notes=story_notes,
                            existing_setting=setting_out or existing_setting,
                            known_characters=known_characters,
                            known_address=known_address,
                            known_glossary=known_glossary,
                            genre=genre,
                            comic_format=comic_format,
                        )
                        pass2_usage_records.extend(rescue_usages)
                        parsed_rescue = _parse_translations(rescue_res)
                        trans_by_id.update(parsed_rescue)
                        route_info = self._last_route_info()
                        if route_info:
                            for seq in parsed_rescue:
                                pass2_route_by_id[seq] = route_info
                        _p2_store_translations(parsed_rescue)
                        _persist_pass2()
                    except Exception as exc:
                        errors.append(f"Reader-First Pass 2 rescue size={rescue_size}: {str(exc)[:180]}")

            # Rescue exhaustion must surface: a line still untranslated
            # after per-line rescue is a named error (and therefore a
            # finish blocker), never a silently blank speech bubble.
            still_missing = [line["id"] for line in script_lines if line["id"] not in trans_by_id]
            if still_missing:
                errors.append(
                    "Reader-First Pass 2: "
                    f"{len(still_missing)} line(s) untranslated after rescue "
                    f"(seq {', '.join(str(seq) for seq in still_missing[:12])})"
                )

        speaker_map: dict[str, str] = {}
        _enforced_changed: dict[int, str] = {}
        for it in items:
            if it.seq in trans_by_id:
                # Deterministic glossary spelling (diacritics) over every
                # source: fresh, cached, restored, and glossary terms
                # learned later in the same chapter.
                _before_enforce = trans_by_id[it.seq]
                it.vi_text = enforce_glossary_diacritics(
                    _before_enforce, str(it.raw_text or ""), known_glossary)
                trans_by_id[it.seq] = it.vi_text
                if it.vi_text != _before_enforce:
                    _enforced_changed[it.seq] = it.vi_text
                it.vi_before_qa = it.vi_text
            if it.spk and it.spk != "?":
                speaker_map[str(it.seq)] = it.spk
        # Bug12: cache/checkpoint stored the PRE-enforce spelling; re-store
        # enforced text so a rerun replays the corrected glossary form
        # instead of re-serving (and re-fixing) the diacritic-dropped one.
        if _enforced_changed:
            _store_final = getattr(self, "_p2_store_final", None)
            if callable(_store_final):
                _store_final(_enforced_changed)
            _persist_final = getattr(self, "_p2_persist_final", None)
            if callable(_persist_final):
                try:
                    _persist_final()
                except Exception:
                    pass

        wall_s = round(time.time() - t_start, 2)
        prompt_cache = prompt_cache_report_from_stage_usages(
            {"pass1": pass1_usage_records, "pass2": pass2_usage_records}
        )
        pass1_batches = session_turn_count if self.session_mode else len(sheet_batches)
        logger.info(
            "Reader-First finished: items={} translated={}/{} {}={} wall={}s errors={}",
            len(items),
            len(trans_by_id),
            len(script_lines),
            "turns" if self.session_mode else "sheets",
            pass1_batches,
            wall_s,
            len(errors),
        )
        self._expire_state_after_success(errors)
        route_provenance: dict[str, dict[str, Any]] = {}
        for it in items:
            entry: dict[str, Any] = {}
            if it.seq in pass1_route_by_seq:
                entry["vision"] = pass1_route_by_seq[it.seq]
            if it.seq in pass2_route_by_id:
                entry["text"] = pass2_route_by_id[it.seq]
            if entry:
                route_provenance[str(it.seq)] = entry
        return WaterfallResult(
            setting=setting_out,
            director={
                "setting": setting_out,
                "characters": known_characters,
                "address_matrix": known_address,
                "glossary": known_glossary,
                "speaker_map": speaker_map,
            },
            peek_pages=[],
            items=items,
            applied_fixes={},
            dropped_by_page=dropped_map,
            stage_stats={
                "reader_first": {
                    "session_mode": self.session_mode,
                    "sheets": pass1_batches,
                    "script_lines": len(script_lines),
                    "translated": len(trans_by_id),
                    "wall_s": wall_s,
                    "pass1_items": len(items),
                    "pass1_read": sum(1 for it in items if it.seq in pass1_by_seq),
                    "pass1_recall": round(
                        sum(1 for it in items if it.seq in pass1_by_seq) / len(items), 4
                    ) if items else None,
                    "pass1_missing_after_rescue": sum(
                        1 for it in items
                        if it.seq not in pass1_by_seq and not is_verbatim_non_translatable(it.ocr_text)
                    ),
                    "pass2_translated": len(trans_by_id),
                    "pass2_missing_after_rescue": sum(
                        1 for line in script_lines if line["id"] not in trans_by_id
                    ),
                    "pass2_total": len(script_lines),
                    "routes": self.lane_router.snapshot(),
                    "pass1_route_lines": len(pass1_route_by_seq),
                    "pass2_route_lines": len(pass2_route_by_id),
                    "code_1_flags": list(getattr(self, "_code_1_flags", [])),
                    "pass2_raw_chunks": list(getattr(self, "_pass2_raw_chunks", [])),
                }
            },
            prompt_cache=prompt_cache,
            errors=errors,
            route_provenance=route_provenance,
            blockers=list(errors),
        )
