"""Pass 1 (Visual Reading) — pixel-budget turn packing, Chaos 3-slot transcript, and crop-strip rescue."""
from __future__ import annotations

import base64
import json
import os
from typing import Any

import cv2
import numpy as np

from app.api_proxy import ImageLimitExceeded
from app.logging_config import logger
from app.translation.lane_routing import VISION
from app.translation.prompts import NON_STORY_SKIP_TAXONOMY, UNTRUSTED_DATA_RULE
from app.translation.types import VALID_L1_KINDS, WaterfallItem

PAGES_PER_SHEET = 4
SESSION_PAGES_PER_TURN = max(1, int(os.getenv("MANGA_PASS1_PAGES_PER_TURN", "3") or 3))
PASS1_MAX_PIXELS_PER_TURN = max(
    250_000, int(os.getenv("MANGA_PASS1_MAX_PIXELS_PER_TURN", "9000000") or 9000000)
)
SESSION_MAX_ARCHIVED_TURNS = 40
SESSION_EPOCH_TURNS = max(2, int(os.getenv("MANGA_PASS1_EPOCH_TURNS", "8") or 8))
SESSION_EPOCH_SEED_TURNS = 2
PASS1_COMPACT_CHARS = max(4_000, int(os.getenv("MANGA_PASS1_COMPACT_CHARS", "48000") or 48000))
NO_CACHE_KEEP_TURNS = 1
RESCUE_STRIP_MAX_H = 8192

def _format_pass1_turn_block(turn_rec: dict[str, Any]) -> str:
    """Render one completed Pass-1 turn compactly for the append-only transcript."""
    t_no = turn_rec.get("turn")
    header = f'<turn n="{t_no}">' if isinstance(t_no, int) else "<turn>"
    raw_asst = str(turn_rec.get("assistant") or "").strip()
    lines: list[str] = [header]
    parsed_items: list[dict[str, Any]] = []
    if raw_asst:
        try:
            obj = json.loads(raw_asst)
            if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                parsed_items = [r for r in obj["items"] if isinstance(r, dict)]
        except Exception:
            parsed_items = []
    if parsed_items:
        for r in parsed_items:
            seq = r.get("id", "?")
            kind = str(r.get("kind") or "speech").strip()
            spk = str(r.get("spk") or "?").strip()
            to = str(r.get("to") or "?").strip()
            src = str(r.get("src") or "").replace("\n", "\\n").strip()
            lines.append(f"#{seq}[{kind}] {spk}->{to}: {src}")
    elif raw_asst:
        lines.append(raw_asst[:2000])
    lines.append("</turn>")
    return "\n".join(lines)



def _build_pass1_transcript_packet(
    window: list[dict[str, Any]],
    *,
    cast_registry: str = "",
) -> str:
    """Chaos-style single append-only user packet for Pass-1 history.

    No volatile closing tag at the end: appending the next completed <turn>
    produces a strict byte-identical prefix of the previous turn's packet.
    """
    parts = [
        "<chapter_transcript>",
        "Completed earlier reading turns (oldest first; images archived, data only). "
        "Reuse established character labels exactly.",
    ]
    if cast_registry:
        parts.append(cast_registry)
    for rec in window:
        parts.append(_format_pass1_turn_block(rec))
    return "\n".join(parts)



def _pack_pass1_turn_groups(
    ordered_pages: list[int],
    pages_map: dict[int, list[WaterfallItem]],
    pass1_by_seq: dict[int, dict[str, Any]],
    image_loader: Callable[[int], np.ndarray | None],
    *,
    max_pages: int = SESSION_PAGES_PER_TURN,
    max_pixels: int = PASS1_MAX_PIXELS_PER_TURN,
) -> list[tuple[list[int], dict[int, np.ndarray]]]:
    """Group Pass-1 pages into turns respecting both max_pages and max_pixels.

    Pages already completely restored in ``pass1_by_seq`` are skipped without
    loading their images; surviving pages are packed so high-resolution
    manga/webtoon pages never stack into 36-48k-token bursts.
    """
    groups: list[tuple[list[int], dict[int, np.ndarray]]] = []
    cur_pages: list[int] = []
    cur_imgs: dict[int, np.ndarray] = {}
    cur_pixels = 0
    for pi in ordered_pages:
        p_items = pages_map[pi]
        if p_items and all(it.seq in pass1_by_seq for it in p_items):
            if cur_pages:
                groups.append((cur_pages, cur_imgs))
                cur_pages, cur_imgs, cur_pixels = [], {}, 0
            continue
        im = image_loader(pi)
        if im is None:
            continue
        h_im, w_im = im.shape[:2]
        px = int(h_im) * int(w_im)
        if cur_pages and (len(cur_pages) >= max_pages or cur_pixels + px > max_pixels):
            groups.append((cur_pages, cur_imgs))
            cur_pages, cur_imgs, cur_pixels = [], {}, 0
        cur_pages.append(pi)
        cur_imgs[pi] = im
        cur_pixels += px
    if cur_pages:
        groups.append((cur_pages, cur_imgs))
    return groups



def _pass1_history_window(
    archived_turns: list[dict[str, Any]],
    turn_idx: int,
    *,
    epoch_start: int | None = None,
) -> list[dict[str, Any]]:
    """Archived turns to carry into Pass1 turn ``turn_idx`` (1-based).

    Epoch blocks of SESSION_EPOCH_TURNS: inside an epoch, carry the
    seed pair from the previous epoch plus this epoch's turns so far;
    older transcript is dropped (cast labels ride the registry line
    injected at the epoch's first turn).
    """
    if epoch_start is None:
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

    placed_badges: list[tuple[int, int, int, int]] = []
    for it in page_items:
        r = it.region
        x1 = max(0, min(tw - 1, int(round(r["x1"]))))
        y1 = max(0, min(th - 1, int(round(r["y1"])) + header_h))
        x2 = max(x1 + 2, min(tw, int(round(r["x2"]))))
        y2 = max(y1 + 2, min(th, int(round(r["y2"])) + header_h))
        cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 0, 235), 2)
        label = str(it.seq)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        bw, bh = lw + 10, lh + 8
        # Default above top-left; if that collides with an earlier badge, shift inside top-left or top-right.
        candidates = [
            (x1, max(header_h, y1 - bh)),
            (x1, min(th - bh, y1 + 2)),
            (max(0, x2 - bw), max(header_h, y1 - bh)),
        ]
        bx1, by1 = candidates[0]
        for cx, cy in candidates:
            cx2, cy2 = min(tw, cx + bw), min(th, cy + bh)
            if not any(cx < px2 and px1 < cx2 and cy < py2 and py1 < cy2 for px1, py1, px2, py2 in placed_badges):
                bx1, by1 = cx, cy
                break
        bx2, by2 = min(tw, bx1 + bw), min(th, by1 + bh)
        placed_badges.append((bx1, by1, bx2, by2))
        cv2.rectangle(tile, (bx1, by1), (bx2, by2), (0, 0, 220), -1)
        cv2.putText(tile, label, (bx1 + 5, by2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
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



class Pass1Mixin:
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
            "- `title`: ONLY standalone series logo / chapter title cards outside speech balloons (preserve original art, do not translate). Any text inside a speech/thought/black balloon (even large dramatic closing lines) MUST be `speech`/`shout`/`thought`, NEVER `title`.\n"
            "- `sfx`: standalone sound effects drawn on art (preserved untouched as original art, NOT translated). Spoken cries inside speech/shout bubbles are `speech` or `shout`, NOT `sfx`.\n"
            f"- `skip`: {NON_STORY_SKIP_TAXONOMY}. If a numbered box contains NO real text (only artwork, eyes, faces, or background), return `id | skip | - -> - | ` with EMPTY `src` — NEVER write bracketed image descriptions like `[eyes]`.\n"
            "- If the image has clean-up errors (leftover text/ghosting) or is blurry/hard to read, still read everything, then add a standalone line `[code 1]` at the very end.\n"
            "Return ONLY one line per box (no JSON, no markdown, no extra prose):\n"
            "id | kind | spk -> to | src\n"
            "Example:\n"
            "1 | speech | Guard -> Lin | Stop right there!\n"
            "2 | sfx | - -> - | WHOOSH"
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


    def _read_session_turn(
        self,
        page_units: list[tuple[str, list[WaterfallItem]]],
        *,
        turn_idx: int,
        total_turns: int,
        session_history: list[dict[str, Any]],
        cast_registry: str = "",
        transcript_packet: str = "",
    ) -> tuple[list[dict[str, Any]], str, str, dict[str, Any], dict[str, Any] | None]:
        """Read one Pass-1 batch using Chaos 3-slot layout, splitting if provider caps images.

        Slot 0 (system): frozen static instructions.
        Slot 1 (user, optional): single append-only <chapter_transcript> text block.
        Slot 2 (user, volatile tail): current turn text + page images only.
        """
        self._check_cancel()

        def _build_messages(
            base_history: list[dict[str, Any]],
            packet: str,
            content: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            msgs = list(base_history)
            if packet:
                msgs.append({"role": "user", "content": packet})
            msgs.append({"role": "user", "content": content})
            return msgs

        def _call_units(
            units: list[tuple[str, list[WaterfallItem]]],
            base_history: list[dict[str, Any]],
            packet: str,
        ) -> tuple[list[dict[str, Any]], str, str, dict[str, Any], dict[str, Any] | None]:
            batch_items = [it for _b64, items_ in units for it in items_]
            ids = [it.seq for it in batch_items]
            user_text = (
                f"Reading turn {turn_idx}/{total_turns}. Expected box IDs: {ids}."
                + self._detector_hints_suffix(batch_items)
                + (f" {cast_registry}" if (cast_registry and not packet) else "")
            )
            content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for b64, _items in units:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
            messages = _build_messages(base_history, packet, content)
            from app.translation.flat_format import parse_pass1_flat_lines
            from app.translation.token_budget import OutputTruncated

            expected_set = set(ids)
            effort = self._reasoning_effort_for_stage("l1_read")
            try:
                data, raw_text, usage, _ = self._call_chat_json(
                    messages,
                    reasoning_effort=effort,
                    max_tokens=65536,
                    reasoning_max_tokens=None,
                    stage_tag="l1_read",
                    json_mode=False,
                    parse_fn=lambda txt, truncated=False: parse_pass1_flat_lines(
                        txt, allowed_ids=expected_set, truncated=truncated
                    ),
                )
            except OutputTruncated:
                if effort == "none":
                    raise
                logger.warning(
                    "Reader-First Pass 1 turn {} hit finish_reason=length with reasoning={}; retrying with reasoning=none",
                    turn_idx, effort,
                )
                data, raw_text, usage, _ = self._call_chat_json(
                    messages,
                    reasoning_effort="none",
                    max_tokens=16384,
                    reasoning_max_tokens=None,
                    stage_tag="l1_read",
                    json_mode=False,
                    parse_fn=lambda txt, truncated=False: parse_pass1_flat_lines(
                        txt, allowed_ids=expected_set, truncated=truncated
                    ),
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
                return _call_units(page_units, session_history, transcript_packet)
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
        local_packet = transcript_packet
        last_route: dict[str, Any] | None = None
        for start in range(0, len(page_units), cap):
            chunk_units = page_units[start : start + cap]
            rows, u_txt, a_txt, usage, route_info = _call_units(chunk_units, session_history, local_packet)
            all_rows.extend(rows)
            if usage:
                usages.append(usage)
            if route_info:
                last_route = route_info
            sub_block = _format_pass1_turn_block({"user": u_txt, "assistant": a_txt})
            local_packet = (
                f"{local_packet}\n{sub_block}"
                if local_packet
                else _build_pass1_transcript_packet(
                    [{"user": u_txt, "assistant": a_txt}],
                    cast_registry=cast_registry,
                )
            )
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
        from app.translation.flat_format import parse_pass1_flat_lines

        expected_set = set(ids)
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
            max_tokens=65536,
            reasoning_max_tokens=None,
            stage_tag="l1_read",
            json_mode=False,
            parse_fn=lambda txt, truncated=False: parse_pass1_flat_lines(
                txt, allowed_ids=expected_set, truncated=truncated
            ),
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
            "Return ONLY one line per box (no JSON, no markdown): id | kind | spk -> to | src"
        )
        user_text = f"Expected box IDs: {ids}."
        from app.translation.flat_format import parse_pass1_flat_lines
        from app.translation.token_budget import OutputTruncated

        expected_set = set(ids)
        effort = self._reasoning_effort_for_stage("l1_read")
        rescue_msgs = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ]
        try:
            data, _, usage, _ = self._call_chat_json(
                rescue_msgs,
                reasoning_effort=effort,
                max_tokens=65536,
                reasoning_max_tokens=None,
                stage_tag="l1_read",
                json_mode=False,
                parse_fn=lambda txt, truncated=False: parse_pass1_flat_lines(
                    txt, allowed_ids=expected_set, truncated=truncated
                ),
            )
        except OutputTruncated:
            if effort == "none":
                raise
            logger.warning(
                "Reader-First Pass 1 rescue hit finish_reason=length with reasoning={}; retrying with reasoning=none",
                effort,
            )
            data, _, usage, _ = self._call_chat_json(
                rescue_msgs,
                reasoning_effort="none",
                max_tokens=16384,
                reasoning_max_tokens=None,
                stage_tag="l1_read",
                json_mode=False,
                parse_fn=lambda txt, truncated=False: parse_pass1_flat_lines(
                    txt, allowed_ids=expected_set, truncated=truncated
                ),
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

