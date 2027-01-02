"""Checkpoint fingerprint / resume & Pass-2 script builder for Reader-First."""
from __future__ import annotations

import copy
import re
from typing import Any, Callable

from app.ai_mode.pass1_policy import _looks_like_art_text
from app.bubble_evidence import item_has_bubble_evidence
from app.logging_config import logger
from app.translation.session_cache import (
    checkpoint_discard_reason,
    compute_base_content_fingerprint,
    compute_waterfall_fingerprint,
    genre_drift_acceptable,
    route_content_fingerprint,
    setting_drift_acceptable,
)
from app.translation.types import (
    WATERFALL_CHECKPOINT_VERSION,
    WaterfallItem,
    effective_char_budget,
    is_verbatim_non_translatable,
    page_image_digest,
)
from app.ai_mode.checkpoint import is_state_fresh

_NORM_OCR_RE = re.compile(r"[^\w\u00c0-\u1ef9\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]+")


def init_reader_first_checkpoint(
    client,
    items: list[WaterfallItem],
    *,
    image_loader: Callable[[int], Any],
    vision_route,
    text_route,
    story_notes: str,
    existing_setting: str | None,
    genre: str | None,
    comic_format: str,
    series_characters: dict[str, str] | None,
    series_glossary: list[dict[str, str]] | None,
    checkpoint_state: dict[str, Any] | None,
) -> tuple[dict[str, Any], bool, bool, bool]:
    """Compute fingerprints and restore or initialize the Reader-First checkpoint state."""
    image_digests: dict[str, str] = {}
    for page_index in sorted({it.page_index for it in items}):
        try:
            image_digests[str(page_index)] = page_image_digest(image_loader(page_index))
        except Exception:
            image_digests[str(page_index)] = "load-error"

    rf_pass1_prompts = [
        client._reading_guidance(session=False),
        client._reading_guidance(session=True),
        client._build_pass1_system_prompt(session=False),
        client._build_pass1_system_prompt(session=True),
    ]
    rf_pass2_prompts = [
        client._pass2_static_prompt(),
        client._pass2_prompt_version(genre, comic_format),
        client._build_pass2_system_prompt(),
    ]
    fp_common = {
        "genre": genre,
        "comic_format": comic_format,
        "session_mode": client.session_mode,
        "rulebook_include_ingest_rules": False,
    }
    fp_common_p1 = {
        "comic_format": comic_format,
        "session_mode": client.session_mode,
        "rulebook_include_ingest_rules": False,
    }

    fp = compute_waterfall_fingerprint(
        items=items,
        provider_id=vision_route.provider_id,
        model=vision_route.model,
        target_lang=client.target_lang,
        story_notes=story_notes,
        existing_setting=existing_setting,
        series_characters=series_characters,
        series_glossary=series_glossary,
        provider_base=vision_route.provider_base,
        image_digests=image_digests,
        extra_prompts=rf_pass1_prompts + rf_pass2_prompts,
        **fp_common,
    )
    pass1_fp = route_content_fingerprint(
        items=items, route=vision_route, target_lang=client.target_lang,
        story_notes=story_notes, image_digests=image_digests,
        extra_prompts=rf_pass1_prompts, **fp_common_p1,
    )
    pass2_fp = route_content_fingerprint(
        items=items, route=text_route, target_lang=client.target_lang,
        story_notes=story_notes, image_digests=image_digests,
        extra_prompts=rf_pass2_prompts, **fp_common,
    )
    # Content-only base fingerprint (no prompt text): restarting after a
    # prompt/code tweak keeps completed Pass 1 / Pass 2 checkpoint rows.
    base_fp = compute_base_content_fingerprint(
        items=items, target_lang=client.target_lang, story_notes=story_notes,
        image_digests=image_digests,
        extra_prompts=None, **fp_common_p1,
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
    setting_ok = setting_drift_acceptable(checkpoint_state, existing_setting)
    genre_ok = genre_drift_acceptable(checkpoint_state, genre)
    state_fresh = full_fp_match or (
        isinstance(checkpoint_state, dict)
        and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
        and base_ok
        and setting_ok
        and genre_ok
    )
    # Item 57: Pass 1 reads raw pixels/text and does NOT depend on auto-inferred
    # setting/genre. When base content matches, ALWAYS keep Pass 1 rows across restarts
    # and only reset Pass 2 state on setting/genre drift.
    pass1_reusable = (
        isinstance(checkpoint_state, dict)
        and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
        and base_ok
        and bool(checkpoint_state.get("pass1_by_seq"))
    )
    discard = checkpoint_discard_reason(
        checkpoint_state,
        state_fresh=state_fresh or pass1_reusable,
        pass1_ok=pass1_ok,
        full_fp_match=full_fp_match,
        pass2_route_ok=pass2_route_ok,
        base_ok=base_ok,
        setting_ok=setting_ok,
        genre_ok=genre_ok,
    )
    if discard is not None:
        logger.warning(
            "Reader-First checkpoint Pass 1 discarded (re-read required): {}",
            discard,
        )
    if state_fresh:
        state = copy.deepcopy(checkpoint_state)
    elif pass1_reusable:
        state = {
            "version": WATERFALL_CHECKPOINT_VERSION,
            "fingerprint": fp,
            "mode": "reader_first",
            "pass1_done": bool(checkpoint_state.get("pass1_done")),
            "pass1_by_seq": copy.deepcopy(checkpoint_state.get("pass1_by_seq") or {}),
            "pass1_route_by_seq": copy.deepcopy(checkpoint_state.get("pass1_route_by_seq") or {}),
            "pass1_session_turns": copy.deepcopy(checkpoint_state.get("pass1_session_turns") or []),
        }
        logger.info(
            "Reader-First checkpoint kept {} Pass 1 rows despite setting/genre drift (setting_ok={} genre_ok={})",
            len(state["pass1_by_seq"]),
            setting_ok,
            genre_ok,
        )
    else:
        state = {
            "version": WATERFALL_CHECKPOINT_VERSION,
            "fingerprint": fp,
            "mode": "reader_first",
        }
    if discard is not None:
        state["_checkpoint_discard"] = discard
    if state_fresh and not pass1_ok:
        logger.info(
            "Reader-First vision lane changed on resume; keeping {} "
            "Pass 1 rows (same content), reading only missing turns",
            len(state.get("pass1_by_seq") or {}),
        )
    state["fingerprint"] = fp
    state["content_fingerprint"] = pass1_fp
    state["base_content_fingerprint"] = base_fp
    state["pass1_fingerprint"] = pass1_fp
    state["pass2_fingerprint"] = pass2_fp
    state.setdefault("input_setting", existing_setting)
    state.setdefault("input_genre", str(genre or "").strip())
    return state, state_fresh, pass1_ok or pass1_reusable, pass2_route_ok


def build_pass2_script_lines(items: list[WaterfallItem]) -> list[dict[str, Any]]:
    """Filter Pass 1 items into Pass 2 script lines, rescuing mislabeled dialogue."""
    script_lines: list[dict[str, Any]] = []
    for it in items:
        if it.raw_text:
            in_bubble = item_has_bubble_evidence(it)
            if it.kind == "sfx" and (
                not _looks_like_art_text(it.raw_text, "sfx")
                or (in_bubble and bool(re.search(r"[A-Za-zÀ-ỹ]", str(it.raw_text))))
            ):
                it.kind = "speech"
            elif it.kind == "title" and in_bubble:
                it.kind = "speech"
        if it.kind in ("sfx", "title", "skip") or not it.raw_text:
            continue
        src_clean = str(it.raw_text or "").strip()
        if src_clean.startswith("[") and src_clean.endswith("]") and len(src_clean) <= 40:
            it.kind = "skip"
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
        if ocr_txt and _NORM_OCR_RE.sub("", ocr_txt.lower()) != _NORM_OCR_RE.sub("", it.raw_text.lower()):
            line_entry["ocr"] = ocr_txt
        script_lines.append(line_entry)
    return script_lines
