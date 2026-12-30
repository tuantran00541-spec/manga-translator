"""One blocker ledger for every gate (Academy ch1 trace 2026-12-30).

Editorial, finish (I-J1/I-T3/I-R3), render layout, translate/waterfall,
coverage and local QC each re-derived blockers from the manifest with
their own dedup/filter/unit, and the warning summed the counters: ch1
printed 284 for ~96 unique (page, object) problems. This module is the
single counting layer: entries keyed by (page, object/box, root kind),
every existing counter becomes a view over it. Gates still decide what
is a problem; the ledger only decides what is the SAME problem.
"""
from __future__ import annotations

# kind -> root kind. Kinds absent here are their own root.
_ROOT_KIND = {
    "untranslated_object": "missing_translation",
    "untranslated_story_object": "missing_translation",
    "dialogue_missing_translation": "missing_translation",
    "post_inpaint_text_residue": "retained_ink",
    "retained_source_ink": "retained_ink",
    "content_heavy_zero_box": "coverage_unchecked",
    "chapter_coverage_unchecked": "coverage_unchecked",
    "process_required": "page_not_processed",
    "translation_language_unreviewed": "translation_language",
    # Render-layout issue types that finish records as render_fit
    # (manifest_utils.RENDER_FIT_FAILURE_GUARDS): same root, two views.
    "uncleaned_source_box": "render_fit",
    "balloon_overset": "render_fit",
    "placement_overset": "render_fit",
    "below_readable_floor": "render_fit",
    "below_source_floor": "render_fit",
    "skipped_collision": "render_fit",
    "placement_outside_bounds": "render_fit",
    "no_visible_ink": "render_fit",
    "low_render_contrast": "render_fit",
    "placement_unverified": "render_fit",
    "invalid_geometry": "render_fit",
}

# Page-level roots merge regardless of which object a view blamed.
_PAGE_LEVEL_ROOTS = frozenset({"coverage_unchecked", "page_not_processed"})

_POLICY_KINDS = frozenset({"title_policy_pending"})


def _entry_key(page_index, object_id, box_id, root_kind, reason=""):
    if root_kind in _PAGE_LEVEL_ROOTS:
        return (page_index, None, None, root_kind, "")
    if object_id or box_id:
        return (page_index, object_id or None, None if object_id else box_id,
                root_kind, "")
    # Page-level entries without an object (render_stale, stage errors)
    # dedup on kind+reason so distinct failures stay distinct.
    return (page_index, None, None, root_kind, reason)


def build_blocker_ledger(report: dict) -> dict:
    """Merge every report blocker view into unique ledger entries.

    Severity: ``blocker`` counts toward unique_blocker_count;
    ``policy_pending`` (readable title awaiting a lettering policy call)
    and ``queue`` (local-QC pages awaiting disposition) are reported
    separately and never inflate the blocker count.
    """
    report = report if isinstance(report, dict) else {}
    entries: dict[tuple, dict] = {}

    def add(source, kind, page_index, object_id=None, box_id=None,
            reason="", severity="blocker"):
        kind = str(kind or "unknown")
        root = _ROOT_KIND.get(kind, kind)
        if kind in _POLICY_KINDS:
            severity = "policy_pending"
        key = _entry_key(page_index, object_id, box_id, root, str(reason or ""))
        entry = entries.get(key)
        if entry is None:
            entry = {
                "page_index": page_index,
                "object_id": object_id or None,
                "box_id": box_id or None,
                "root_kind": root,
                "kinds": [],
                "sources": [],
                "reasons": [],
                "object_ids": [],
                "severity": severity,
            }
            entries[key] = entry
        if kind not in entry["kinds"]:
            entry["kinds"].append(kind)
        if source not in entry["sources"]:
            entry["sources"].append(source)
        if reason and str(reason) not in entry["reasons"]:
            entry["reasons"].append(str(reason))
        if object_id and str(object_id) not in entry["object_ids"]:
            entry["object_ids"].append(str(object_id))
        if entry["object_id"] is None and object_id:
            entry["object_id"] = str(object_id)
        if entry["box_id"] is None and box_id:
            entry["box_id"] = str(box_id)
        # A real blocker view of the same root outranks queue/policy.
        if severity == "blocker":
            entry["severity"] = "blocker"
        return entry

    for item in report.get("editorial_blocker_details") or []:
        if isinstance(item, dict):
            add("editorial", item.get("kind"), item.get("page_index"),
                item.get("object_id"), item.get("box_id"), item.get("reason"))
    for item in report.get("finish_blockers") or []:
        if isinstance(item, dict):
            add("finish", item.get("kind"), item.get("page_index"),
                item.get("object_id"), item.get("box_id"), item.get("reason"))
    for item in report.get("render_layout_details") or []:
        if not isinstance(item, dict):
            continue
        page = item.get("page")
        page_index = int(page) - 1 if isinstance(page, int) else item.get("page_index")
        # Layout is a view over finish render_fit + uncleaned boxes; the
        # issue_type carries the root, the VN reason is display text.
        add("layout", item.get("issue_type") or "render_layout", page_index,
            item.get("id") or item.get("object_id"), None, item.get("reason"))
    # render_fit_blockers is a counter derived FROM finish render_fit
    # entries (job_rendering finish): a view, never an extra entry.
    for message in report.get("translate_errors") or []:
        add("translate", "translate_error", None, reason=str(message))
    seen_waterfall = set()
    for message in report.get("waterfall_blockers") or []:
        if str(message) in seen_waterfall:
            continue
        seen_waterfall.add(str(message))
        add("waterfall", "waterfall_blocker", None, reason=str(message))
    for key in ("clean_errors", "qc_errors", "render_errors"):
        for message in report.get(key) or []:
            add(key, key[:-1] if key.endswith("s") else key, None,
                reason=str(message))
    for slice_number in report.get("chapter_unchecked_slices") or []:
        if isinstance(slice_number, int):
            add("coverage", "chapter_coverage_unchecked", slice_number - 1)
    for slice_number in report.get("chapter_recovery_pending") or []:
        if isinstance(slice_number, int):
            add("recovery", "chapter_recovery_pending", slice_number - 1)
    for slice_number in report.get("chapter_local_qc_pending") or []:
        if isinstance(slice_number, int):
            add("local_qc", "local_qc_pending", slice_number - 1, severity="queue")

    ordered = sorted(
        entries.values(),
        key=lambda e: (e["page_index"] is None, e["page_index"] or 0,
                       e["root_kind"], e["object_id"] or ""),
    )
    by_root: dict[str, int] = {}
    for entry in ordered:
        if entry["severity"] == "blocker":
            by_root[entry["root_kind"]] = by_root.get(entry["root_kind"], 0) + 1
    return {
        "entries": ordered,
        "unique_blocker_count": sum(1 for e in ordered if e["severity"] == "blocker"),
        "policy_pending_count": sum(1 for e in ordered if e["severity"] == "policy_pending"),
        "queue_count": sum(1 for e in ordered if e["severity"] == "queue"),
        "by_root_kind": dict(sorted(by_root.items())),
    }
