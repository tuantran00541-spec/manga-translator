"""Tool schemas for the postprocess repair tools.

Split out of postprocess_tools.py (deslop long-file ratchet): the
schema definitions are pure data + two small builders, shared with
the agent bridge so both tool surfaces close schemas the same way.
"""
from __future__ import annotations

from typing import Any

from app.ai_mode.postprocess_compare import COMPARE_MAX_REGIONS



# Single source of truth for tool descriptions shared between AI Mode loop and app_bridge.
POSTPROCESS_TOOL_DOCS: dict[str, str] = {
    "inspect_page_comparison": (
        "ONE look that suffices to decide: returns an Original|Clean|Rendered comparison of the "
        "page's flagged regions at readable scale (highest priority first — render-skipped and "
        f"render-failure regions before residue — up to {COMPARE_MAX_REGIONS} regions; the result reports total_regions "
        "and omitted_regions and lists any omitted regions, which a focused region/obj_id/box_index "
        "call inspects uncapped), together with each shown region's translation, detection boxes, "
        "and defect flags. "
        "Tall stacks and long slices arrive as several comparison parts (crop_paths) so panels "
        "stay readable — view every part sent before deciding; if image_parts_partial is true, "
        "the unsent parts are named in unsent_crop_paths. "
        "After this call, either call the matching repair tool or reply NO_DEFECTS_VERIFIED — "
        "do not inspect repeatedly."
    ),
    "clean_region": (
        "Clean/inpaint leftover text residue, incomplete erasure, or missed ink in rectangular regions, "
        "or revert manual clean edits. Modes: 'standard' (smart-fill/screentone/lama), 'lama' (force LaMa), "
        "'ai' (Hybrid Clean API when enabled by user with remaining chapter quota), or 'reset' (revert manual clean)."
    ),
    "preserve_region": (
        "Manage preserve_regions or restore raw pixels (e.g. over-cleaned SFX/artwork or mistakenly locked bubbles). "
        "action='add': lock preserve_regions, restore raw pixels, and re-inpaint adjacent boxes; "
        "action='remove': remove matching preserve_regions and re-inpaint freed clean boxes; "
        "action='clear': clear all preserve_regions and re-inpaint; "
        "action='restore_only': restore raw pixels without locking preserve_regions."
    ),
    "edit_box": (
        "Add missed detection boxes (action='add' with region/regions), resize a box (action='resize' with box_index + region), "
        "or remove a false-positive box (action='remove' with box_index); automatically re-inpaints and syncs text objects."
    ),
    "edit_text_layout": (
        "Create, update (region, shape, translation, style, font_selection_mode), or delete a text object "
        "to fix tiny/overset text, off-center placement, alignment, duplicates, or missing bubbles. Set rerender=true to re-render immediately."
    ),
    "skip_pages": (
        "Mark or unmark credit/ad/cover/textless slices (page_indices + skipped boolean, both required) so non-story pages are skipped. "
        "Reversible: boxes/clean are preserved and backed up, so skipped=false restores the page as it was."
    ),
}

def _region_schema() -> dict[str, Any]:
    """One region object. All four corners required: live runs showed models
    omitting x2 when the schema left corners optional, then looping on the
    handler error. Fresh dict per call so schemas never share mutable state."""
    return {
        "type": "object",
        "required": ["x1", "y1", "x2", "y2"],
        "additionalProperties": False,
        "properties": {
            "x1": {"type": "integer"}, "y1": {"type": "integer"},
            "x2": {"type": "integer"}, "y2": {"type": "integer"},
        },
    }


def close_object_schemas(node: Any) -> Any:
    """Set additionalProperties=False on every object schema that declares
    properties, recursively. Property-less objects (free-form `style`) stay
    open. Shared with the agent bridge so both tool surfaces close the same way."""
    if isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            node.setdefault("additionalProperties", False)
        for value in node.values():
            close_object_schemas(value)
    elif isinstance(node, list):
        for value in node:
            close_object_schemas(value)
    return node


POSTPROCESS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_page_comparison",
            "description": POSTPROCESS_TOOL_DOCS["inspect_page_comparison"],
            "parameters": {
                "type": "object",
                "required": ["page_index"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "obj_id": {"type": "string"},
                    "box_index": {"type": "integer"},
                    "region": _region_schema(),
                    "pad": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clean_region",
            "description": POSTPROCESS_TOOL_DOCS["clean_region"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "mode"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["standard", "lama", "ai", "reset"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                    "provider_id": {"type": "string"},
                    "model": {"type": "string"},
                    "quality": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "preserve_region",
            "description": POSTPROCESS_TOOL_DOCS["preserve_region"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "remove", "clear", "restore_only"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_box",
            "description": POSTPROCESS_TOOL_DOCS["edit_box"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "resize", "remove"]},
                    "box_index": {"type": "integer"},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_text_layout",
            "description": POSTPROCESS_TOOL_DOCS["edit_text_layout"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["create", "update", "delete"]},
                    "obj_id": {"type": "string"},
                    "shape": {"type": "string", "enum": ["rectangle", "ellipse"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                    "translation": {"type": "string"},
                    "style": {"type": "object"},
                    "font_selection_mode": {"type": "string"},
                    "rerender": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skip_pages",
            "description": POSTPROCESS_TOOL_DOCS["skip_pages"],
            "parameters": {
                "type": "object",
                "required": ["page_indices", "skipped"],
                "properties": {
                    "page_indices": {"type": "array", "items": {"type": "integer"}},
                    "skipped": {"type": "boolean"},
                },
            },
        },
    },
]
close_object_schemas(POSTPROCESS_TOOL_SCHEMAS)
