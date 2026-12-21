from __future__ import annotations

import ast
from pathlib import Path

from fastapi import HTTPException

from app.ai_mode.job_utils import MAX_REPORT_ITEMS, append_capped, detail


def test_detail_formats_http_str_and_type_fallback():
    assert detail(HTTPException(418, "teapot")) == "teapot"
    assert detail(ValueError("bad value")) == "bad value"
    assert detail(ValueError()) == "ValueError"


def test_append_capped_stops_at_max_report_items():
    items: list[int] = []
    for value in range(MAX_REPORT_ITEMS + 5):
        append_capped(items, value)
    assert len(items) == MAX_REPORT_ITEMS
    assert items[0] == 0 and items[-1] == MAX_REPORT_ITEMS - 1

    existing = [0]
    append_capped(existing, 1)
    assert existing == [0, 1]


def test_chapter_flow_does_not_import_job_module():
    source = Path("app/ai_mode/chapter_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "app.ai_mode.job" not in imported
