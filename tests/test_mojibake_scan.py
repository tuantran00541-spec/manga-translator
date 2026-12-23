"""Mojibake guard: UTF-8 Vietnamese double-encoded via cp1252 must not ship.

Commit 14ed4d4 (Windows tooling) turned strings in postprocess_tools.py into
mojibake that reached the model and UI. Scan string literals under app/ for
the classic double-encoding signatures so it cannot recur silently.
"""
import ast
import re
from pathlib import Path

# Double-encoded UTF-8 read as cp1252: Ã/Ä/Æ lead bytes followed by a
# continuation-looking char, or the â€" em-dash signature.
_MOJIBAKE = re.compile(r"(Ã[\x80-\xbf¹º»¼½¾¿]|Ä[‘’\x90]|Æ°|á»[\x80-\xbf]|â€[”\"“])")


def test_no_mojibake_in_app_string_literals():
    app = Path(__file__).resolve().parents[1] / "app"
    hits = []
    for path in sorted(app.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _MOJIBAKE.search(node.value):
                    hits.append(f"{path.relative_to(app.parent)}:{node.lineno}: {node.value[:80]!r}")
    assert not hits, "mojibake string literals:\n" + "\n".join(hits)
