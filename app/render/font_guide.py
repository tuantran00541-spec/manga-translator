from __future__ import annotations

DEFAULT_LETTERING_FONT = "default"
FONT_BY_ROLE = {"system_ui": "default", "skill_name": "default"}
FONT_BY_CONTAINER = {
    "bubble": {},
    "spiky": {"shout": "zero-font.sfx", "dark_threat": "zero-font.sfx"},
    "box": {"title": "zero-font.sfx"},
    "screen": {"*": "default"},
    "free": {
        "narration": "default",
        "title": "zero-font.sfx",
        "free_text": "default",
        "thought": "default",
        "shout": "zero-font.sfx",
        "dark_threat": "zero-font.sfx",
    },
}


def font_for(role: str | None, container: str | None, target_lang: str = "vi") -> str:
    fonts = FONT_BY_CONTAINER.get(container or "", {})
    return FONT_BY_ROLE.get(role or "") or fonts.get(role or "", fonts.get("*", DEFAULT_LETTERING_FONT))
