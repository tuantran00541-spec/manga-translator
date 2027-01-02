"""Concise genre register rules for Vietnamese comic translation (single source)."""
from __future__ import annotations

GENRE_MENUS = {
    "murim": (
        "Genre (murim): cổ trang võ lâm. Self=ta/tại hạ/vai, other=ngươi/các hạ/huynh/đệ/sư phụ/tiền bối "
        "(CẤM tôi/tớ/cậu/bạn/mình kể cả khi nói với hệ thống). "
        "Tên nhân vật & chiêu thức dùng Hán-Việt đồng nhất (dùng 'sư phụ', không 'thầy'); thoại mắng/tự sự cổ phong."
    ),
    "hunter-gate": (
        "Genre (hunter-gate): hiện đại hầm ngục/hệ thống. Xưng hô theo tuổi/cấp hunter "
        "(tôi/cậu, anh/chị/em, tiền bối; CẤM ta/ngươi). Giữ nguyên tên Latin, số liệu & cấp (S/A/B, HP/MP, cấp); "
        "cố định thuật ngữ skill/item/cổng/bang hội."
    ),
    "regression": (
        "Genre (regression): hồi quy 2 dòng thời gian — ký ức kiếp trước giọng già dặn, hiện tại theo tuổi hiện tại. "
        "Kiến thức tương lai khẳng định chắc (sẽ/phải, không 'có lẽ'). Giữ đồng nhất tên & thuật ngữ hồi quy xuyên 2 dòng."
    ),
    "royal-romance": (
        "Genre (royal-romance): cung đình/quý tộc. Xưng hô theo tước vị (bệ hạ/điện hạ/công tước, thần/thiếp/nô tì; "
        "CẤM tớ/cậu/bạn). Cung đình Á Đông dùng tên Hán-Việt; phương Tây giữ nguyên tên Latin. Thoại lãng mạn mượt tự nhiên."
    ),
    "modern-action": (
        "Genre (modern-action): hiện đại/học đường. Xưng hô theo tuổi/vai (tớ/cậu, mình/bạn, anh/chị, thầy/cô, sếp; "
        "dạ/ạ với bề trên; CẤM ta/ngươi). Giữ nguyên tên nhân vật; tiếng lóng/chửi thề tự nhiên vừa phải."
    ),
    "apocalypse": (
        "Genre (apocalypse): sinh tồn/tận thế ngắn gọn, gấp gáp; quân ngũ gọi cấp bậc, thường dân anh/chị/em "
        "(CẤM cổ phong, ta/ngươi). Số liệu & thuật ngữ sinh tồn chính xác; hệ thống/AI trung lập."
    ),
    "sports-game": (
        "Genre (sports-game): thể thao/game hiện đại — đội trưởng/HLV/anh/chị/em; bình luận trung lập không ngôi thứ nhất. "
        "Giữ nguyên thuật ngữ game chuẩn (HP/MP/buff) & số liệu; hô hào thi đấu gọn, sống động."
    ),
    "generic-webtoon": (
        "Genre (webtoon): khớp bối cảnh thực tế (cổ trang ta/ngươi, hiện đại tôi/cậu); "
        "giữ nguyên tên/biệt danh; thoại tự nhiên, mượt cảm xúc."
    ),
    "manga": (
        "Genre (manga): xưng hô theo vai vế/trên dưới/quan hệ; giữ nguyên tên và biệt danh; "
        "thoại tự nhiên, mượt cảm xúc, không dịch word-by-word."
    ),
}

GENRE_DESCRIPTIONS = {
    "murim": "martial/cultivation worlds (sects, inner energy, cultivation realms)",
    "hunter-gate": "hunter/gate/system modern fantasy (ranks, guilds, system windows)",
    "regression": "regression/reincarnation/second-chance (two-timeline protagonist)",
    "royal-romance": "royal/noble romance-fantasy (court titles, palace, nobility)",
    "modern-action": "modern action/school (city, school, gangs, office)",
    "apocalypse": "apocalypse/survival (collapse, units, survival zones)",
    "sports-game": "sports/esports/game worlds (teams, matches, game systems)",
    "generic-webtoon": "unknown/other webtoon world (fallback)",
}

SETTING_TO_GENRE = {
    "murim": "murim",
    "cultivation": "murim",
    "court": "royal-romance",
    "western": "royal-romance",
    "modern": "modern-action",
    "game": "hunter-gate",
    "scifi": "apocalypse",
    "military": "apocalypse",
    "horror": "generic-webtoon",
    "family": "modern-action",
}

_GENRE_ALIASES = {
    "hunter": "hunter-gate",
    "gate": "hunter-gate",
    "system": "hunter-gate",
    "litrpg": "hunter-gate",
    "reincarnation": "regression",
    "second-chance": "regression",
    "returner": "regression",
    "romance-fantasy": "royal-romance",
    "royal": "royal-romance",
    "court": "royal-romance",
    "western": "royal-romance",
    "school": "modern-action",
    "modern": "modern-action",
    "romance": "modern-action",
    "slice-of-life": "modern-action",
    "survival": "apocalypse",
    "scifi": "apocalypse",
    "military": "apocalypse",
    "sports": "sports-game",
    "esports": "sports-game",
    "game": "hunter-gate",
    "fantasy-isekai": "hunter-gate",
    "modern-romance-school": "modern-action",
    "cultivation": "murim",
    "wuxia": "murim",
    "generic": "generic-webtoon",
}


def parse_genre(value) -> str | None:
    """Normalize a series/manifest genre value to a GENRE_MENUS key."""
    key = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if not key:
        return None
    if key in GENRE_MENUS:
        return key
    return _GENRE_ALIASES.get(key)


def select_genre(
    setting: str | None = None,
    series_genre: str | None = None,
    comic_format: str | None = None,
) -> str:
    """Resolve the menu genre for a chapter."""
    fmt = str(comic_format or "").strip().lower()
    if fmt == "manga":
        return "manga"
    explicit = parse_genre(series_genre)
    if explicit and explicit != "manga":
        return explicit
    mapped = SETTING_TO_GENRE.get(str(setting or "").strip().lower())
    if mapped:
        return mapped
    return "generic-webtoon"


def menu_block(genre: str, *, tick: bool = False) -> str:
    """Return the single concise genre register rule (tick arg kept for compatibility)."""
    del tick
    return GENRE_MENUS.get(genre) or GENRE_MENUS["generic-webtoon"]


def genre_menu_lines(
    setting: str | None = None,
    series_genre: str | None = None,
    comic_format: str | None = None,
    *,
    tick: bool = False,
) -> list[str]:
    genre = select_genre(setting, series_genre, comic_format)
    return [menu_block(genre, tick=tick)]
