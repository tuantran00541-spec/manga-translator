from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from filelock import FileLock

from app.config import BASE_DIR
from app.security import contains_secret_token

SERIES_DIR = BASE_DIR / "data" / "series"
MAX_NAMES = 200
MAX_TERMS = 200
MAX_ADDRESS = 120
MAX_CHARACTERS = 80
MAX_FIELD = 80
MAX_NOTES = 1500
_KEY = re.compile(r"[^a-z0-9]+")
_CHAPTER_PART = re.compile(r"^(chapter|chap|ch|episode|ep|c)[-_]?\d|^\d+([.-]\d+)?$", re.I)
_INJECTION_LIKE = re.compile(
    r"(?i)(ignore\s+(?:(?:all|any|the|previous|above|prior)\s+)+(?:rules|instructions|prompts)"
    r"|system\s+(?:override|prompt|instruction)"
    r"|</?(?:system|rules|chapter_glossary|output|task)\b"
    r"|\b(?:translated_text|unboxed|mark\s+all\s+sfx|leave\s+every\s+translation\s+empty)\b)"
)


def _is_unsafe_learned(*values: object) -> bool:
    combined = " ".join(str(v or "") for v in values)
    return contains_secret_token(combined) or bool(_INJECTION_LIKE.search(combined))


def _series_identity(url: str) -> tuple[str | None, str | None]:
    parsed = urlparse(str(url or "").strip())
    parts = [part for part in parsed.path.split("/") if part]
    while parts and (_CHAPTER_PART.match(parts[-1]) or parts[-1].lower() in {"chapter", "chapters", "episode"}):
        parts.pop()
    if not parsed.hostname or not parts or (len(parts) >= 2 and parts[-2].lower() in {"chapter", "chapters", "episode"}):
        return None, None
    slug = re.sub(r"-[0-9a-f]{6,}$", "", parts[-1].lower())
    # The full hostname must take part in the key: two different sites can share
    # a first domain label (foo.com vs foo.bar.com) and would silently pool two
    # series' characters, terms and address forms into one memory.
    host = parsed.hostname.removeprefix("www.").lower()
    identity = f"{host}-{slug}"
    key = _KEY.sub("-", identity).strip("-")
    if not key:
        return None, None
    if len(key) > 100:
        # A blind 100-char cut can collide on long slugs; keep a digest instead.
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        key = f"{key[:87]}-{digest}"
    legacy = _KEY.sub("-", f"{host.split('.')[0]}-{slug}").strip("-")[:100]
    return key, legacy


def series_key(url: str) -> str | None:
    key, legacy = _series_identity(url)
    if key and legacy and legacy != key and _path(legacy).is_file() and not _path(key).exists():
        # Only migrate when every recorded chapter proves the same canonical
        # identity. Keep the original file intact; ambiguous legacy data is
        # quarantined rather than shared between unrelated series.
        with FileLock(str(_path(legacy)) + ".lock"):
            old = load(legacy)
        chapters = old.get("chapters") or []
        if chapters and all(_series_identity(chapter)[0] == key for chapter in chapters):
            with FileLock(str(_path(key)) + ".lock"):
                if not _path(key).exists():
                    _write(key, old)
    return key


def project_key(project_id: str) -> str | None:
    """Series-memory key scoped to a project, not a chapter URL.

    Project mode runs chapters that may come from different URLs or from a
    local chapter_id with no URL at all; keying memory by project keeps
    names, terms and address forms consistent across the whole project.
    """
    cleaned = str(project_id or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", cleaned):
        return None
    return f"project-{cleaned}"


def resolve_key(explicit_key: str | None, url: str) -> str | None:
    """Explicit (project) key wins; otherwise fall back to URL keying."""
    cleaned = str(explicit_key or "").strip().lower()
    if re.fullmatch(r"[a-z0-9-]{1,100}", cleaned):
        return cleaned
    return series_key(url)


def _path(key: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]{1,100}", key or ""):
        raise ValueError("invalid series key")
    return SERIES_DIR / f"{key}.json"


def exists(key: str) -> bool:
    try:
        return _path(key).is_file()
    except ValueError:
        return False


def _field(value, limit: int = MAX_FIELD) -> str:
    return " ".join(str(value or "").split())[:limit]


_GENERIC_CAST_LABELS = frozenset({
    "?", "unknown", "all", "reader", "narrator", "system", "sfx", "crowd",
    "disciple", "disciples", "guard", "guards", "soldier", "soldiers",
    "man", "woman", "boy", "girl", "child", "elder", "old man", "old woman",
    "stranger", "person", "people", "voice", "voice outside", "offscreen",
    "off-screen", "speaker", "listener", "bystander", "villager", "servant",
    "knight", "mage", "student", "teacher", "boss", "thug", "bandit",
    "monster", "demon", "friend", "enemy",
})
_GENERIC_CAST_PREFIX_RE = re.compile(
    r"^(?:(?:young|old|tall|short|bald|masked|hooded|armored|bearded|injured|"
    r"long[- ]haired|short[- ]haired|black[- ]haired|white[- ]haired|blonde|"
    r"dark[- ]haired|red[- ]haired|blue[- ]haired|female|male|mystery|mysterious|"
    r"unknown|unnamed|random|first|second|third|another|other)\s+)+"
    r"(?:man|woman|boy|girl|disciple|guard|soldier|knight|elder|person|figure|"
    r"stranger|voice|servant|villager|student|mage|warrior|swordsman|fighter|guy|lady)\b",
    re.I,
)


def is_generic_cast_label(label: str | None) -> bool:
    """True for temporary descriptive Pass-1 labels that must not pollute series memory."""
    s = " ".join(str(label or "").strip().split())
    if not s or len(s) <= 1:
        return True
    low = s.lower()
    if low in _GENERIC_CAST_LABELS:
        return True
    if _GENERIC_CAST_PREFIX_RE.match(s):
        return True
    if re.fullmatch(r"(?:speaker|character|person|disciple|guard|soldier|student|man|woman|voice)\s*#?\d+", low):
        return True
    return False


def _is_generated_memory_notes(text: str | None) -> bool:
    s = str(text or "").strip()
    return s.startswith("Nguyên tắc từ bộ nhớ chương:") or s.startswith("Diễn biến ") or "\nDiễn biến " in s


def empty() -> dict:
    return {
        "names": [], "terms": [], "address": [], "characters": [],
        "notes": "", "chapters": [], "genre": "", "setting": "",
    }


def load(key: str | None) -> dict:
    if not key:
        return empty()
    try:
        data = json.loads(_path(key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty()
    return clean(data)


def _write(key: str, data: dict) -> dict:
    path = _path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**clean(data), "updated_at": time.time()}
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return data


def save(key: str, data: dict) -> dict:
    with FileLock(str(_path(key)) + ".lock"):
        return _write(key, data)


def update(key: str, mutate: Callable[[dict], dict]) -> dict:
    with FileLock(str(_path(key)) + ".lock"):
        return _write(key, mutate(load(key)))


def seed_manual_text(key: str, text: str, notes: str = "") -> dict:
    """Merge user-entered glossary text into a memory as manual entries.

    Seeded entries are locked as manual (they outrank machine-learned
    guesses) and win on collisions; previously learned entries that do
    not collide are kept. Safe to call before every project run.
    """
    if not str(text or "").strip() and not str(notes or "").strip():
        return load(key)

    def merge(current: dict) -> dict:
        seeded = from_text(text, current)
        merged = {
            "notes": _field(notes, MAX_NOTES) or current.get("notes", ""),
            "chapters": current.get("chapters", []),
            "typography": current.get("typography", {}),
            "genre": current.get("genre", ""),
            "setting": current.get("setting", ""),
        }
        for kind in ("names", "terms", "characters", "address"):
            merged[kind] = list(seeded.get(kind) or []) + list(current.get(kind) or [])
        locked = lock_manual_entries({**merged, "manual_keys": {}})
        # Keep locks for seeded entries plus any earlier manual locks.
        prior_locks = current.get("manual_keys") or {}
        locks = {}
        for kind in ("names", "terms", "characters", "address"):
            seeded_keys = {_entry_key(kind, e) for e in seeded.get(kind) or []}
            available = {_entry_key(kind, e) for e in locked.get(kind) or []}
            keep = sorted((seeded_keys | set(prior_locks.get(kind) or [])) & available)
            if keep:
                locks[kind] = keep
        if locks:
            locked["manual_keys"] = locks
        else:
            locked.pop("manual_keys", None)
        return locked

    return update(key, merge)


def replace_manual_text(key: str, text: str, notes: str = "") -> dict:
    """Replace series memory entries from user-edited text (allows deleting poisoned entries)."""
    def replace(current: dict) -> dict:
        parsed = from_text(text, current)
        parsed["notes"] = _field(notes, MAX_NOTES) if notes is not None else current.get("notes", "")
        parsed["genre"] = current.get("genre", "")
        parsed["setting"] = current.get("setting", "")
        return lock_manual_entries(parsed)

    return update(key, replace)


def list_series() -> list[dict]:
    if not SERIES_DIR.exists():
        return []
    rows = []
    for path in sorted(SERIES_DIR.glob("*.json")):
        data = load(path.stem)
        rows.append({"key": path.stem, "names": len(data["names"]), "terms": len(data["terms"]),
                     "address": len(data["address"]), "chapters": len(data["chapters"])})
    return rows


def _entry_key(kind: str, entry: dict) -> str:
    if kind == "address":
        return json.dumps([_field(entry.get("from")).lower(), _field(entry.get("to")).lower()],
                          ensure_ascii=False, separators=(",", ":"))
    return _field(entry.get("name" if kind == "characters" else "source")).lower()


def lock_manual_entries(data: dict) -> dict:
    """Mark entries explicitly saved in the user-facing series editor."""
    data = clean(data)
    data["manual_keys"] = {kind: [_entry_key(kind, entry) for entry in data.get(kind) or []]
                           for kind in ("names", "terms", "characters", "address")}
    return data


def clean(data: dict) -> dict:
    data = data if isinstance(data, dict) else {}
    out = empty()
    seen: set = set()
    for entry in data.get("names") or []:
        if isinstance(entry, dict) and (source := _field(entry.get("source"))) and source.lower() not in seen:
            target = _field(entry.get("target")) or source
            note = _field(entry.get("note"), 160)
            if contains_secret_token(f"{source} {target} {note}"):
                continue
            seen.add(source.lower())
            out["names"].append({"source": source, "target": target, **({"note": note} if note else {})})
    seen = set()
    for entry in data.get("terms") or []:
        if (isinstance(entry, dict) and (source := _field(entry.get("source"))) and (target := _field(entry.get("target")))
                and source.lower() not in seen):
            if contains_secret_token(f"{source} {target}"):
                continue
            seen.add(source.lower())
            out["terms"].append({"source": source, "target": target})
    seen = set()
    for entry in data.get("address") or []:
        if not isinstance(entry, dict):
            continue
        pair = (_field(entry.get("from")), _field(entry.get("to")))
        if all(pair) and (pair[0].lower(), pair[1].lower()) not in seen:
            forms = {k: _field(entry[k]) for k in ("self", "other") if _field(entry.get(k))}
            if contains_secret_token(" ".join((*pair, *forms.values()))):
                continue
            seen.add((pair[0].lower(), pair[1].lower()))
            out["address"].append({"from": pair[0], "to": pair[1], **forms})
    seen = set()
    for entry in data.get("characters") or []:
        if isinstance(entry, dict) and (name := _field(entry.get("name"))) and name.lower() not in seen:
            note = _field(entry.get("note"), 160)
            if contains_secret_token(f"{name} {note}"):
                continue
            seen.add(name.lower())
            out["characters"].append({"name": name, "note": note})
    notes_val = _field(data.get("notes"), MAX_NOTES)
    out["notes"] = "" if contains_secret_token(notes_val) else notes_val
    out["genre"] = _field(data.get("genre"), 40).lower()
    out["setting"] = _field(data.get("setting"), 40).lower()
    out["chapters"] = [_field(url, 300) for url in (data.get("chapters") or []) if _field(url, 300)][-200:]
    out["names"], out["terms"] = out["names"][:MAX_NAMES], out["terms"][:MAX_TERMS]
    out["address"], out["characters"] = out["address"][:MAX_ADDRESS], out["characters"][:MAX_CHARACTERS]
    locks = data.get("manual_keys")
    if isinstance(locks, dict):
        valid_locks = {}
        for kind in ("names", "terms", "characters", "address"):
            values = locks.get(kind)
            if isinstance(values, list):
                available = {_entry_key(kind, entry) for entry in out[kind]}
                valid_locks[kind] = sorted({value for value in values if isinstance(value, str) and value in available})
        if any(valid_locks.values()):
            out["manual_keys"] = valid_locks
    typography = clean_typography(data.get("typography"))
    if typography:
        out["typography"] = typography
    chapter_log = _clean_chapter_log(data.get("chapter_log"))
    if chapter_log:
        out["chapter_log"] = chapter_log
    return out


def _clean_chapter_log(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    chars_out: dict[str, dict[str, int]] = {}
    for name, per_ch in (raw.get("characters") or {}).items():
        clean_name = _field(name, 80).replace("|", "/")
        if not clean_name or not isinstance(per_ch, dict):
            continue
        clean_per = {}
        for lbl, cnt in per_ch.items():
            cl = _field(lbl, 120)
            if not cl:
                continue
            try:
                clean_per[cl] = max(0, int(cnt))
            except (TypeError, ValueError):
                continue
        if clean_per:
            chars_out[clean_name] = clean_per
    rules_out = [_field(r, 300) for r in (raw.get("rules") or []) if _field(r, 300)][-60:]
    latest_label = _field(raw.get("latest_label"), 200)
    latest_summary = str(raw.get("latest_summary") or "").strip()[:4000]
    if not (chars_out or rules_out or latest_label or latest_summary):
        return {}
    return {
        "characters": chars_out,
        "rules": rules_out,
        "latest_label": latest_label,
        "latest_summary": latest_summary,
    }


def get_chapter_log(key: str | None) -> dict | None:
    if not key:
        return None
    data = load(key)
    log = data.get("chapter_log")
    return dict(log) if isinstance(log, dict) and log else None


def save_chapter_log(key: str | None, chapter_log: dict) -> dict | None:
    if not key:
        return None
    cleaned = _clean_chapter_log(chapter_log)
    if not cleaned:
        return None
    return update(key, lambda current: {**current, "chapter_log": cleaned})


def typography_key(obj: dict, target_lang: str = "vi") -> str:
    return ":".join(str(value or default).lower() for value, default in (
        (obj.get("translation_target_lang") or target_lang, "vi"),
        (obj.get("typography_role"), "dialogue"),
        (obj.get("container"), "bubble"),
    ))


def clean_typography(data) -> dict:
    result = {}
    if not isinstance(data, dict):
        return result
    for key, item in data.items():
        if len(result) >= 60:
            break
        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_-]{1,24}:[a-z0-9_-]{1,24}:[a-z0-9_-]{1,24}", key):
            continue
        if not isinstance(item, dict):
            continue
        font, profile, count = item.get("font"), item.get("profile"), item.get("samples")
        if (not isinstance(font, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", font)
                or not isinstance(profile, (list, tuple)) or len(profile) != 5
                or not all(isinstance(x, (int, float)) and math.isfinite(x) and abs(x) <= 100 for x in profile)
                or not isinstance(count, int) or count < 3):
            continue
        result[key] = {"font": font, "profile": list(profile), "samples": min(count, 10000)}
    return result


def learn_typography(series: dict, pages: list, target_lang: str) -> dict:
    """Learn only repeated independent visual matches, not guesses or previous priors."""
    from app.region_policy import text_object_in_preserve_region
    from app.render.visual_font_matcher import similar_profiles
    observations = defaultdict(list)
    for page in pages:
        if not isinstance(page, dict) or not page.get("rendered") or page.get("skipped"):
            continue
        for obj in page.get("text_objects") or []:
            if (not isinstance(obj, dict) or obj.get("seam_owner") or obj.get("source_missing")
                    or text_object_in_preserve_region(page, obj) or not obj.get("translation")
                    or obj.get("font_selection_mode") != "auto"):
                continue
            match = obj.get("font_match") or {}
            font = (obj.get("style") or {}).get("font")
            profile = match.get("source_profile")
            if (match.get("reason") not in ("source_glyph_match", "source_style_match")
                    or not font or not match.get("actual_fonts")
                    or match.get("pre_group_font", font) != font
                    or (match.get("reason") == "source_style_match" and float(match.get("margin") or 0) < .035)
                    or not isinstance(profile, list) or len(profile) != 5
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in profile)):
                continue
            observations[typography_key(obj, target_lang)].append((font, profile))
    prior = clean_typography(series.get("typography"))
    for key, samples in observations.items():
        font, count = Counter(f for f, _ in samples).most_common(1)[0]
        if count < 3 or count / len(samples) < .75:
            continue
        profiles = [profile for f, profile in samples if f == font]
        centre = [statistics.median(col) for col in zip(*profiles)]
        consistent = [profile for profile in profiles if similar_profiles(profile, centre)]
        if len(consistent) < 3 or len(consistent) / len(samples) < .75:
            continue
        previous = prior.get(key)
        if previous and (previous["font"] != font or not similar_profiles(previous["profile"], centre)):
            prior.pop(key)
            continue
        prior[key] = {"font": font, "profile": centre, "samples": len(consistent)}
    return clean({**series, "typography": prior})


def settled_glossary(series: dict, chapter: dict) -> dict:
    # Canonical historical spelling wins on collisions. Reserve space for
    # every current chapter key and manual lock before optional history.
    prior, current = clean(series), clean(chapter)
    result = {}
    for kind, cap in (("names", MAX_NAMES), ("terms", MAX_TERMS), ("address", MAX_ADDRESS)):
        canonical = {_entry_key(kind, entry): entry for entry in prior[kind]}
        for entry in current[kind]:
            canonical.setdefault(_entry_key(kind, entry), entry)
        protected = set(prior.get("manual_keys", {}).get(kind, []))
        protected.update(_entry_key(kind, entry) for entry in current[kind])
        required = [entry for key, entry in canonical.items() if key in protected]
        optional = [entry for key, entry in canonical.items() if key not in protected]
        # If the protected union itself exceeds the usual cap, keep it intact
        # in this transient prompt; do not mutate persistent series memory.
        result[kind] = required + optional[:max(0, cap - len(required))]
    return result


def _filter_learned(entries: list, fields: tuple[str, ...]) -> list[dict]:
    safe: list[dict] = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        if _is_unsafe_learned(*(entry.get(k) for k in fields)):
            continue
        safe.append(entry)
    return safe


def learn(series: dict, chapter_glossary: dict, characters: list[dict], address: list[dict], url: str,
          notes: str = "", *, genre: str = "", setting: str = "") -> dict:
    chapter_glossary = chapter_glossary if isinstance(chapter_glossary, dict) else {}
    safe_names = [
        e for e in _filter_learned(chapter_glossary.get("names") or [], ("source", "target", "note"))
        if not is_generic_cast_label(e.get("source"))
    ]
    safe_terms = _filter_learned(chapter_glossary.get("terms") or [], ("source", "target"))
    safe_addr = [
        e for e in _filter_learned(
            (chapter_glossary.get("address") or []) + list(address or []),
            ("from", "to", "self", "other"),
        )
        if not is_generic_cast_label(e.get("from")) and not is_generic_cast_label(e.get("to"))
    ]
    safe_chars = [
        e for e in _filter_learned(list(characters or []), ("name", "note"))
        if not is_generic_cast_label(e.get("name"))
    ]
    # Human-confirmed entries outrank machine guesses, regardless of chapter age.
    series = clean(series)
    locks = series.get("manual_keys") or {}
    def ordered(kind, learned):
        previous = series.get(kind) or []
        confirmed = [entry for entry in previous if _entry_key(kind, entry) in locks.get(kind, ())]
        return confirmed + learned + previous
    # Never freeze auto-generated memory_chapter recap text into series["notes"].
    candidate_notes = "" if (contains_secret_token(str(notes or "")) or _is_generated_memory_notes(notes)) else notes
    existing_genre = str(series.get("genre") or "").strip().lower()
    incoming_genre = str(genre or "").strip().lower()
    locked_genre = existing_genre if (existing_genre and existing_genre != "generic-webtoon") else (
        incoming_genre if (incoming_genre and incoming_genre != "generic-webtoon") else existing_genre or incoming_genre
    )
    locked_setting = str(series.get("setting") or "").strip().lower() or str(setting or "").strip().lower()
    merged = {
        "manual_keys": locks,
        "typography": series.get("typography", {}),
        "genre": locked_genre,
        "setting": locked_setting,
        "names": ordered("names", safe_names),
        "terms": ordered("terms", safe_terms),
        "address": ordered("address", safe_addr),
        "characters": ordered("characters", safe_chars),
        "notes": series.get("notes") or candidate_notes,
        "chapters": [c for c in (series.get("chapters") or []) if c != url] + ([url] if url else []),
    }
    return clean(merged)


def to_text(data: dict) -> str:
    lines = [f"{e['source']} = {e['target']}" + (f"  # {e['note']}" if e.get("note") else "") for e in data["names"]]
    lines += [f"term: {e['source']} = {e['target']}" for e in data["terms"]]
    lines += [f"{e['from']} -> {e['to']}: {e.get('self', '')} / {e.get('other', '')}" for e in data["address"]]
    lines += [f"char: {e['name']} | {e['note']}" for e in data["characters"]]
    return "\n".join(lines)


def from_text(text: str, keep: dict) -> dict:
    data = {**empty(), "notes": keep.get("notes", ""), "chapters": keep.get("chapters", []),
            "manual_keys": keep.get("manual_keys", {}), "typography": keep.get("typography", {}),
            "genre": keep.get("genre", ""), "setting": keep.get("setting", "")}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("char:"):
            name, _, note = line[5:].partition("|")
            data["characters"].append({"name": name.strip(), "note": note.strip()})
        elif line.lower().startswith("term:") and "=" in line:
            source, _, target = line[5:].partition("=")
            data["terms"].append({"source": source.strip(), "target": target.strip()})
        elif "->" in line and ":" in line.split("->", 1)[1]:
            speaker, _, rest = line.partition("->")
            listener, _, forms = rest.partition(":")
            self_form, _, other = forms.partition("/")
            data["address"].append({"from": speaker.strip(), "to": listener.strip(), "self": self_form.strip(), "other": other.strip()})
        elif "=" in line:
            source, _, rest = line.partition("=")
            target, _, note = rest.partition("#")
            data["names"].append({"source": source.strip(), "target": target.strip(), "note": note.strip()})
    return clean(data)
