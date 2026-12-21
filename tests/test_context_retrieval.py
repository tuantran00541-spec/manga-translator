from app.translation.context import ChapterMemory
from app.translation.retrieval import protected_glossary_sources, select_context


def _large_glossary():
    return {"names": [{"source": "Merlin", "target": "Merlin"},
                      {"source": "Arthur", "target": "Arthur"},
                      {"source": "Lancelot", "target": "Lancelot"},
                      {"source": "Locked", "target": "Khóa"},
                      {"source": "Chapter", "target": "Chương"}]
                     + [{"source": f"AncientName{i:03d}", "target": f"Name{i:03d}"} for i in range(100)],
            "terms": [], "address": [{"from": "Arthur", "to": "Lancelot", "self": "ta", "other": "khanh"}]}


def test_retrieval_protects_current_chapter_manual_address_and_fuzzy_matches():
    glossary = _large_glossary()
    locks = protected_glossary_sources({"names": [{"source": "Chapter"}]}, {"names": ["locked"]})
    settled = {"glossary": glossary, "story_notes": "Keep all notes"}
    result, _ = select_context(settled, {}, [{"source_text": "Merlin Arthur Lancelo"}], protected=locks)
    names = {entry["source"] for entry in result["glossary"]["names"]}
    assert {"Merlin", "Arthur", "Lancelot", "Locked", "Chapter"} <= names
    assert len(names) < 20
    assert len(glossary["names"]) == 105
    assert result["story_notes"] == settled["story_notes"]
    assert result["glossary"]["address"] == glossary["address"]


def test_full_context_for_noisy_ocr_or_targeted_retry():
    settled = {"glossary": _large_glossary()}
    for objects in ([{"source_text": ""}], [{"source_text": "Merlin"}],
                    [{"source_text": "Merlin Arthur"}, {"source_text": "..."}]):
        assert select_context(settled, {}, objects)[0] == settled
    assert select_context(settled, {}, [{"source_text": "Merlin Arthur"}], full=True)[0] == settled


def test_fuzzy_and_short_cjk_names_survive():
    glossary = _large_glossary()
    glossary["names"] += [{"source": "天魔神君", "target": "Thiên Ma Thần Quân"},
                           {"source": "小白", "target": "Tiểu Bạch"}]
    result, _ = select_context({"glossary": glossary}, {},
                               [{"source_text": "Merlin Arthur 天魔神軍"}])
    assert {"天魔神君", "小白"} <= {entry["source"] for entry in result["glossary"]["names"]}


def test_temporal_snapshot_excludes_future_and_preserves_older_address():
    memory = ChapterMemory()
    memory.characters["A"] = "series prior"
    memory.update(5, {"speakers": {"b": "B"}, "characters": [{"name": "A", "note": "enemy"},
                                                               {"name": "B", "note": "new"}],
                      "address": [{"from": "A", "to": "B", "self": "ta", "other": "ngươi"}]},
                  {"b": "future"}, ["b"])
    memory.update(1, {"speakers": {"a": "A"}, "characters": [{"name": "A", "note": "friend"}],
                      "address": [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]},
                  {"a": "past"}, ["a"])
    _, before = memory.snapshot_for(2, [])
    assert before["characters"] == [{"name": "A", "note": "friend"}]
    assert before["address"] == [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]
    assert [line["text"] for line in before["recent_lines"]] == ["past"]
    _, later = memory.snapshot_for(6, [])
    assert later["address"][0]["other"] == "ngươi"
    assert memory.snapshot()["characters"][0]["note"] == "enemy"


def test_seed_methods_respect_caps_and_update_existing_entries():
    from app.translation.context import MAX_ADDRESS_PAIRS, MAX_CHARACTERS

    memory = ChapterMemory()
    memory.seed_characters({f"char{i}": f"note {i}" for i in range(MAX_CHARACTERS + 2)})
    notes = memory.character_notes()
    assert len(notes) == MAX_CHARACTERS
    assert notes["char0"] == "note 0"
    assert f"char{MAX_CHARACTERS}" not in notes
    notes["char0"] = "tampered"
    assert memory.character_notes()["char0"] == "note 0"

    memory.seed_characters({"char0": "  updated   note  ", "overflow": "drop me"})
    notes = memory.character_notes()
    assert notes["char0"] == "updated note"
    assert "overflow" not in notes

    pairs = {("A", f"B{i}"): {"self": "ta", "other": "ban"} for i in range(MAX_ADDRESS_PAIRS + 2)}
    memory.seed_address(pairs)
    address = memory.snapshot()["address"]
    assert len(address) == MAX_ADDRESS_PAIRS
    assert {"from": "A", "to": "B0", "self": "ta", "other": "ban"} in address
    assert {"from": "A", "to": f"B{MAX_ADDRESS_PAIRS}", "self": "ta", "other": "ban"} not in address
    memory.seed_address({("A", "B0"): {"self": "tôi", "other": "cậu"}, ("K", "L"): {"self": "anh", "other": "em"}})
    address = memory.snapshot()["address"]
    assert {"from": "A", "to": "B0", "self": "tôi", "other": "cậu"} in address
    assert not any(a["from"] == "K" and a["to"] == "L" for a in address)


def test_seeded_entries_are_visible_in_slice_snapshots_and_roundtrip():
    memory = ChapterMemory()
    memory.seed_characters({"Alice": "hero"})
    memory.seed_address({"Alice->Bob": "ta/ngươi"})
    for slice_number in (0, 5):
        _settled, recent = memory.snapshot_for(slice_number, [])
        assert recent["characters"] == [{"name": "Alice", "note": "hero"}]
        assert recent["address"] == [{"from": "Alice", "to": "Bob", "self": "ta", "other": "ngươi"}]

    from_list = ChapterMemory()
    from_list.seed_characters([{"name": "  Carol ", "note": "  mage "}])
    assert from_list.character_notes() == {"Carol": "mage"}


def test_seed_characters_preserves_series_empty_and_long_notes():
    # Pre-deslop series seeding copied entries verbatim; series clean() allows
    # an empty note and notes up to 160 chars (ChapterMemory.update's limit).
    memory = ChapterMemory()
    memory.seed_characters([
        {"name": "Alice", "note": ""},
        {"name": "Bob", "note": "x" * 120},
        {"name": "  ", "note": "no name"},
    ])
    assert memory.character_notes() == {"Alice": "", "Bob": "x" * 120}


def test_seed_characters_require_note_matches_director_filtering():
    # Pre-deslop director seeding required both name and note non-empty.
    memory = ChapterMemory()
    memory.seed_characters(
        {"A": "", "B": "   ", "C": "hero", "": "nameless"}, require_note=True,
    )
    assert memory.character_notes() == {"C": "hero"}


def test_seed_address_arrow_parsing_parity():
    memory = ChapterMemory()
    memory.seed_address({
        " A -> B ": " ta / ngươi ",
        "C->D": "anh-em",
        "E->F": "nosep",
        "->G": "ta/ngươi",
        "H->": "ta/ngươi",
        "I->J": "/",
        "K->L": "ta/",
        "M->N": "",
        "no arrow": "ta/ngươi",
    })
    address = {(a["from"], a["to"]): a for a in memory.snapshot()["address"]}
    assert address[("A", "B")] == {"from": "A", "to": "B", "self": "ta", "other": "ngươi"}
    assert address[("C", "D")] == {"from": "C", "to": "D", "self": "anh", "other": "em"}
    assert address[("K", "L")] == {"from": "K", "to": "L", "self": "ta", "other": ""}
    assert set(address) == {("A", "B"), ("C", "D"), ("K", "L")}


def test_seed_after_update_preserves_slice_history():
    # Director seeding happens after translation; pre-deslop it overwrote the
    # current values only, leaving per-slice history for snapshot_for intact.
    memory = ChapterMemory()
    memory.update(1, {"characters": [{"name": "A", "note": "friend"}],
                      "address": [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]},
                  {"a": "past"}, ["a"])
    memory.update(5, {"characters": [{"name": "A", "note": "enemy"}],
                      "address": [{"from": "A", "to": "B", "self": "ta", "other": "ngươi"}]},
                  {"b": "future"}, ["b"])
    memory.seed_characters({"A": "director"}, require_note=True)
    memory.seed_address({"A->B": "anh/em"})

    _settled, before = memory.snapshot_for(2, [])
    assert before["characters"] == [{"name": "A", "note": "friend"}]
    assert before["address"] == [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]
    _settled, later = memory.snapshot_for(6, [])
    assert later["characters"] == [{"name": "A", "note": "enemy"}]
    assert later["address"] == [{"from": "A", "to": "B", "self": "ta", "other": "ngươi"}]
    assert memory.snapshot()["characters"] == [{"name": "A", "note": "director"}]
    assert memory.snapshot()["address"] == [{"from": "A", "to": "B", "self": "anh", "other": "em"}]

    # Re-seeding a seed-only entry still replaces its baseline.
    fresh = ChapterMemory()
    fresh.seed_characters({"A": "hero"})
    fresh.seed_characters({"A": "mage"})
    _settled, recent = fresh.snapshot_for(0, [])
    assert recent["characters"] == [{"name": "A", "note": "mage"}]
