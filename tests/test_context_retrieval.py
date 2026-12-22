from app.translation.context import ChapterMemory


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


def test_seeded_entries_are_visible_in_snapshot_and_roundtrip():
    memory = ChapterMemory()
    memory.seed_characters({"Alice": "hero"})
    memory.seed_address({"Alice->Bob": "ta/ngươi"})
    snap = memory.snapshot(settled=False)
    assert snap["characters"] == [{"name": "Alice", "note": "hero"}]
    assert snap["address"] == [{"from": "Alice", "to": "Bob", "self": "ta", "other": "ngươi"}]
    # Re-seeding overwrites the current values (director seeding after series).
    memory.seed_characters({"Alice": "director"}, require_note=True)
    memory.seed_address({"Alice->Bob": "anh/em"})
    snap = memory.snapshot(settled=False)
    assert snap["characters"] == [{"name": "Alice", "note": "director"}]
    assert snap["address"] == [{"from": "Alice", "to": "Bob", "self": "anh", "other": "em"}]

    from_list = ChapterMemory()
    from_list.seed_characters([{"name": "  Carol ", "note": "  mage "}])
    assert from_list.character_notes() == {"Carol": "mage"}


def test_seed_characters_preserves_series_empty_and_long_notes():
    # Pre-deslop series seeding copied entries verbatim; series clean() allows
    # an empty note and notes up to 160 chars (the seed note limit).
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


