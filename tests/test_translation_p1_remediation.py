from app import series_memory
from app.translation.context import ChapterMemory
from app.translation.reading_order import rtl_z_order


def test_current_names_survive_full_series_and_keep_canonical_spelling():
    prior = {"names": [{"source": f"old{i}", "target": f"Old{i}"} for i in range(200)],
             "manual_keys": {"names": ["old199"]}}
    chapter = {"names": [{"source": "new", "target": "New"},
                         {"source": "old198", "target": "Wrong"}]}
    merged = {e["source"]: e["target"] for e in series_memory.settled_glossary(prior, chapter)["names"]}
    assert merged["old198"] == "Old198" and merged["new"] == "New" and "old199" in merged


def test_early_retry_keeps_history_and_retries_do_not_duplicate():
    memory = ChapterMemory()
    for i in range(1, 150):
        memory.update(i, {}, {"id": str(i)}, ["id"])
    memory.update(2, {}, {"id": "corrected"}, ["id"])
    _, recent = memory.snapshot_for(3, [])
    assert [line["text"] for line in recent["recent_lines"]] == ["1", "corrected"]


def test_retry_inserted_line_uses_original_rank():
    memory = ChapterMemory()
    memory.update(1, {"_reading_ranks": {"b": 1, "c": 2}}, {"b": "B", "c": "C"}, ["b", "c"])
    memory.update(1, {"_reading_ranks": {"a": 0}}, {"a": "A"}, ["a"])
    assert [line["text"] for line in memory.snapshot_for(2, [])[1]["recent_lines"]] == ["A", "B", "C"]


def test_exact_geometry_ties_keep_original_ids():
    items = [{"id": oid, "region": [0, 0, 20, 20]} for oid in ("t1", "mark", "lost")]
    assert [item["id"] for item in rtl_z_order(items)] == ["t1", "mark", "lost"]
