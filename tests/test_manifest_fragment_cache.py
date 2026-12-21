"""Stale-impossibility + parity pins for the manifest fragment cache.

The fragment cache replaces the full-manifest ``json.dump`` in
``_write_manifest_file`` with per-page serialized fragments joined on
save. A fragment is reused only when the page's marshal fingerprint is
byte-identical to the fingerprint captured when the fragment was
produced, so reuse is a pure function of page content: no mutation
path (in-place edits, normalize, mask externalization, page
insert/remove/reorder, type flips) can produce a stale fragment.

Every test asserts the strongest available pin: the written file is
byte-identical to ``json.dumps(manifest, ensure_ascii=False,
separators=(",", ":"))`` of the post-save in-memory manifest, and the
reloaded manifest parses equal to it.
"""
from __future__ import annotations

import copy
import json
import random
import threading

import pytest

import app.config as cfg
import app.manifest_utils as manifests

CID = "a1b2c3d7"


@pytest.fixture()
def manifest_env(tmp_path, monkeypatch):
    proc = tmp_path / "processed"
    proc.mkdir()
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc)
    import app.mask_store as mask_store
    monkeypatch.setattr(mask_store, "PROCESSED_DIR", proc)
    cache = getattr(manifests, "_LAST_WRITTEN_MANIFEST", None)
    if cache is not None:
        cache.clear()
    frag_cache = getattr(manifests, "_FRAGMENT_CACHE", None)
    if frag_cache is not None:
        frag_cache.clear()
    return proc


def _page(i: int, marker: str = "v1") -> dict:
    return {
        "original": f"data/raw/{CID}/{i}.jpg",
        "clean": f"data/processed/{CID}/clean_{i}.png",
        "width": 1124,
        "height": 1600,
        "rendered": False,
        "clean_revision": 1,
        "render_revision": 0,
        "boxes": [
            {
                "id": f"box-{i}-0",
                "x1": 10, "y1": 10, "x2": 110, "y2": 60,
                "text": marker,
                "bubble_mask": {"kind": "bubble", "bbox": [10, 10, 110, 60],
                                "rows": [[[10, 110]] for _ in range(30)]},
            },
            {"id": f"box-{i}-1", "x1": 200, "y1": 300, "x2": 260, "y2": 340,
             "text": "yo"},
        ],
        "text_objects": [
            {"id": f"obj-{i}-0", "translation": f"dịch {marker} {i}",
             "auto_translation": None, "source_boxes": [f"box-{i}-0"]},
        ],
    }


def _manifest(n_pages: int = 6, marker: str = "v1") -> dict:
    return {
        "chapter_id": CID,
        "schema_version": 3,
        "pages": [_page(i, marker) for i in range(n_pages)],
        "cast_bible": {"characters": [{"name": "A", "note": marker}]},
        "finish_blockers": [],
        "workflow": {"stage": "translate"},
    }


def _assert_saved_bytes_exact(proc, manifest: dict) -> None:
    raw = (proc / CID / "manifest.json").read_bytes()
    expected = json.dumps(
        manifest, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert raw == expected
    reloaded = manifests.load_manifest_raw(CID)
    assert reloaded == json.loads(expected)


# ---------------------------------------------------------------------------
# (a) Stale-fragment impossibility across audited mutation classes
# ---------------------------------------------------------------------------

def test_round_trip_byte_exact(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_inplace_scalar_and_nested_edits(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    # Same dict object mutated between saves (long-lived manifest).
    m["pages"][2]["rendered"] = True
    m["pages"][2]["text_objects"][0]["translation"] = "bản dịch mới"
    m["pages"][4]["boxes"][0]["x2"] = 999
    m["pages"][4]["boxes"][0]["bubble_mask"]["rows"].append([[5, 50]])
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_key_add_remove_and_type_flips(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    page = m["pages"][1]
    page.pop("clean")
    page["brand_new_key"] = {"nested": [1, 2.5, None, True]}
    page["width"] = 1124.0          # int -> float (== but dumps differ)
    page["rendered"] = 1            # bool -> int (== but dumps differ)
    page["boxes"][0]["x1"] = True   # int -> bool
    page["boxes"][1]["text"] = None
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_page_insert_delete_reorder(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    m["pages"].insert(2, _page(99, "inserted"))
    del m["pages"][0]
    m["pages"].reverse()
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_fresh_load_mutate_save_cycle(manifest_env):
    manifests.save_manifest_raw(CID, _manifest())
    for round_no in range(5):
        m = manifests.load_manifest_raw(CID)  # fresh dict identity
        m["pages"][round_no]["text_objects"][0]["translation"] = f"r{round_no}"
        manifests.save_manifest_raw(CID, m)
        _assert_saved_bytes_exact(manifest_env, m)


def test_normalize_triggering_legacy_state(manifest_env):
    m = _manifest()
    # Legacy shapes normalize_manifest_schema rewrites inside save.
    m["pages"][0]["excluded_regions"] = [{"x1": 1, "y1": 2, "x2": 3, "y2": 4}]
    m["pages"][0].pop("clean_revision", None)
    del m["pages"][1]["boxes"][0]["id"]
    m["pages"][1]["text_objects"][0]["source_boxes"] = [0]  # int ref -> id
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_externalize_mask_mutation_inside_save(manifest_env):
    import base64

    import cv2
    import numpy as np

    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[5:10, 5:10] = 255
    ok, png = cv2.imencode(".png", mask)
    assert ok
    m = _manifest()
    m["pages"][0]["boxes"][0]["mask"] = base64.b64encode(png.tobytes()).decode()
    manifests.save_manifest_raw(CID, m)
    # externalize_page_masks rewrote the box mask to a sidecar ref.
    assert str(m["pages"][0]["boxes"][0]["mask"]).startswith("@mask:")
    _assert_saved_bytes_exact(manifest_env, m)
    # Second save: ref already externalized; fragment must stay exact.
    m["pages"][3]["rendered"] = True
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_top_level_section_mutations(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    m["cast_bible"]["characters"].append({"name": "B", "note": "new"})
    m["finish_blockers"] = [{"page": 3, "reason": "untranslated"}]
    m["workflow"]["stage"] = "render"
    m["new_section"] = {"deep": {"list": [1, [2, [3]]]}}
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_shared_subobject_mutation(manifest_env):
    m = _manifest()
    shared_rows = [[[1, 2]], [[3, 4]]]
    m["pages"][0]["boxes"][0]["bubble_mask"]["rows"] = shared_rows
    m["pages"][1]["boxes"][0]["bubble_mask"]["rows"] = shared_rows
    manifests.save_manifest_raw(CID, m)
    shared_rows.append([[9, 9]])  # mutate via the shared reference
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_scalar_edge_values(manifest_env):
    m = _manifest()
    page = m["pages"][0]
    page["floats"] = [0.1, -0.0, 1e20, 1.5e-7, 123456789.123456789]
    page["big_int"] = 2**70 + 12345
    page["text_edge"] = "dấu \"ngoặc\" \\ gạch \n xuống dòng \t tab \x01"
    page["empty"] = {"s": "", "l": [], "d": {}}
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_tuple_and_int_key_coercion(manifest_env):
    m = _manifest()
    m["pages"][0]["tuple_value"] = (1, 2, 3)      # json dumps as array
    m["pages"][0]["int_keys"] = {1: "a", 2: "b"}  # json coerces keys
    manifests.save_manifest_raw(CID, m)
    raw = (manifest_env / CID / "manifest.json").read_bytes()
    expected = json.dumps(
        m, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert raw == expected
    # Mutate int-keyed dict to the string-keyed twin: dumps identical,
    # fingerprint must not confuse the two saves either way.
    m["pages"][0]["int_keys"] = {"1": "a", "2": "b"}
    m["pages"][0]["tuple_value"] = [1, 2, 3]
    manifests.save_manifest_raw(CID, m)
    _assert_saved_bytes_exact(manifest_env, m)


def test_dirty_hint_does_not_gate_fragment_correctness(manifest_env):
    m = _manifest()
    manifests.save_manifest_raw(CID, m)
    # Mutate page 3 but claim only page 0 is dirty (stale hint): the
    # serialized output must still reflect the real content.
    m["pages"][3]["rendered"] = True
    manifests.save_manifest_raw(CID, m, dirty_page_indices={0})
    _assert_saved_bytes_exact(manifest_env, m)
    m["pages"][4]["rendered"] = True
    manifests.save_manifest_raw(CID, m, dirty_page_indices=())
    _assert_saved_bytes_exact(manifest_env, m)


def _random_mutation(rng: random.Random, m: dict) -> None:
    pages = m["pages"]
    kind = rng.randrange(10)
    page = rng.choice(pages)
    if kind == 0:
        page["rendered"] = not page.get("rendered")
    elif kind == 1:
        page["text_objects"][0]["translation"] = f"t{rng.randrange(10**6)}"
    elif kind == 2:
        page["boxes"][0]["x1"] = rng.randrange(-50, 5000)
    elif kind == 3:
        page["boxes"][0]["bubble_mask"]["rows"].append(
            [[rng.randrange(100), rng.randrange(100, 200)]])
    elif kind == 4:
        page[f"k{rng.randrange(5)}"] = rng.choice(
            [None, True, 1, 1.0, "s", [1, 2], {"a": 1}])
    elif kind == 5:
        page.pop(f"k{rng.randrange(5)}", None)
    elif kind == 6:
        pages.insert(rng.randrange(len(pages) + 1), _page(rng.randrange(1000)))
    elif kind == 7 and len(pages) > 2:
        pages.pop(rng.randrange(len(pages)))
    elif kind == 8:
        rng.shuffle(pages)
    else:
        m["cast_bible"]["characters"].append(
            {"name": f"C{rng.randrange(100)}", "note": "fuzz"})


def test_randomized_mutation_fuzz(manifest_env):
    rng = random.Random(20261221)
    m = _manifest(8)
    manifests.save_manifest_raw(CID, m)
    for _ in range(120):
        for _ in range(rng.randrange(1, 4)):
            _random_mutation(rng, m)
        manifests.save_manifest_raw(CID, m)
        _assert_saved_bytes_exact(manifest_env, m)


# ---------------------------------------------------------------------------
# Fragment reuse is real (not a disguised full dump)
# ---------------------------------------------------------------------------

def test_fragment_reuse_after_single_page_mutation(manifest_env):
    m = _manifest(10)
    manifests.save_manifest_raw(CID, m)
    cache = manifests._FRAGMENT_CACHE
    key = str(manifest_env / CID / "manifest.json")
    before = dict(cache[key])
    assert len(before) == 10
    m["pages"][5]["rendered"] = True
    manifests.save_manifest_raw(CID, m)
    after = cache[key]
    reused = sum(1 for fp, frag in after.items()
                 if fp in before and before[fp] is frag)
    assert reused == 9  # only the mutated page re-serialized


def test_fragment_cache_bounded_across_chapters(manifest_env):
    for n in range(12):
        cid = f"a1b2c3{n:02d}"
        m = _manifest(3)
        m["chapter_id"] = cid
        manifests.save_manifest_raw(cid, m)
    assert len(manifests._FRAGMENT_CACHE) <= manifests._FRAGMENT_CACHE_MAX_CHAPTERS


# ---------------------------------------------------------------------------
# (b) Crash consistency: .bak recovery still works
# ---------------------------------------------------------------------------

def test_crash_between_rotation_renames_recovers_bak(manifest_env, monkeypatch):
    manifests.save_manifest_raw(CID, _manifest(marker="v1"))
    real_replace = manifests.atomic_replace
    state = {"rotated": False}

    def flaky_replace(src, dst, *a, **kw):
        # Simulate process death after backup rotation: the rotation
        # rename lands, then every subsequent rename fails (the retry
        # loop cannot recover a dead process).
        if state["rotated"]:
            raise OSError("simulated crash after backup rotation")
        result = real_replace(src, dst, *a, **kw)
        if str(dst).endswith("manifest.json.bak"):
            state["rotated"] = True
        return result

    monkeypatch.setattr(manifests, "atomic_replace", flaky_replace)
    with pytest.raises(OSError):
        manifests.save_manifest_raw(CID, _manifest(marker="v2"))
    assert state["rotated"]
    monkeypatch.setattr(manifests, "atomic_replace", real_replace)
    recovered = manifests.load_manifest_raw(CID)
    assert recovered["pages"][0]["boxes"][0]["text"] == "v1"


def test_truncated_tmp_and_missing_final_recovers(manifest_env):
    manifests.save_manifest_raw(CID, _manifest(marker="v1"))
    manifests.save_manifest_raw(CID, _manifest(marker="v2"))
    chapter_dir = manifest_env / CID
    (chapter_dir / "manifest.json").unlink()
    (chapter_dir / "manifest.json.deadbeef.tmp").write_bytes(b'{"pages": [')
    recovered = manifests.load_manifest_raw(CID)
    assert recovered["pages"][0]["boxes"][0]["text"] == "v1"


def test_corrupt_final_falls_back_to_bak(manifest_env):
    manifests.save_manifest_raw(CID, _manifest(marker="v1"))
    manifests.save_manifest_raw(CID, _manifest(marker="v2"))
    (manifest_env / CID / "manifest.json").write_bytes(b'{"pages": [')
    recovered = manifests.load_manifest_raw(CID)
    assert recovered["pages"][0]["boxes"][0]["text"] == "v1"


# ---------------------------------------------------------------------------
# (c) Concurrent saves do not corrupt
# ---------------------------------------------------------------------------

def test_concurrent_saves_same_chapter(manifest_env):
    manifests.save_manifest_raw(CID, _manifest(marker="seed"))
    errors: list[BaseException] = []

    def worker(tag: str) -> None:
        try:
            for i in range(15):
                m = _manifest(marker=f"{tag}-{i}")
                manifests.save_manifest_raw(CID, m)
        except BaseException as exc:  # noqa: BLE001 - collected for assert
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    raw = (manifest_env / CID / "manifest.json").read_bytes()
    parsed = json.loads(raw)  # must parse: no torn writes
    # Final file is one worker's complete manifest, byte-exact for it.
    marker = parsed["pages"][0]["boxes"][0]["text"]
    expected = json.dumps(
        manifests.normalize_manifest_schema(parsed) or parsed,
        ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert raw == expected
    assert marker.startswith("t")


def test_concurrent_saves_distinct_chapters(manifest_env):
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        cid = f"b1b2c3{n:02d}"
        try:
            for i in range(10):
                m = _manifest(4, marker=f"w{n}-{i}")
                m["chapter_id"] = cid
                manifests.save_manifest_raw(cid, m)
                loaded = manifests.load_manifest_raw(cid)
                assert loaded["pages"][0]["boxes"][0]["text"] == f"w{n}-{i}"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
