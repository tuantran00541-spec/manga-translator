"""Clean-pipeline fingerprint stale detection tests."""
from __future__ import annotations


def test_pipeline_fingerprint_stale_detection():
    from app.manifest_utils import stale_clean_by_fingerprint
    from app.page_processing import compute_clean_pipeline_fingerprint

    class DummyDet:
        pass

    class DummyInp:
        lama_model_path = ""

    fp = compute_clean_pipeline_fingerprint(DummyDet(), DummyInp())
    assert len(fp) == 16
    manifest = {
        "pages": [
            {"clean": "c0.png", "clean_pipeline_fingerprint": fp},
            {"clean": "c1.png", "clean_pipeline_fingerprint": "old_fp_00000000"},
            {"clean": "c2.png"},  # legacy/mock without recorded fingerprint stays intact
        ]
    }
    assert stale_clean_by_fingerprint(manifest, fp) == [1]


def test_clean_pipeline_fingerprint_tracks_clean_path_source_changes(tmp_path, monkeypatch):
    from app import page_processing as pp

    required = {
        "app/parameters.py",
        "app/detector/mask_builder.py",
        "app/inpaint/lama_inpainter.py",
    }
    listed = set(pp._CLEAN_PIPELINE_SOURCE_FILES)
    assert required <= listed
    assert all((pp._APP_ROOT / rel).is_file() for rel in listed)

    class DummyDet:
        pass

    class DummyInp:
        lama_model_path = ""

    source = tmp_path / "covered.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(pp, "_CLEAN_PIPELINE_SOURCE_FILES", (str(source),))

    pp._file_digest_token.cache_clear()
    first = pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp())
    pp._file_digest_token.cache_clear()
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) == first

    source.write_text("VALUE = 2  # edited\n", encoding="utf-8")
    pp._file_digest_token.cache_clear()
    assert pp.compute_clean_pipeline_fingerprint(DummyDet(), DummyInp()) != first
    pp._file_digest_token.cache_clear()
