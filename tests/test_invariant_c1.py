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


