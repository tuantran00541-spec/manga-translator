import json

from scripts.ai_mode_run import _checkpoint_dir, _write_checkpoint


def test_checkpoint_retains_live_ledger_and_manifest(tmp_path):
    root = tmp_path / "processed"
    chapter = root / "abc123"
    chapter.mkdir(parents=True)
    (chapter / "manifest.json").write_text('{"pages":[{"text_objects":[{"translation":"hello"}]}]}')
    out = tmp_path / "output"
    job = {"chapter_id":"abc123", "status":"running",
           "request_ledger":{"requests":7,"known_cost_usd":.02,"attempts":[{"status":200}]}}
    _write_checkpoint(out, job, processed_root=root)
    data = json.loads((out / "checkpoint.json").read_text())
    assert data["partial"]
    assert data["job_snapshot"]["request_ledger"]["requests"] == 7
    assert data["manifest"]["pages"][0]["text_objects"][0]["translation"] == "hello"
    assert data["manifest_status"] == "captured"
    assert not list(out.glob("*.tmp"))
    job["status"] = "cancelled"
    _write_checkpoint(out, job, processed_root=root)
    assert json.loads((out / "checkpoint.json").read_text())["partial"]


def test_checkpoint_does_not_follow_invalid_chapter_id(tmp_path):
    job = {"chapter_id":"../outside", "status":"running"}
    _write_checkpoint(tmp_path, job, processed_root=tmp_path)
    data = json.loads((tmp_path / "checkpoint.json").read_text())
    assert data["manifest"] is None
    assert data["manifest_status"] == "not_available"


def test_checkpoint_preserves_previous_snapshot_if_replace_fails(tmp_path, monkeypatch):
    from scripts import ai_mode_run
    import pytest
    _write_checkpoint(tmp_path, {"status":"running","chapter_id":None})
    def fail(*args):
        raise OSError("simulated cancel")
    monkeypatch.setattr(ai_mode_run.os, "replace", fail)
    with pytest.raises(OSError):
        _write_checkpoint(tmp_path, {"status":"cancelled","chapter_id":None})
    assert json.loads((tmp_path / "checkpoint.json").read_text())["job_snapshot"]["status"] == "running"
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_explicit_output(tmp_path):
    assert _checkpoint_dir(str(tmp_path), None) == tmp_path
    assert _checkpoint_dir(None, None) is None
