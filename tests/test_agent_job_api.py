from __future__ import annotations

import shlex
import sys
import time

from app.agent import repl, sandbox


def _command(script: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"


def test_job_public_output_api_exposes_captured_output(tmp_path):
    script = (
        "import time; "
        "print('first-line', flush=True); "
        "time.sleep(0.4); "
        "print('second-line', flush=True)"
    )
    job = sandbox.Job(
        _command(script),
        sandbox.Policy("full-access", True),
        tmp_path,
    )
    try:
        deadline = time.time() + 5
        while job.output_size() == 0 and time.time() < deadline:
            time.sleep(0.01)
        first_size = job.output_size()
        assert first_size > 0
        while job.output_size() <= first_size and time.time() < deadline:
            time.sleep(0.01)
        assert job.output_size() > first_size
        job.join_output(10)
        text = job.output_text()
        assert "first-line" in text
        assert "second-line" in text
    finally:
        job.stop()


def test_repl_run_output_is_private_and_accessors_work(tmp_path):
    import types

    kernel = types.SimpleNamespace(job=None, close=lambda: None)
    run = repl.Run(kernel, tmp_path, "run1", "")
    (tmp_path / "run1.out").write_bytes(b"hello\n")
    assert not hasattr(run, "out")
    assert run.output_text() == "hello\n"
    assert run.output_size() == 6
    assert run.read() == "hello\n"
    run.join_output(1)
    run.stop()
    assert not (tmp_path / "run1.out").exists()
