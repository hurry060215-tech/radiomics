"""Acceptance checks for the local wizard's editable command recipes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

WIZARD = Path(__file__).resolve().parents[1] / "examples" / "wizard"


def test_replay_uses_new_output_and_preserves_original(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(WIZARD))
    import runner

    out = tmp_path / "first"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path;import sys;Path(sys.argv[1]).write_text('sample,mean\\nA,2.0')",
        str(out / "features.csv"),
    ]
    runner.run([command], out, lambda _: None)
    assert json.loads((out / "receipt.json").read_text(encoding="utf-8"))["status"] == "success"
    assert "{output}/features.csv" in (out / "workflow.json").read_text(encoding="utf-8")
    rerun = tmp_path / "repeat"
    subprocess.run([sys.executable, str(out / "replay.py"), str(rerun)], check=True)
    assert (out / "features.csv").read_bytes() == (rerun / "features.csv").read_bytes()
    with pytest.raises(FileExistsError):
        runner.run([command], out, lambda _: None)


def test_failed_job_has_log_receipt_and_no_following_step(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(WIZARD))
    import runner

    out = tmp_path / "failed"
    with pytest.raises(RuntimeError):
        runner.run(
            [
                [sys.executable, "-c", "raise SystemExit(4)"],
                [sys.executable, "-c", "raise AssertionError()"],
            ],
            out,
            lambda _: None,
        )
    receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "failed"
    assert receipt["steps"] == [{"step": 1, "exit_code": 4}]
    assert (out / "results.html").exists()
