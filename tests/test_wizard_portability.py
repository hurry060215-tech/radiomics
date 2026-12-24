"""Command portability, cancellation, and argument parsing for local studies."""

import importlib
import json
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

WIZARD = Path(__file__).resolve().parents[1] / "examples/wizard"


@pytest.fixture
def runner_module(monkeypatch):
    monkeypatch.syspath_prepend(str(WIZARD))
    return importlib.import_module("runner")


def test_recipe_never_expands_embedded_templates_or_stores_machine_paths(runner_module, tmp_path):
    work = tmp_path / "project"
    out = work / "run"
    external = tmp_path / "{output}-record.csv"
    external.write_text("study")
    cmd = [
        sys.executable,
        "-c",
        "import pathlib,sys;assert sys.argv[2]=='{output}';"
        "pathlib.Path(sys.argv[3].split('=',1)[1]).write_text(pathlib.Path(sys.argv[1]).read_text())",
        external,
        "{output}",
        "--table=" + str(out / "value-{repo}.txt"),
    ]
    runner_module.run([cmd], out, lambda _: None)
    content = (out / "workflow.json").read_text(encoding="utf8")
    recipe = json.loads(content)
    assert recipe["input_count"] == 1
    assert recipe["commands"][0][3] == "{input:1}"
    assert "{output}/value-{repo}.txt" in content
    assert str(runner_module.ROOT) not in str(recipe) and str(tmp_path) not in str(recipe)
    repeat = tmp_path / "new-{python}"
    replay = [sys.executable, str(out / "replay.py"), str(repeat)]
    missing = subprocess.run(replay, capture_output=True)
    assert missing.returncode != 0 and not repeat.exists()
    subprocess.run([*replay, "--input", external], check=True)
    assert (repeat / "value-{repo}.txt").read_text() == "study"


def test_cancel_silent_process_and_reopen_receipt(runner_module, tmp_path):
    workspace = importlib.import_module("workspace")
    root = workspace.create_project(tmp_path / "root")
    out = root / "stopped"
    stop = threading.Event()
    # Set the event only after the worker has started. No following stdout will
    # be available to wake an implementation which only checks between lines.
    code = "import time;print('ready',flush=True);time.sleep(20)"
    second = "from pathlib import Path;import sys;Path(sys.argv[1]).touch()"

    def notify(message):
        if message == "ready":
            stop.set()

    with pytest.raises(CancelledError):
        runner_module.run(
            [[sys.executable, "-c", code], [sys.executable, "-c", second, out / "bad"]],
            out,
            notify,
            cancel=stop,
        )
    receipt = workspace.runs(root)[0][1]
    assert receipt["status"] == "cancelled" and receipt["finished"]
    assert len(receipt["steps"]) == 1 and receipt["steps"][0]["exit_code"] != 0
    assert "已取消" in (out / "results.html").read_text(encoding="utf-8")
    assert not (out / "bad").exists()


def test_pre_cancel_never_launches_a_worker(runner_module, tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("worker launched after cancellation")

    monkeypatch.setattr(runner_module.subprocess, "Popen", reject)
    stop = threading.Event()
    stop.set()
    out = tmp_path / "cancelled"
    with pytest.raises(CancelledError):
        runner_module.run([[sys.executable, "-c", "pass"]], out, lambda _: None, cancel=stop)
    data = json.loads((out / "receipt.json").read_bytes())
    assert data["status"] == "cancelled" and data["steps"] == []


def test_dash_prefixed_values_are_one_argument(runner_module, tmp_path):
    pytest.importorskip("tkinter")
    table = importlib.import_module("study_pages")
    path = tmp_path / "study.csv"
    columns = ["--patient", "outcome", "split", "age"]
    path.write_text(",".join(columns) + "\n")
    fields = dict(
        table=str(path),
        patient="--patient",
        outcome="outcome",
        split="split",
        center="",
        train="-train",
        test="--holdout",
        positive="-1",
        method="mrmr",
        threshold="0.5",
        variance="0",
        correlation="0.9",
        folds="3",
        **{"top-k": "1"},
    )
    cmd = table.table_command("study", fields, columns, ["age"], [], tmp_path / "output")
    assert {
        "--patient=--patient",
        "--positive=-1",
        "--train-label=-train",
        "--validation-label=--holdout",
    } <= set(cmd)


def test_join_with_hyphenated_source_keys(runner_module, tmp_path):
    pytest.importorskip("tkinter")
    table = importlib.import_module("study_pages")
    base = tmp_path / "study.csv"
    base.write_text("--subject,age\n001,38\n")
    extra = tmp_path / "extra.csv"
    extra.write_text("--id,event\n001,1\n")
    out = tmp_path / "joined"
    fields = dict(
        table=str(base),
        id="--subject",
        sheet="",
        clinical=str(extra),
        clinical_key="--id",
        followup="",
    )
    cmd = table.table_command("assemble", fields, ["--subject", "age"], [], [], out)
    runner_module.run([cmd], out, lambda _: None)
    assert (out / "data/cohort.csv").read_text().splitlines() == ["--subject,age,event", "001,38,1"]
