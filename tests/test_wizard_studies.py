"""Local project recipes and cross-step identity checks without requiring a display."""

import csv
import importlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def wizard(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "examples" / "wizard"
    monkeypatch.syspath_prepend(str(folder))
    return tuple(importlib.import_module(name) for name in ("analysis_io", "workspace", "runner"))


def test_reopen_finds_completed_and_failed_runs_without_executing_recipes(wizard, tmp_path):
    io, workspace, runner = wizard
    project = workspace.create_project(tmp_path / "project")
    with pytest.raises(FileExistsError):
        workspace.create_project(project)
    with pytest.raises(ValueError):
        workspace.open_project(tmp_path)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("participant,age\n001,38\n002,\n")
    b.write_text("id,event\n002,1\n001,0\n")

    def run(out):
        cmd = [
            sys.executable,
            io.__file__,
            "assemble",
            "--input",
            a,
            "--id",
            "participant",
            "--add",
            b,
            "id",
            "--output",
            out / "data",
        ]
        runner.run([cmd], out, lambda _: None)

    run(project / "first")
    joined = project / "first/data/cohort.csv"
    assert joined.read_text().splitlines() == ["participant,age,event", "001,38,0", "002,,1"]
    b.write_text("id,event\n002,1\n")
    with pytest.raises(RuntimeError):
        run(project / "second")
    assert (project / "second/data/unmatched.csv").is_file()
    saved = workspace.runs(project)
    assert [r["status"] for _, r in saved] == ["failed", "success"]
    assert saved[-1][1]["activity"][0]["population"]["included"] == 2
    assert joined.read_text().splitlines()[1] == "001,38,0"


def test_large_selection_fits_windows_argv_and_requires_unchanged_columns(wizard, tmp_path):
    from argparse import Namespace

    io, _, _ = wizard
    path = tmp_path / "input.csv"
    names = ["ID", *[f"wavelet-LLL_firstorder_value_{i}" for i in range(1967)]]
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerow(names)
    args = Namespace(
        table=path,
        header=io.column_digest(names),
        features=io.encode_selection(names, names[1:]),
        categorical="[]",
    )
    assert len(args.features) < 20
    assert io.expand_selection(args)["features"] == names[1:]
    path.write_text("ID,changed\n")
    with pytest.raises(ValueError, match="表头"):
        io.expand_selection(args)


def test_case_count_is_independent_of_the_survival_time_unit(wizard, tmp_path):
    _, workspace, _ = wizard
    report = tmp_path / "report"
    report.mkdir()
    (report / "summary.json").write_text(
        json.dumps(dict(n_input=12, n_included=11, n_excluded=1, unit="months"))
    )
    (report / "exclusions.csv").write_text("patient_id,reason\n01,missing_event\n")
    flow = workspace.population(tmp_path)
    assert flow["unit"] == "患者" and flow["included"] == 11
    assert "missing_event" in flow["reason"]


def test_delta_dispatch_pairs_keys_and_missing_denominators(wizard, tmp_path, native_backend):
    io, _, _ = wizard
    table = tmp_path / "visits.csv"
    header = "ID,patient_id,timepoint,lesion_id,modality,region,x"
    table.write_text(header + "\nS1,001,T1,L,CT,roi,4\nS2,001,T0,L,CT,roi,0\n")
    out = tmp_path / "delta"
    io.main(
        [
            "dispatch",
            "--table",
            str(table),
            "--header",
            io.column_digest(header.split(",")),
            "--features",
            "[[6,7]]",
            "delta",
            "--",
            "--id",
            "ID",
            "--patient",
            "patient_id",
            "--time",
            "timepoint",
            "--lesion",
            "lesion_id",
            "--modality",
            "modality",
            "--region",
            "region",
            "--baseline",
            "T0",
            "--followup",
            "T1",
            "--zero",
            "missing",
            "--output",
            str(out),
        ]
    )
    assert json.loads((out / "summary.json").read_text(encoding="utf8"))["n_pairs"] == 1
    import ov_radiomics as rad

    row = rad.read_feature_table(out / "delta.csv").features.iloc[0, 1:]
    assert float(row.iloc[0]) == 4 and row.isna().sum() == 2


def test_filtered_wizard_reuses_native_profile_and_cohort_contract(
    wizard, tmp_path, native_backend
):
    pytest.importorskip("SimpleITK")
    pytest.importorskip("pywt")
    import subprocess

    import cohort_io
    import demo

    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    import numpy as np

    z, y, x = np.indices((9, 10, 10))
    voxels = x * x + 3 * y + z
    roi = (z - 4) ** 2 + (y - 5) ** 2 + (x - 5) ** 2 < 12
    demo.write_nifti(images / "001.nii", voxels, is_mask=False)
    demo.write_nifti(masks / "001.nii", roi, is_mask=True)
    out = tmp_path / "analysis"
    steps = cohort_io.workflow_commands(
        images,
        masks,
        out,
        profile="standard",
        bins=12,
        preparation=[
            dict(operation="clip_range", lower=0, upper=100),
            dict(operation="normalize", method="z_score", statistics="roi"),
        ],
    )
    out.mkdir()
    for cmd in steps:
        subprocess.run(cmd, check=True)
    (out / "inputs/roles.json").write_text('{"roles":{"numeric":[],"categorical":[]}}')
    config = out / "inputs/study.json"
    subprocess.run(
        [
            sys.executable,
            cohort_io.__file__,
            "study",
            "--inputs",
            out / "inputs",
            "--extraction",
            out / "extraction",
            "--profile",
            "standard",
            "--output",
            config,
        ],
        check=True,
    )
    assert len(json.loads(config.read_text())["numeric_features"]) == 1130
