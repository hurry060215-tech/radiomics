"""Wizard commands preserve the blinded workflow and paired-region CLI contracts."""

from pathlib import Path

import pytest

pytest.importorskip("tkinter")
WIZARD = Path(__file__).resolve().parents[1] / "examples" / "wizard"


@pytest.fixture(autouse=True)
def wizard_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(WIZARD))


def test_delayed_evaluation_uses_the_retained_digest_and_distinct_output(tmp_path):
    from external import external_command
    from validation_fields import fresh_run_directory

    prior = tmp_path / "yesterday" / "predictions"
    prior.mkdir(parents=True)
    (prior / "prediction-lock.json").write_text("changed since the prediction")
    labels = tmp_path / "outcomes.csv"
    labels.write_text("ID,target\n")
    root = fresh_run_directory(str(tmp_path), "外院评价")
    fields = dict(run=str(prior.parent), labels=str(labels), lock_sha="A" * 64, labels_sha="")
    args = external_command("evaluate", fields, root)
    assert args[2:] == [
        "evaluate",
        "--run",
        str(prior),
        "--labels",
        str(labels),
        "--expected-lock-sha256",
        "a" * 64,
        "--output",
        str(root / "evaluation"),
    ]
    assert not root.exists()
    fields["lock_sha"] = "1234"
    with pytest.raises(ValueError, match="64"):
        external_command("evaluate", fields, root)


def test_predict_requires_explicit_study_type_and_complete_linkage_pair(tmp_path):
    from external import external_command

    model = tmp_path / "m.rad-inference"
    study = tmp_path / "unlabeled.json"
    model.touch()
    study.touch()
    fields = dict(
        model=str(model),
        study=str(study),
        study_type="",
        development_linkage="",
        external_linkage="",
    )
    out = tmp_path / "new"
    with pytest.raises(ValueError, match="研究类型"):
        external_command("predict", fields, out)
    fields["study_type"] = "独立外院队列"
    fields["development_linkage"] = str(tmp_path / "development.csv")
    with pytest.raises(ValueError, match="同时提供"):
        external_command("predict", fields, out)
    fields["development_linkage"] = ""
    cmd = external_command("predict", fields, out)
    assert cmd[cmd.index("--study-type") + 1] == "independent_site"
    assert "--labels" not in cmd and not out.exists()


def test_regions_passes_radii_feature_scope_and_preview_to_existing_script(tmp_path):
    from regions import region_command

    cohort = tmp_path / "paired inputs.csv"
    cohort.touch()
    out = tmp_path / "run"
    fields = dict(
        cohort=str(cohort),
        inner_mm="0.5",
        outer_mm="3",
        drift="0.001",
        bins="32",
        label="2",
        full=True,
        preview=True,
    )
    cmd = region_command(fields, out)
    assert Path(cmd[1]).name == "paired_roi_ring.py"
    assert cmd[2:] == [
        "--cohort",
        str(cohort),
        "--inner-mm",
        "0.5",
        "--outer-mm",
        "3.0",
        "--bin-count",
        "32",
        "--roi-label",
        "2",
        "--max-header-drift-mm",
        "0.001",
        "--output",
        str(out / "paired-regions"),
        "--full",
        "--preview",
    ]
    assert not out.exists()
    fields["outer_mm"] = "0.5"
    with pytest.raises(ValueError, match="外环半径"):
        region_command(fields, out)
