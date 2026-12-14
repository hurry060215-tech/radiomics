"""Task-level contract tests for installed recipes and patient-keyed replay."""

import json

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics.__main__ import main


def test_catalog_and_cli_select_a_named_study(capsys):
    tasks = rad.recipes.catalog()
    assert tasks.number.tolist() == list(range(1, 17))
    assert tasks.title.is_unique and tasks.method.is_unique
    main(["recipe"])
    assert "Multisequence MRI" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["recipe", "11"])
    with pytest.raises(ValueError, match="recipe number"):
        rad.recipes.prepare(17)
    with pytest.raises(ValueError, match="clinical/outcome"):
        rad.recipes.prepare(1, images={"CT": []})


def test_templates_have_the_actual_file_headers_and_leave_existing_inputs_intact(tmp_path):
    for number in range(1, 17):
        directory = tmp_path / f"topic-{number}"
        main(["recipe", str(number), "--templates", "--output", str(directory)])
        table = pd.read_csv(directory / "patients.csv")
        assert table.empty and {"patient_id", "split"} <= set(table)
        if number == 15:
            assert {"calibration", "center", "sex", "age", "rad_001"} <= set(table)
        seq = rad.recipes.catalog().iloc[number - 1].sequences
        expected = set(seq.split(", ")) if seq else set()
        assert {p.stem for p in directory.glob("*.csv")} == {"patients", *expected}
        for name in expected:
            columns = set(pd.read_csv(directory / (name + ".csv")))
            assert {"sample_id", "patient_id", "image", "mask", "roi_label"} <= columns
            if number == 10:
                assert {"lesion_id", "region", "modality"} <= columns
        with pytest.raises(FileExistsError):
            rad.recipes.templates(number, directory)


def test_join_reorders_scans_and_rejects_identity_and_label_errors():
    sample = rad.recipes.prepare(3)
    clinical = sample.data.iloc[::-1].reset_index(drop=True)
    joined = rad.recipes.prepare(3, data=clinical, images=sample.images)
    assert [s.metadata["patient_id"] for s in joined.images["CT"]] == clinical.patient_id.tolist()
    assert joined.audit.patient_id.tolist() == clinical.patient_id.tolist()
    explicit = clinical.copy()
    explicit.attrs.clear()
    simulated = rad.recipes.prepare(3, data=explicit, images=sample.images, synthetic=True)
    assert simulated.synthetic and simulated.data.attrs["ov_radiomics_synthetic"]
    with pytest.raises(ValueError, match="outcome 0 or 1"):
        rad.recipes.prepare(3, data=clinical.assign(outcome=2), images=sample.images)
    for key in ("", " 01", clinical.patient_id[1]):
        bad = clinical.copy()
        bad.loc[0, "patient_id"] = key
        with pytest.raises(ValueError, match="identifier|unique"):
            rad.recipes.prepare(3, data=bad, images=sample.images)
    with pytest.raises(ValueError, match="Patient keys"):
        rad.recipes.prepare(3, data=clinical, images={"CT": sample.images["CT"][1:]})
    with pytest.raises(ValueError, match="named sequences"):
        rad.recipes.prepare(8, data=clinical, images=sample.images)
    with pytest.raises(ValueError, match="missing outcomes"):
        rad.recipes.prepare(3, data=clinical.assign(outcome=np.nan), images=sample.images)


def test_delayed_outcomes_are_held_back_and_rechecked(tmp_path):
    sample = rad.recipes.prepare(2)
    measured = rad.recipes.measure(sample)
    destination = tmp_path / "study"
    with pytest.raises(ValueError, match="Synthetic"):
        rad.recipes.run(measured, destination, study_type="independent_site")
    assert not destination.exists()
    result = rad.recipes.run(measured, destination)
    site = destination / "recipient"
    assert "outcome" not in pd.read_csv(site / "features.csv")
    assert result.metrics.predicted.iloc[0] == 16
    assert result.metrics.scored.iloc[0] == 15
    assert result.summary["synthetic"]
    locks = result.summary["validation"]
    assert locks["study_type"] == "synthetic"
    report = rad.validation.verify_archive(
        site / "predictions", site / "evaluation", expected_evaluation_sha256=locks["evaluation"]
    )
    assert report["prediction_lock_sha256"] == locks["predictions"]
    assert "metrics" not in measured.tables
    with pytest.raises(FileExistsError):
        rad.recipes.run(measured, destination)
    with pytest.raises(ValueError, match="unlabeled"):
        result.predict(sample.data)
    (site / "predictions/predictions.csv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError):
        rad.validation.verify_archive(
            site / "predictions",
            site / "evaluation",
            expected_evaluation_sha256=locks["evaluation"],
        )


def test_same_center_is_not_an_independent_site(tmp_path):
    sample = rad.recipes.prepare(2)
    data = sample.data.assign(center="A")
    data.attrs.clear()
    params = rad.recipes.prepare(2, data=data, images=sample.images)
    measured = rad.recipes.measure(params)
    with pytest.raises(ValueError, match="design"):
        rad.recipes.run(measured, tmp_path / "a")
    with pytest.raises(ValueError, match="disjoint"):
        rad.recipes.run(measured, tmp_path / "b", study_type="independent_site")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    run = rad.recipes.run(measured, tmp_path / "c", study_type="retrospective_temporal")
    assert run.summary["validation"]["study_type"] == "retrospective_temporal"


def test_repeated_sequence_warning_survives_normalization_and_export(tmp_path):
    original = rad.recipes.prepare(9)
    images = dict(original.images)
    images["ADC"] = images["T1"]
    inspected = rad.recipes.prepare(9, data=original.data, images=images)
    assert inspected.audit.query("sequence == 'ADC'").identical_image_to.eq("T1").all()
    run = rad.recipes.run(rad.recipes.measure(inspected), tmp_path / "study")
    assert run.summary["image_checks"] == {"repeated_sequences": 64, "shared_across_patients": 0}
    assert "Review repeated input images" in (run.path / "index.html").read_text(encoding="utf8")


def test_combat_calibration_is_disjoint_and_required_for_new_tables(tmp_path):
    data = rad.recipes.prepare(15).data.copy()
    data.attrs.clear()
    with pytest.raises(ValueError, match="calibration"):
        rad.recipes.measure(rad.recipes.prepare(15, data=data))
    data["calibration"] = data.split.eq("val").astype(int)
    with pytest.raises(ValueError, match="cannot calibrate"):
        rad.recipes.measure(rad.recipes.prepare(15, data=data))
    data["calibration"] = 0
    data.loc[data.query("split == 'train'").groupby("center").head(12).index, "calibration"] = 1
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    measured = rad.recipes.measure(rad.recipes.prepare(15, data=path))
    pilot = measured.tables["calibration_ids"]
    assert len(pilot) == 36 and set(pilot.patient_id).isdisjoint(measured.data.patient_id)


def test_saved_model_replays_unlabeled_rows_after_ordinal_and_column_changes(tmp_path):
    out = tmp_path / "study"
    main(["recipe", "3", "--output", str(out)])
    receipt = json.loads((out / "recipe.json").read_bytes())
    assert receipt["verified_rows"] == receipt["validation_rows"] == 16
    assert receipt["maximum_error"] < 1e-10
    assert (out / "results/figures/figure-01.svg").is_file()
    assert (out / "stacked.rad").is_file()
    frame = pd.read_csv(out / "unlabeled.csv", dtype=str)
    assert {"patient_id", "age", "BMI"} <= set(frame)
    assert {"outcome", "split"}.isdisjoint(frame)

    def replay(table):
        return rad.recipes.predict(out, table).set_index("patient_id").probability.sort_index()

    pd.testing.assert_series_equal(replay(frame), replay(frame.iloc[::-1, ::-1]), check_exact=True)
    assert (out / "replay.py").is_file()
