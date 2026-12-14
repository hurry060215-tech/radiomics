"""Exercise the same package entry points an external adapter will expose."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.mark.parametrize("trees", [50, 100, 200])
def test_unanimous_native_forest_returns_exact_probabilities(trees):
    frame = pd.DataFrame(
        {
            "patient_id": [f"P{i}" for i in range(80)],
            "split": ["train"] * 80,
            "signal": [0.0] * 40 + [5.0] * 40,
            "outcome": [0] * 40 + [1] * 40,
        }
    )
    result = rad.Radiomics(frame, features=["signal"]).train(
        cv=3,
        inner_cv=2,
        models=["RandomForest"],
        model_params={"RandomForest": {"trees": trees}},
    )
    np.testing.assert_array_equal(
        result.models["RandomForest"].predict_proba(frame)[:, 1], frame.outcome.to_numpy()
    )


def test_measured_features_keep_identity_and_protocol_through_joins_and_reload(tmp_path):
    cohort = rad.Radiomics.from_images(rad.datasets.phantom())
    assert len(cohort.features) == 107
    assert cohort.input_protocol["features"]["original_shape_MeshVolume"]["unit"] == "mm3"
    saved = tmp_path / "sample.csv"
    cohort.extraction.feature_table.save(saved)
    restored = rad.Radiomics.from_features(saved)
    assert restored.input_protocol == cohort.input_protocol
    changed = restored.input_protocol
    changed["features"].clear()
    assert restored.input_protocol == cohort.input_protocol
    metadata = pd.DataFrame({"scan": ["synthetic-image"], "age": [37], "outcome": [1]})
    attached = restored.join(metadata, key="scan", predictors=["age"])
    assert len(attached.features) == 108 and "outcome" not in attached.features
    assert "age" not in restored.data
    assert attached.data.attrs == restored.data.attrs
    with pytest.raises(ValueError, match="assignments"):
        restored.join(metadata.assign(patient_id="other"), key="scan")


def test_external_table_join_keeps_leading_zero_and_rejects_ambiguous_identity(tmp_path):
    path = tmp_path / "features.csv"
    path.write_text("record,subject,volume\n0001,001,2\n0002,001,3\n0003,002,5\n")
    cohort = rad.Radiomics(path, features=["volume"], sample="record", patient="subject")
    clinical = pd.DataFrame({"subject": ["002", "001"], "age": [39, 65]})
    result = cohort.join(clinical, on="subject", predictors=["age"])
    assert result.data.age.tolist() == [65, 65, 39]
    assert result.data.record.tolist() == ["0001", "0002", "0003"]
    with pytest.raises(ValueError, match="ID sets"):
        cohort.join(clinical.head(1), on="subject")
    with pytest.raises(ValueError, match="unique"):
        cohort.join(pd.concat([clinical, clinical]), on="subject")
    with pytest.raises(ValueError, match="overlapping"):
        result.join(clinical, on="subject")
    with pytest.raises(ValueError, match="predictors"):
        rad.Radiomics(path, features=["subject"], sample="record", patient="subject")


def test_in_memory_measurement_checks_survive_pandas_subsets(native_backend):
    from ov_radiomics._native_common import numeric_buffer

    def measured(unit):
        return rad.Radiomics.from_features(
            rad.FeatureTable(
                dict(
                    samples=[dict(sample_id=f"S{i}", patient_id=f"P{i}") for i in range(40)],
                    features=[dict(name="volume", definition="Volume", unit=unit)],
                    data=numeric_buffer([[i % 7] for i in range(40)]),
                    effective_parameters={},
                    quality=[],
                )
            )
        )

    clinical = pd.DataFrame(
        {
            "ID": [f"S{i}" for i in range(40)],
            "split": ["train"] * 32 + ["test"] * 8,
            "outcome": [0, 1] * 20,
        }
    )
    model = measured("mm3").join(clinical).train(cv=3, inner_cv=2).models["LR"]
    altered = measured("cm3").data.tail(8)
    with pytest.raises(ValueError, match="volume"):
        model.predict_proba(altered)
    with pytest.raises(ValueError, match="volume"):
        model.predict(altered, cohort="test")


@pytest.mark.parametrize("ranking", ["mrmr", "rfe"])
def test_native_ranked_pipeline_fits_folds_and_reloads_without_labels(tmp_path, ranking):
    frame = rad.datasets.binary().dropna(subset=["outcome"])
    names = ["age", "volume", "noise", "texture"]
    selector = rad.FeatureSelector(
        backend="rust", univariate=None, lasso=False, ranking=ranking, top_k=2
    )

    def fit(data):
        return rad.Radiomics(data, features=names).train(
            validation_label="val", selector=selector, cv=3, inner_cv=2
        )

    result = fit(frame)
    run = result.to_dict()["models"][0]
    for fold in run["outer_folds"]:
        assert len(fold["fit"]["selector"]["ranking"]) == 2
        assert not set(fold["fit"]["training_patients"]).intersection(
            fold["partition"]["validation_patients"]
        )
    held = frame.split == "val"
    changed = frame.copy()
    changed.loc[held, "volume"] = 999999
    repeated = fit(changed)
    pd.testing.assert_frame_equal(result.oof_predictions, repeated.oof_predictions)
    assert result.models["LR"].to_dict()["fitted"] == repeated.models["LR"].to_dict()["fitted"]
    model = result.models["LR"]
    model.save(tmp_path / "fitted.rad")
    restored = rad.load_model(tmp_path / "fitted.rad")
    restored.export_inference(tmp_path / "study.rad-inference")
    package = rad.load_inference(tmp_path / "study.rad-inference")
    inputs = frame.loc[held].drop(columns=["outcome", "split"])
    a = restored.predict(inputs, id_col="patient_id", cohort="test").dataframe
    pipeline = package.to_dict()["model"]["pipeline"]
    required = [item["name"] for item in pipeline["numeric"]]
    assert package.required_features == required
    assert len(required) == 2 and set(pipeline["numeric_reference"]) == set(required)
    b = package.predict(inputs[["patient_id", *reversed(required)]], id_col="patient_id").dataframe
    np.testing.assert_allclose(a.probability, b.probability, atol=1e-12)
    payload = model.to_dict()
    payload["fitted"]["selector"]["ranking"][0]["feature_index"] = 9999
    with pytest.raises(ValueError, match="ranking"):
        rad.ModelBundle(payload)


def test_wheel_console_can_run_without_external_files(tmp_path):
    output = tmp_path / "survival"
    subprocess.run(
        [sys.executable, "-m", "ov_radiomics", "survival", "--demo", "--output", str(output)],
        check=True,
    )
    assert json.loads((output / "summary.json").read_bytes())["n_included"] == 240
    assert (output / "index.html").is_file()


def test_patient_grouped_lasso_path_and_radscore_roundtrip():
    rng = np.random.default_rng(103)
    x = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
    y = pd.Series(np.repeat((x.a.to_numpy()[::2] > 0).astype(int), 2))
    ids = pd.Series(np.repeat(np.arange(30), 2))
    selector = rad.FeatureSelector(backend="rust", univariate=None, cv=3)
    selector.fit_path(x, y, patients=ids, alphas=[0.001, 0.005, 0.01])
    assert selector.lasso_path_["coefficients"].shape == (5, 3)
    assert len(selector.lasso_cv_results_) == 3
    for train, valid in selector.fold_indices_:
        assert not set(ids.iloc[train]).intersection(ids.iloc[valid])
    transformed = selector.transform(x)
    expected = transformed @ selector.coefficients_.loc[transformed.columns] + selector.intercept_
    np.testing.assert_allclose(selector.linear_score(x[x.columns[::-1]]), expected)
    for draw in (rad.plot_lasso_path, rad.plot_lasso_cv):
        assert draw(selector).get_xscale() == "log"
    with pytest.raises(ValueError, match="aligned"):
        selector.fit_path(x, y, patients=ids.iloc[::-1], alphas=[0.1, 0.01])


def test_cohort_study_and_survival_in_memory():
    table = rad.Radiomics(rad.datasets.binary(), features=["age", "texture", "volume", "stage"])
    result = table.compare(categorical=["stage"], center="center", folds=3)
    assert len(result.predictions) == 310 and len(result.exclusions) == 2
    followup = rad.Radiomics(rad.datasets.survival(), features=["age", "score"])
    fit = followup.survival()
    assert fit.summary["n_included"] == 240
