"""External artifacts contain deployment state and retain full-model probabilities."""

import json

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics._native_common import study


def cohort():
    return pd.DataFrame(
        [
            dict(
                ID=f"SAMPLE-SECRET-{i}",
                patient_id=f"PATIENT-SECRET-{i // 2}",
                group="train",
                target=str((i // 2) % 2),
                x=float((i * 5) % 13),
                size=float(i % 9),
                region=["A", "B"][i % 2],
            )
            for i in range(48)
        ]
    )


def fresh():
    return pd.DataFrame(
        [
            dict(ID="NEW-X", patient_id="NEW-P", group="external_C", x=np.nan, size=2, region="B"),
            dict(ID="NEW-Y", patient_id="NEW-Q", group="external_C", x=1.2, size=3, region="A"),
        ]
    )


def fit(table, features, **options):
    return rad.train_models(
        table,
        "target",
        features,
        backend="rust",
        classes=["0", "1"],
        models=options.pop("models", ["LR"]),
        cv=3,
        inner_cv=2,
        scale="standard",
        threshold=0.42,
        **options,
    )


def test_pipeline_exports_only_inference_state_and_rejects_stored_rows(tmp_path, native_backend):
    trained = fit(cohort(), ["x", "size", "region"], categorical=["region"])
    full = trained.models["LR"]
    source = tmp_path / "full.rad"
    full.save(source)
    original = source.read_bytes()
    out = tmp_path / "deploy.rad-inference"
    rad.load_model(source).export_inference(out)
    assert source.read_bytes() == original
    raw = out.read_text()
    assert all(
        x not in raw
        for x in (
            "PATIENT-SECRET",
            "SAMPLE-SECRET",
            "training_samples",
            "patient_classes",
            "split_plan",
            "oof",
            "sample_patients",
            "final_tuning",
            "training_data_sha256",
            "training_configuration",
        )
    )
    assert all(
        x in original.decode()
        for x in ("PATIENT-SECRET", "SAMPLE-SECRET", "training_samples", "split_plan")
    )
    artifact = rad.load_inference(out)
    assert artifact.manifest["threshold"] == 0.42
    external = fresh()
    got = artifact.predict(external[list(reversed(external.columns))]).dataframe
    np.testing.assert_array_equal(full.predict(external).dataframe.probability, got.probability)
    assert got.prediction_type.eq("external").all()
    with pytest.raises(ValueError, match="external cohorts"):
        artifact.predict(external.assign(group="train"))
    with pytest.raises(ValueError, match="Unknown category"):
        artifact.predict(external.assign(region="unseen"))
    corrupt = json.loads(raw)
    corrupt["model"]["pipeline"]["training_samples"] = {"fake": "secret"}
    with pytest.raises(ValueError, match="unknown field"):
        rad.InferenceBundle(corrupt)
    with pytest.raises(ValueError, match="KNN"):
        fit(cohort(), ["x"], models=["KNN"]).models["KNN"].export_inference(
            tmp_path / "knn.rad-inference"
        )


def test_ranked_categorical_package_requires_only_source_of_retained_indicator(
    tmp_path, native_backend
):
    data = cohort()
    data["category"] = data.target.map({"0": "A", "1": "B"})
    data["unused"] = np.arange(len(data)) % 3
    selector = rad.FeatureSelector(
        backend="rust", lasso=False, univariate=None, ranking="mrmr", top_k=1
    )
    model = fit(data, ["unused", "category"], categorical=["category"], selector=selector).models[
        "LR"
    ]
    path = tmp_path / "small.rad-inference"
    model.export_inference(path)
    package = rad.load_inference(path)
    assert package.required_features == ["category"]
    assert "unused" not in path.read_text()
    external = fresh().assign(category=["A", "B"], unused=[1, 2])
    expected = model.predict(external).dataframe
    actual = package.predict(external.drop(columns="unused")).dataframe
    np.testing.assert_array_equal(expected.probability, actual.probability)
    assert not (tmp_path / "knn.rad-inference").exists()


@pytest.mark.parametrize("method", ["logistic", "weighted"])
def test_external_fusion_uses_named_components_and_original_patient_aggregation(
    tmp_path, native_backend, method
):
    left = fit(cohort(), ["x"])
    right = fit(cohort(), ["size"], split_plan=left.split_plan)
    full = rad.fit_fusion(
        {"image": left, "clinic": right},
        method=method,
        weights=[0.35, 0.65] if method == "weighted" else None,
        backend="rust",
    ).model
    out = tmp_path / "fusion.export"
    full.export_inference(out)
    artifact = rad.load_inference(out)
    assert "PATIENT-SECRET" not in out.read_text() and '"oof"' not in out.read_text()
    inputs = {
        k: study(fresh(), None, [col], task="binary", classes=["0", "1"])[0]
        for k, col in [("clinic", "size"), ("image", "x")]
    }
    existing = full.predict_study(inputs).dataframe
    deployed = artifact.predict_study(dict(reversed(list(inputs.items())))).dataframe
    assert deployed.ID.tolist() == existing.ID.tolist()
    np.testing.assert_array_equal(deployed.probability, existing.probability)
    with pytest.raises(ValueError, match="names"):
        artifact.predict_study({"clinic": inputs["clinic"]})
