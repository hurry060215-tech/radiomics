"""End-to-end round trips, identity and held-out plotting semantics."""

import hashlib

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


def cohort():
    return rad.read(
        rad.datasets.binary().dropna(subset=["outcome"]), features=["volume", "texture", "age"]
    )


def test_settings_fold_aliases_and_explicit_dispatch():
    study = cohort()
    a = study.compare(folds=3)
    b = study.compare(cv=3)
    pd.testing.assert_frame_equal(a.predictions, b.predictions, check_exact=True)
    first = study.compare(folds=3, models=["LR"])
    second = rad.tl.compare(study, cv=3, models=["LR"])
    pd.testing.assert_frame_equal(first.predictions, second.predictions, check_exact=True)
    assert set(study.models) == {"study", "study-2", "compare", "compare-2"}
    with pytest.raises(ValueError, match="Conflicting"):
        study.compare(cv=2, folds=3)
    with pytest.raises(ValueError, match="workflow"):
        study.compare(workflow="study", models=["LR"])
    assert rad.settings.Settings().compare(study).metrics.shape == a.metrics.shape


def test_keyed_layers_embeddings_and_saved_cohort(tmp_path):
    study = cohort()
    frame = study.obs
    features = study.data.set_index(study.sample)[list(study.features)]
    study.add_layer("raw", features.iloc[::-1, ::-1])
    study.add_embedding("pca", features.iloc[::-1, :2])
    assert study.X.shape == (len(frame), 3)
    np.testing.assert_array_equal(study.layers["raw"], study.X)
    np.testing.assert_array_equal(study.obsm["pca"], study.X[:, :2])
    with pytest.raises(ValueError, match="sample"):
        study.add_layer("bad", features.iloc[:-1])
    arr = study.layers["raw"]
    arr[0, 0] = 1e10
    assert study.layers["raw"][0, 0] != 1e10
    study.compare(folds=3)
    study.compare(cv=3, models=["LR"])
    study.train(cv=3, inner_cv=2, validation_label="val")
    out = study.save(tmp_path / "study")
    manifest = out / "cohort.json"
    restored = rad.read(out, expected_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    assert set(restored.models) == set(study.models)
    assert restored.history == study.history
    np.testing.assert_array_equal(restored.layers["raw"], study.X)
    test = study.data.query("split=='val'").drop(columns=["outcome", "split"])
    for name, model in study.models.items():
        role = {"cohort": "test"} if name == "train" else {}
        a = model.predict(test, **role)
        b = restored.models[name].predict(test, **role)
        if name == "train":
            a, b = a.dataframe, b.dataframe
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    with pytest.raises(ValueError, match="digest"):
        rad.read(out, expected_sha256="wrong")
    with pytest.raises(FileExistsError):
        study.save(out)
    (out / "data.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        rad.read(out)


def test_h5ad_round_trip_keeps_roles_and_protocol(tmp_path):
    ad = pytest.importorskip("anndata")
    study = rad.Radiomics.from_images(rad.datasets.phantom())
    assert study.var.loc["original_shape_MeshVolume", "unit"] == "mm3"
    study.add_layer("original", study.X).add_embedding("pca", np.ones((1, 2)))
    x = study.to_anndata()
    path = tmp_path / "view.h5ad"
    x.write_h5ad(path)
    restored = rad.read(path)
    assert restored.sample == study.sample and restored.patient == study.patient
    assert restored.input_protocol == study.input_protocol
    np.testing.assert_array_equal(restored.layers["original"], study.X)
    np.testing.assert_array_equal(restored.obsm["pca"], np.ones((1, 2)))
    selected = rad.Radiomics.from_anndata(ad.read_h5ad(path)[:, [2, 0]].copy())
    assert len(selected.input_protocol["features"]) == 2
    x.var["protocol_json"] = x.var["protocol_json"].astype(object)
    x.var.loc[x.var_names[0], "protocol_json"] = "{}"
    with pytest.raises(ValueError, match="protocol"):
        rad.Radiomics.from_anndata(x)
    x.obs[study.sample] = ["changed"]
    with pytest.raises(ValueError, match="Sample"):
        rad.Radiomics.from_anndata(x)


def test_survival_fit_reload(tmp_path):
    study = rad.Radiomics(rad.datasets.survival(), features=["age", "score"])
    study.survival()
    study.survival(models=("lasso",), folds=3)
    other = rad.read(study.save(tmp_path / "survival"))
    holdout = study.data.query("split=='val'").drop(columns=["duration", "event", "split"])
    for key, fit in study.models.items():
        pd.testing.assert_frame_equal(
            fit.predict(holdout), other.models[key].predict(holdout), check_exact=True
        )


def test_run_open_replot_and_immutable_copy(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt

    run = rad.recipes.run(1, tmp_path / "run")
    monkeypatch.setattr(rad.study, "analyze_study", lambda *a, **k: pytest.fail("unexpected refit"))
    output = run.save(tmp_path / "clone")
    loaded = rad.recipes.load(output)
    assert set(loaded.models) == set(run.models)
    pd.testing.assert_frame_equal(run.predictions, loaded.predictions, check_dtype=False)
    a, b = run.patient_scores()
    y, scores = loaded.patient_scores()
    pd.testing.assert_frame_equal(scores, b)
    pd.testing.assert_series_equal(y, a, check_dtype=False)
    for chart in (rad.pl.roc, rad.pl.pr, rad.pl.calibration, rad.pl.dca):
        axis = chart(loaded)
        assert axis.lines
        plt.close(axis.figure)
    (output / "unlabeled.csv").write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        rad.recipes.load(output)
