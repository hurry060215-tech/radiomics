"""Patient-fold integrity, calibrated input boundaries and independent score checks."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import SplitPlan, ml

pytestmark = pytest.mark.usefixtures("native_backend")
FEATURES = ["age", "texture", "noise", "volume"]


def cohort(task="binary", repeated=False):
    rng = np.random.default_rng(573)
    n = 90
    frame = pd.DataFrame(
        {
            "patient_id": [f"{i:04}" for i in range(n)],
            "split": ["train"] * 66 + ["val"] * 24,
            "outcome": np.arange(n) % (3 if task == "multiclass" else 2),
            "age": rng.integers(25, 82, n).astype(float),
            "texture": rng.normal(size=n),
            "volume": rng.lognormal(size=n),
            "noise": rng.normal(size=n),
            "stage": np.resize(["I", "II", "III"], n),
        }
    )
    frame["texture"] += 0.61 * frame.outcome
    if task == "regression":
        frame["outcome"] = 1.6 * frame.texture + 0.035 * frame.age + rng.normal(size=n)
    frame.loc[[5, 19, 78], "age"] = np.nan
    if repeated:
        second = frame.iloc[::3].copy()
        second["texture"] += 0.33
        return pd.concat(
            [
                frame.assign(scan=frame.patient_id + "a"),
                second.assign(scan=second.patient_id + "b"),
            ],
            ignore_index=True,
        )
    return frame


def test_grouped_nested_repeats_and_locked_model_identity():
    frame = cohort(repeated=True)
    params = dict(
        features=FEATURES,
        sample="scan",
        selection="mrmr",
        top_k=2,
        models=["LR", "RandomForest"],
        model_params={"RandomForest": {"trees": 12}},
        param_grid={"LR": {"lambda": [0.02, 0.4]}},
        cv=3,
        inner_cv=2,
        repeats=2,
        threshold=0.42,
        learning_sizes=[0.65, 1],
    )
    result = ml.compare(frame, **params)
    assert result.folds.groupby(["repeat", "patient_id"]).fold.nunique().eq(1).all()
    assert result.oof_predictions.groupby(["model", "repeat"]).size().eq(66).all()
    assert result.pooled_oof.groupby("model").size().eq(66).all()
    assert result.predictions.groupby("model").size().eq(24).all()
    assert result.summary["n_train"] == 66 and result.summary["n_holdout"] == 24
    assert result.metrics.loc[result.metrics.stage == "oof", "ci_low"].isna().all()
    assert result.metrics.loc[result.metrics.stage == "holdout", "ci_low"].notna().all()
    assert (
        result.models["LR"].estimator["spec"]["lambda"]
        == result.config["best_params"]["LR"]["lambda"]
    )
    assert result.best_model == result.cv_results.groupby("model", sort=False).score.mean().idxmax()
    assert result.selection_stability.total_folds.eq(6).all()
    assert result.selection_stability.frequency.sum() == pytest.approx(2)
    assert result.resources.cpu_seconds.ge(0).all() and result.resources.wall_seconds.ge(0).all()
    assert set(result.learning_curve.fraction) == {0.65, 1.0}
    assert result.tuning.groupby(["stage", "repeat", "fold", "fraction"]).selected.sum().eq(1).all()
    patients = set(frame.loc[frame.split == "train", "patient_id"])
    for (repeat, fold), held in result.folds.groupby(["repeat", "fold"]):
        inner = result.inner_folds.query("stage=='outer' and repeat==@repeat and fold==@fold")
        assert set(inner.patient_id) == patients - set(held.patient_id)
        assert inner.patient_id.is_unique and inner.inner_fold.nunique() == 2
        short = result.inner_folds.query("stage=='learning' and repeat==@repeat and fold==@fold")
        assert set(short.patient_id) < set(inner.patient_id)
        validation = result.oof_predictions.query("repeat==@repeat and fold==@fold")
        assert set(validation.patient_id) == set(held.patient_id)
    changed = frame.sample(frac=1, random_state=7).copy()
    test = changed.split == "val"
    changed.loc[test, "outcome"] = 1 - changed.loc[test, "outcome"]
    changed.loc[test, "age"] = -9999
    repeated = ml.compare(changed, **params)
    assert result.best_model == repeated.best_model
    assert result.config["best_params"] == repeated.config["best_params"]
    pd.testing.assert_frame_equal(result.oof_predictions, repeated.oof_predictions)
    pd.testing.assert_frame_equal(result.tuning, repeated.tuning)
    assert result.models["LR"].estimator == repeated.models["LR"].estimator


def test_native_selector_excludes_own_validation_fold_from_fitting_and_tuning():
    frame = cohort()
    plan = SplitPlan.from_data(
        frame, "outcome", split="split", id_col="patient_id", outer_cv=3, inner_cv=2, seed=78
    )
    opts = dict(
        features=FEATURES,
        models=["LR"],
        param_grid={"LR": {"lambda": [0.01, 0.1, 0.5]}},
        split_plan=plan,
        selection="rfe",
        top_k=2,
    )
    original = ml.compare(frame, **opts)
    _, valid = plan.fold_indices(frame, 0, id_col="patient_id")
    assert set(frame.iloc[valid].patient_id) == set(original.folds.query("fold==1").patient_id)
    changed = frame.copy()
    changed.loc[valid, "texture"] = 1e4
    changed.loc[valid, "volume"] = changed.loc[valid, "age"]
    alternate = ml.compare(changed, **opts)
    for key in ("selection", "tuning"):
        a, b = (
            getattr(run, key).query("fold==1").reset_index(drop=True)
            for run in (original, alternate)
        )
        pd.testing.assert_frame_equal(a, b)
    bad = frame.copy()
    bad.loc[1, "split"] = "val"
    with pytest.raises(ValueError, match="membership"):
        ml.compare(bad, **opts)
    with pytest.raises(ValueError, match="independent SplitPlan"):
        ml.compare(frame, **opts, repeats=2)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_heldout_metrics_and_reloaded_estimator_agree_with_reference(task, tmp_path):
    metrics = pytest.importorskip("sklearn.metrics")
    data = cohort(task, repeated=True)
    models = ["Ridge" if task == "regression" else "LR", "ExtraTrees"]
    result = ml.compare(
        data,
        features=FEATURES + ["stage"],
        categorical=["stage"],
        models=models,
        sample="scan",
        task=task,
        cv=3,
        model_params={"ExtraTrees": {"n_estimators": 10}},
    )
    path = tmp_path / "comparison"
    result.save(path)
    with pytest.raises(FileExistsError):
        result.save(path)
    with pytest.raises(ValueError, match="trusted"):
        ml.load(path)
    restored = ml.load(path, trusted=True)
    assert restored.summary == result.summary
    rows = (
        data.query("split=='val'")
        .drop(columns=["split", "outcome"])
        .sample(frac=1, random_state=13)
    )
    for model in models:
        measured = restored.predict(rows[rows.columns[::-1]], model=model).set_index("patient_id")
        expected = (
            result.predictions.query("model==@model").set_index("patient_id").loc[measured.index]
        )
        scores = result.metrics.query("model==@model and stage=='holdout'").iloc[0]
        assert measured.index.is_unique and len(measured) == 24 and measured.n_samples.max() == 2
        if task == "regression":
            np.testing.assert_allclose(measured.prediction, expected.prediction, rtol=1e-12)
            assert scores.rmse == pytest.approx(
                np.sqrt(metrics.mean_squared_error(expected.y_true, expected.prediction))
            )
            assert scores.mae == pytest.approx(
                metrics.mean_absolute_error(expected.y_true, expected.prediction)
            )
            assert scores.r2 == pytest.approx(
                metrics.r2_score(expected.y_true, expected.prediction)
            )
        else:
            cols = ["probability::" + label for label in result.classes]
            np.testing.assert_allclose(measured[cols], expected[cols], rtol=1e-12)
            assert measured.prediction.equals(expected.prediction)
            assert scores.accuracy == pytest.approx(
                metrics.accuracy_score(expected.outcome, expected.prediction)
            )
            if task == "binary":
                assert scores.auc == pytest.approx(
                    metrics.roc_auc_score(expected.y_true, expected.probability)
                )
                assert scores.brier == pytest.approx(
                    metrics.brier_score_loss(expected.y_true, expected.probability)
                )
            else:
                expected_auc = metrics.roc_auc_score(
                    expected.y_true, expected[cols], multi_class="ovr"
                )
                assert scores.macro_ovr_auc == pytest.approx(expected_auc)
                assert scores.macro_f1 == pytest.approx(
                    metrics.f1_score(expected.outcome, expected.prediction, average="macro")
                )
                rows_ovr = result.ovr.query("model==@model and stage=='holdout'")
                assert len(rows_ovr) == 3
                for item in rows_ovr.itertuples():
                    actual = expected["probability::" + item.label]
                    assert item.auc == pytest.approx(
                        metrics.roc_auc_score(expected.outcome == item.label, actual)
                    )
    for url in re.findall(
        r'(?:src|href)="([^"]+)"', (path / "index.html").read_text(encoding="utf8")
    ):
        assert (path / url).is_file()
    assert (path / "models/0.json").exists() and (path / "models/1.joblib").exists()
    stale = path / "models/1.joblib"
    stale.write_bytes(stale.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="modified"):
        ml.load(path, trusted=True)


def test_named_protocol_and_sample_identity_survive_reload(tmp_path):
    data = cohort()
    data.attrs["input_protocol"] = dict(schema_version=1, features={"volume": dict(unit="mm3")})
    fit = ml.compare(
        data, features=["volume", "age"], models=["LR"], cv=2, selection="mrmr", top_k=2
    )
    path = tmp_path / "native"
    fit.save(path)
    assert not list((path / "models").glob("*.joblib"))
    restored = ml.load(path)
    assert set(restored.folds.patient_id) == set(data.loc[data.split == "train", "patient_id"])
    frame = data.tail(10).drop(columns=["outcome", "split"])
    original = restored.predict(frame)
    assert len(original) == 10
    assert original.attrs["input_protocol_report"]["status"] == "unknown"
    frame.attrs["input_protocol"] = dict(schema_version=1, features={"volume": dict(unit="cm3")})
    with pytest.raises(ValueError, match="volume"):
        restored.predict(frame)
    preview = restored.models["LR"].check_input_protocol(frame.attrs["input_protocol"])
    assert preview["status"] == "conflict"
    metadata = path / "manifest.json"
    changed = json.loads(metadata.read_bytes())
    changed["config"]["threshold"] = 0.9
    metadata.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="decision settings"):
        ml.load(path)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_novel_cv_levels_use_each_training_modes_without_leaking_across_patients(task):
    frame = cohort(task, repeated=True)
    patient = frame.patient_id == "0000"
    frame.loc[patient, "stage"] = "seen-only-in-one-patient"
    opts = dict(
        task=task,
        models=["Ridge" if task == "regression" else "LR"],
        sample="scan",
        features=["texture", "stage"],
        categorical=["stage"],
        cv=3,
        repeats=2,
    )
    result = ml.compare(frame, **opts)
    assert result.config["cv_unknown"] == "mode"
    audit = result.category_audit
    assert len(audit) == 2 and audit.action.eq("training_mode").all()
    assert audit.novel_in_evaluation.eq(2).all()  # two scans from one person
    train = frame.query("split=='train'")
    for row in audit.itertuples():
        validation = result.folds.query("repeat==@row.repeat and fold==@row.fold")
        assert "0000" in set(validation.patient_id)
        fitting = train.loc[~train.patient_id.isin(validation.patient_id)]
        assert row.reference == fitting.stage.mode().iloc[0]
        replaced = frame.copy()
        replaced.loc[patient, "stage"] = row.reference
        reference = ml.compare(replaced, **opts)

        # Only the fold with this patient held out has identical fit rows.
        def oof(fit):
            table = fit.oof_predictions
            return table.loc[(table["repeat"] == row.repeat) & (table["fold"] == row.fold)]

        pd.testing.assert_frame_equal(oof(result), oof(reference), check_exact=True)
    with pytest.raises(ValueError, match="Unseen category"):
        ml.compare(frame, cv_unknown="error", **opts)
    with pytest.raises(ValueError, match="cv_unknown"):
        ml.compare(frame, cv_unknown="learn_from_holdout", **opts)


def test_nested_category_audit_is_saved_but_external_vocabulary_stays_strict(tmp_path):
    data = cohort()
    data["stage"] = data.stage.map({"I": "001", "II": "002", "III": "003"})
    data.loc[0, "stage"] = "rare"
    params = dict(
        features=["stage", "age"],
        categorical=["stage"],
        models=["LR"],
        param_grid={"LR": {"lambda": [0.02, 0.4]}},
        cv=3,
        inner_cv=2,
        learning_sizes=[0.65, 1],
    )
    result = ml.compare(data, **params)
    records = result.category_audit
    assert set(records.stage) == {"outer", "learning", "final"}
    assert (records.inner_fold > 0).any() and records.calibration_fold.eq(0).all()
    assert records.query("stage=='final'").inner_fold.gt(0).all()
    assert records.reference.str.startswith("00").all()
    folder = tmp_path / "comparison"
    result.save(folder)
    assert "折内新分类水平" in (folder / "index.html").read_text(encoding="utf8")
    restored = ml.load(folder)
    pd.testing.assert_frame_equal(records, restored.category_audit)
    future = data.query("split=='val'").assign(stage="future-only")
    with pytest.raises(ValueError, match="Unseen category"):
        restored.predict(future)
    with pytest.raises(ValueError, match="Unseen category"):
        ml.compare(
            data.assign(stage=data.stage.where(data.split == "train", "future-only")), **params
        )
    audit = folder / "tables/category_audit.csv"
    audit.write_bytes(audit.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="modified"):
        ml.load(folder)


def test_previous_comparison_without_category_table_remains_readable(tmp_path):
    from shutil import copytree, ignore_patterns

    data = cohort()
    current = ml.compare(data, features=FEATURES, models=["LR"], cv=2)
    where = tmp_path / "current"
    current.save(where)
    old = tmp_path / "previous"
    copytree(where, old, ignore=ignore_patterns("category_audit.csv"))
    manifest = old / "manifest.json"
    payload = json.loads(manifest.read_bytes())
    payload["config"].pop("cv_unknown")
    payload["sha256"].pop("tables/category_audit.csv")
    manifest.write_text(json.dumps(payload), encoding="utf8")
    restored = ml.load(old)
    assert restored.category_audit.empty
    new = data.query("split=='val'")
    pd.testing.assert_frame_equal(restored.predict(new), current.predict(new))


def test_svm_calibration_reports_subfold_category_mappings():
    pytest.importorskip("sklearn.svm")
    data = cohort()
    data.loc[0, "stage"] = "rare"
    result = ml.compare(
        data, features=["texture", "stage"], categorical=["stage"], models=["SVM"], cv=3
    )
    records = result.category_audit
    assert (records.calibration_fold > 0).any()
    assert records.query("stage=='final'").calibration_fold.gt(0).all()


def test_unused_categories_do_not_change_a_selected_numerical_pipeline():
    frame = cohort()
    frame["signal"] = frame["outcome"] * 2
    frame.loc[frame.split == "val", "stage"] = "unobserved"
    result = ml.compare(
        frame,
        features=["signal", "stage"],
        categorical=["stage"],
        models=["LR"],
        cv=3,
        selection="mrmr",
        top_k=1,
    )
    assert result.models["LR"].features == ["signal"]
    minimal = frame.loc[frame.split == "val", ["patient_id", "signal"]]
    np.testing.assert_allclose(result.predict(minimal).probability, result.predictions.probability)


def test_cli_preserves_padded_identifiers_and_model_options(tmp_path):
    data = cohort()
    table = tmp_path / "observations.csv"
    data.to_csv(table, index=False)
    grid = tmp_path / "grid.json"
    grid.write_text(json.dumps({"LR": {"lambda": [0.03, 0.3]}}))
    output = tmp_path / "result"
    ml.main(
        [
            "--input",
            str(table),
            "--output",
            str(output),
            "--features",
            "age",
            "texture",
            "--models",
            "LR",
            "--cv",
            "3",
            "--inner-cv",
            "2",
            "--param-grid",
            str(grid),
        ]
    )
    result = ml.load(output)
    assert result.predictions.patient_id.iloc[0] == "0066"
    assert result.config["best_params"]["LR"]["lambda"] in (0.03, 0.3)


def test_unlabeled_single_class_and_missing_followup_are_distinct():
    data = cohort()
    data.loc[0, "outcome"] = np.nan
    data.loc[66:75, "outcome"] = np.nan
    data.loc[76:, "outcome"] = 0
    data.loc[66:70, "split"] = "other"
    result = ml.compare(data, features=FEATURES, models=["LR"], cv=3)
    assert result.exclusions.patient_id.tolist() == ["0000"]
    reported = result.metrics.set_index("group")
    assert reported.loc["other", "status"] == "prediction_only"
    assert reported.loc["val", "status"] == "single_class"
    assert reported.loc["val", "n_missing"] == 5
    assert len(result.predictions) == 24
    with pytest.raises(ValueError, match="single validation"):
        result.plot_roc()


def test_one_vs_rest_refits_separate_binary_models_and_handles_missing():
    data = cohort("multiclass")
    data.loc[70, "outcome"] = np.nan
    comparisons = ml.compare_ovr(data, features=FEATURES, models=["LR"], cv=3)
    assert set(comparisons) == {"0", "1", "2"}
    for name, result in comparisons.items():
        val = result.predictions
        truth = data.loc[data.split == "val"].outcome.to_numpy()
        mask = np.isfinite(truth)
        np.testing.assert_array_equal(val.y_true[mask], truth[mask] == int(name))
        assert val.y_true.isna().sum() == 1 and result.task == "binary"


def test_duplicate_cross_cohort_and_inconsistent_patient_targets_rejected():
    data = cohort(repeated=True)
    opts = dict(features=FEATURES, sample="scan", models=["LR"], cv=2)
    with pytest.raises(ValueError, match="unique"):
        ml.compare(pd.concat([data, data.iloc[:1]]), **opts)
    crossed = data.copy()
    crossed.loc[len(data) - 1, "split"] = "train"
    with pytest.raises(ValueError, match="more than one"):
        ml.compare(crossed, **opts)
    changed = data.copy()
    changed.loc[len(data) - 1, "outcome"] = 1 - changed.outcome.iloc[-1]
    with pytest.raises(ValueError, match="consistent"):
        ml.compare(changed, **opts)
    with pytest.raises(ValueError, match="cannot be predictors"):
        ml.compare(data, features=["age", "scan"], sample="scan")
    with pytest.raises(ValueError, match="one training row"):
        ml.compare(data, smote=True, **opts)
    with pytest.raises(ValueError, match="needs backend"):
        ml.compare(data, features=FEATURES, models=["SVM"], backend="rust", sample="scan")


@pytest.mark.parametrize("kind", ["random", "bayesian", "optuna"])
def test_tuning_is_seeded_and_budgeted(kind):
    if kind != "random":
        pytest.importorskip("optuna")
    data = cohort()
    args = dict(
        features=FEATURES,
        models=["LR"],
        cv=2,
        inner_cv=2,
        n_trials=3,
        tuning=kind,
        param_grid={"LR": {"lambda": [0.001, 0.01, 0.1, 1.0, 10.0]}},
    )
    first = ml.compare(data, **args)
    second = ml.compare(data, **args)
    pd.testing.assert_frame_equal(first.tuning, second.tuning)
    for _, trials in first.tuning.groupby("fold"):
        assert len(trials) == trials.candidate.nunique() == 3
        winner = trials.loc[trials.selected].iloc[0]
        assert winner.mean_score == trials.mean_score.max()
        assert len(json.loads(winner.fold_scores)) == 2


def test_class_weights_recomputed_inside_training_folds(monkeypatch):
    classifier = pytest.importorskip("sklearn.linear_model").LogisticRegression
    observed = []
    original = classifier.fit

    def fit(self, X, y, sample_weight=None):
        expected = len(y) / (2 * np.bincount(y)[y])
        np.testing.assert_allclose(sample_weight, expected)
        observed.append(len(y))
        return original(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(classifier, "fit", fit)
    data = cohort().drop(index=[1, 3, 5, 7])
    result = ml.compare(data, features=FEATURES, models=["LR"], cv=3, class_weight="balanced")
    assert len(observed) == 4 and max(observed) == 62 and result.models["LR"].backend == "python"


def test_smote_operates_only_on_fit_rows(monkeypatch):
    sampler = pytest.importorskip("imblearn.over_sampling").SMOTE
    indices = []
    original = sampler.fit_resample

    def fit(self, X, y):
        indices.append(list(X.index))
        return original(self, X, y)

    monkeypatch.setattr(sampler, "fit_resample", fit)
    data = cohort().drop(index=[1, 3, 5, 7])
    ml.compare(data, features=FEATURES, models=["LR"], cv=3, smote=True)
    assert len(indices) == 4 and all(max(group) < 62 for group in indices)
    assert sorted(i for group in indices[:3] for i in group) == sorted(list(range(62)) * 2)


def test_missing_dependency_is_actionable_with_no_fallback(monkeypatch):
    import ov_radiomics._ml_estimators as helpers

    original = helpers.import_module

    def missing(name):
        if name == "catboost":
            raise ModuleNotFoundError(name)
        return original(name)

    monkeypatch.setattr(helpers, "import_module", missing)
    with pytest.raises(ImportError, match=r"ov-radiomics\[boost\]"):
        ml.compare(cohort(), features=FEATURES, models=["CatBoost"], cv=2)


def test_svm_recomputes_grouped_calibration_design_and_handles_reordered_rows(monkeypatch):
    pytest.importorskip("sklearn")
    from ov_radiomics import _ml_estimators

    data = cohort(repeated=True).sort_values(["patient_id", "scan"]).reset_index(drop=True)
    original = _ml_estimators._calibrate
    seen = []

    def check(model, calibration, config, params, seed):
        for subset, truth in calibration:
            train_ids = set(data.loc[subset.x.index, "patient_id"])
            valid_ids = set(data.loc[subset.evaluation.index, "patient_id"])
            assert train_ids.isdisjoint(valid_ids)
            assert len(truth) == len(subset.evaluation)
            assert all(data.loc[subset.x.index, "split"] == "train")
            assert all(data.loc[subset.evaluation.index, "split"] == "train")
            seen.append(len(train_ids))
        return original(model, calibration, config, params, seed)

    monkeypatch.setattr(_ml_estimators, "_calibrate", check)
    fit = ml.compare(data, features=FEATURES, sample="scan", models=["SVM"], cv=3)
    assert len(seen) == 12
    observed = fit.predict(data.loc[data.split == "val"].iloc[::-1]).sort_values("patient_id")
    np.testing.assert_allclose(observed.probability, fit.predictions.probability, atol=1e-12)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_all_available_estimators_make_one_prediction_per_patient(task):
    pytest.importorskip("sklearn")
    frame = cohort(task)
    supported = ml.models(task)
    names = supported.loc[supported.native | supported.python_available, "name"].tolist()
    params = {
        "RandomForest": {"trees": 12},
        "ExtraTrees": {"n_estimators": 12},
        "GradientBoosting": {"n_estimators": 10},
        "AdaBoost": {"n_estimators": 10},
        "MLP": {"solver": "lbfgs", "hidden_layer_sizes": (4,), "max_iter": 2000, "alpha": 0.1},
        "LightGBM": {"n_estimators": 10},
        "XGBoost": {"n_estimators": 10},
        "CatBoost": {"iterations": 10},
    }
    options = {name: settings for name, settings in params.items() if name in names}
    result = ml.compare(
        frame, features=FEATURES, task=task, models=names, cv=2, model_params=options
    )
    assert len(result.predictions) == 24 * len(names)
    assert len(result.oof_predictions) == 66 * len(names)
    assert result.metrics.status.eq("ok").all()
    held = frame.query("split=='val'").drop(columns=["outcome", "split"]).iloc[::-1]
    for name in names:
        expected = result.predictions.loc[result.predictions.model == name].set_index("patient_id")
        predictions = result.predict(held, model=name).set_index("patient_id")
        keys = ["probability::" + label for label in result.classes] or ["prediction"]
        np.testing.assert_allclose(
            predictions[keys], expected.loc[predictions.index, keys], atol=1e-7
        )
