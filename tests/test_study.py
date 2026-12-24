"""Cross-check the complete patient study against independent numerical references."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import study

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    output = tmp_path_factory.mktemp("binary-research")
    study.main(["--demo", "--folds", "3", "--threshold", "0.42", "--output", str(output)])
    return output


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _table(output, name):
    return pd.read_csv(output / "tables" / f"{name}.csv")


def test_demo_cohort_flow_and_report(demo):
    summary = _read(demo / "summary.json")
    assert summary["options"]["demo"]
    assert summary["n_input"] == 312
    assert summary["n_included"] == 310
    assert summary["n_train"] == 191
    assert summary["n_holdout"] == 119
    exclusions = pd.read_csv(demo / "exclusions.csv")
    assert exclusions.reason.tolist() == ["missing_outcome"] * summary["n_excluded"]
    predictions = _table(demo, "predictions")
    assert predictions.patient_id.is_unique
    assert set(predictions.patient_id).isdisjoint(exclusions.patient_id)
    train = predictions.loc[predictions.stage == "oof"]
    assert sorted(train.fold.unique()) == [1, 2, 3]
    assert set(_table(demo, "folds").patient_id) == set(train.patient_id)
    assert _table(demo, "cv_metrics").groupby("model").n.sum().eq(len(train)).all()
    audit = _table(demo, "selection")
    assert set(audit.loc[audit.feature == "constant", "status"]) == {"low_variance"}
    assert set(audit.loc[audit.feature == "texture_copy", "status"]) == {"correlated"}
    html = (demo / "index.html").read_text(encoding="utf-8")
    assert "模拟示例" in html and "列线图" in html
    for url in re.findall(r'(?:href|src)="([^"#]+)"', html):
        assert (demo / url).is_file(), url
    for name in (
        "roc",
        "calibration",
        "clinical_impact",
        "dca",
        "shap",
        "nomogram",
        "confusion-logistic",
        "confusion-randomforest",
        "scores-logistic",
        "scores-randomforest",
    ):
        assert (demo / "figures" / (name + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (demo / "figures" / (name + ".png")).read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        study.run_study(None, demo, demo=True)


def test_native_threshold_plots_show_the_actual_sorted_scores_and_confusion_counts(monkeypatch):
    from ov_radiomics import _study_report

    plots = {}

    def capture(ax, folder, name):
        plots[name] = ax

    monkeypatch.setattr(_study_report, "_save", capture)
    data = pd.DataFrame(
        dict(
            outcome=[1, 0, 1, 1, 0, 0],
            Logistic=[0.42, 0.52, 0.1, 0.65, 0.21, 0.63],
            RandomForest=[0.25, 0.05, 0.7, 0.81, 0.45, 0.12],
        )
    )
    _study_report._threshold_plots(None, data, 0.42)
    for name in ("Logistic", "RandomForest"):
        matrix = plots["confusion-" + name.lower()].images[0].get_array()
        expected = np.zeros((2, 2), dtype=int)
        for observed, probability in zip(data.outcome, data[name]):
            expected[observed, int(probability >= 0.42)] += 1
        np.testing.assert_array_equal(matrix, expected)
        axis = plots["scores-" + name.lower()]
        bars = sorted(axis.patches, key=lambda bar: bar.get_x())
        np.testing.assert_allclose([bar.get_height() for bar in bars], np.sort(data[name]))
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [0.42, 0.42])


def test_logistic_equation_shap_and_nomogram_reconstruct_predictions(demo):
    from math import exp

    model = _read(demo / "model.json")
    truth = _table(demo, "predictions").query("stage == 'holdout'").set_index("patient_id")
    raw = pd.read_csv(demo / "demo.csv").set_index("patient_id").loc[truth.index]
    unlabeled = raw.drop(columns=["outcome", "split"]).reset_index().sample(frac=1, random_state=7)
    predicted = study.predict_logistic(unlabeled, demo / "model.json").set_index("patient_id")
    aligned = predicted.loc[truth.index]
    np.testing.assert_allclose(aligned.probability, truth.Logistic, atol=1e-12)
    np.testing.assert_array_equal(aligned.prediction.astype(int), truth["prediction::Logistic"])
    np.testing.assert_array_equal(
        aligned.prediction.astype(int), (truth.Logistic >= 0.42).astype(int)
    )

    # Reconstruct the equation using only the printed raw coefficients and point anchors.
    linear = np.full(len(raw), model["intercept"])
    points = np.zeros(len(raw))
    nomogram = _table(demo, "nomogram")
    for term in model["terms"]:
        values = raw[term["source"]]
        if term["level"] is None:
            values = values.fillna(term["median"])
        else:
            values = values.eq(term["level"]).astype(float)
        linear += term["coefficient"] * values.to_numpy()
        anchors = nomogram.loc[nomogram.feature == term["name"]]
        slope = (anchors.points.iloc[-1] - anchors.points.iloc[0]) / (
            anchors.value.iloc[-1] - anchors.value.iloc[0]
        )
        points += (values.to_numpy() - anchors.value.iloc[0]) * slope
    point_logits = nomogram.zero_points_logit.iloc[0] + points / nomogram.points_per_logit.iloc[0]
    shap = _table(demo, "shap").set_index("patient_id").loc[truth.index]
    np.testing.assert_allclose(point_logits, linear, atol=1e-11)
    np.testing.assert_allclose([1 / (1 + exp(-v)) for v in linear], truth.Logistic, atol=1e-12)
    np.testing.assert_allclose(
        shap.base_logit + shap.filter(regex="^shap::").sum(axis=1), linear, atol=1e-11
    )


def test_heldout_metrics_delong_utility_and_center_heterogeneity(demo):
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from scipy.stats import norm
    from sklearn.metrics import brier_score_loss, roc_auc_score

    frame = _table(demo, "predictions").query("stage == 'holdout'")
    summary = _table(demo, "metrics").query("stage == 'holdout'").set_index("model")
    y = frame.outcome.to_numpy()
    positive, negative = y == 1, y == 0
    placements = []
    for name in ("Logistic", "RandomForest"):
        p = frame[name].to_numpy()
        row = summary.loc[name]
        assert row.auc == pytest.approx(roc_auc_score(y, p))
        assert row.brier == pytest.approx(brier_score_loss(y, p))
        assert row.tp == int((p[positive] >= 0.42).sum())
        assert row.fp == int((p[negative] >= 0.42).sum())
        impact = _table(demo, "clinical_impact")
        point = impact.loc[(impact.model == name) & (impact.threshold == 0.42)].iloc[0]
        assert point.true_high == row.tp
        assert point.predicted_high == row.tp + row.fp
        dca = _table(demo, "dca")
        benefit = dca.loc[(dca.model == name) & (dca.threshold == 0.42), "net_benefit"].item()
        assert benefit == pytest.approx((row.tp - row.fp * 0.42 / 0.58) / len(y))
        differences = p[positive, None] - p[None, negative]
        placements.append((differences > 0).astype(float) + 0.5 * (differences == 0))
    delta = placements[0] - placements[1]
    variance = sum(np.var(v, ddof=1) / len(v) for v in (delta.mean(0), delta.mean(1)))
    expected = 2 * norm.sf(abs(delta.mean()) / np.sqrt(variance))
    assert _table(demo, "delong").p_value.item() == pytest.approx(expected, abs=1e-10)

    scores = _table(demo, "centers").query("model == 'Logistic'")
    assert set(scores.center) == {"B", "C", "D"}
    assert not scores.seen_in_training.any()
    weights = 1 / scores.brier_variance
    weighted = np.average(scores.brier, weights=weights)
    q = np.sum(weights * (scores.brier - weighted) ** 2)
    actual = _table(demo, "heterogeneity").query("model == 'Logistic' and metric == 'brier'")
    assert actual.q.item() == pytest.approx(q)
    for row in _table(demo, "sensitivity").itertuples():
        rest = frame.loc[frame.center != row.excluded_center]
        assert row.auc == pytest.approx(roc_auc_score(rest.outcome, rest[row.model]))
        assert row.delta_auc == pytest.approx(row.auc - summary.loc[row.model, "auc"])


def test_citl_and_joint_calibration_are_labeled_separately_in_report(demo):
    metrics = _table(demo, "metrics")
    assert metrics.citl_status.eq("ok").all()
    assert np.isfinite(metrics.calibration_in_the_large).all()
    report = (demo / "index.html").read_text(encoding="utf8")
    assert "整体校准截距（CITL）" in report and "联合拟合截距" in report


def test_citl_uses_an_offset_and_stays_identifiable_when_joint_fit_fails():
    from ov_radiomics._study_stats import calibration

    # Observed group prevalences are 1/4 and 3/4. Offset logit values
    # [-log(8), 0] become symmetric about zero after adding log(8)/2.
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p = np.repeat([1 / 9, 0.5], 4)
    report = calibration(y, p, np.arange(8))
    assert report["calibration_in_the_large"] == pytest.approx(np.log(8) / 2)
    assert report["calibration_intercept"] == pytest.approx(np.log(3))
    assert report["calibration_slope"] == pytest.approx(2 * np.log(3) / np.log(8))
    assert report["citl_status"] == "ok"
    constant = calibration(y, np.full(8, 0.25), np.arange(8))
    assert constant["calibration_in_the_large"] == pytest.approx(np.log(3))
    assert np.isnan(constant["calibration_slope"])
    one_class = calibration(np.zeros(8), p, np.arange(8))
    assert np.isnan(one_class["calibration_in_the_large"])
    assert one_class["citl_status"] == "single_observed_class"


def test_observed_tests_effect_sizes_or_intervals_and_calibration():
    pytest.importorskip("scipy")
    from scipy.stats import fisher_exact, mannwhitneyu, norm

    from ov_radiomics._study_stats import calibration, compare_groups, odds_ratios

    y = np.array([0] * 8 + [1] * 2 + [0] * 3 + [1] * 7)
    x = np.repeat([0.0, 1.0], 10)
    population = pd.DataFrame(dict(patient_id=np.arange(20), x=x, rare=["a"] * 18 + ["b"] * 2))
    options = dict(features=["x"], categorical=["rare"], patient="patient_id", seed=8)
    observed = compare_groups(population, y, ("negative", "positive"), options).set_index("feature")
    rank = mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided", method="asymptotic")
    assert observed.loc["x", "effect"] == pytest.approx(2 * rank.statistic / (9 * 11) - 1)
    assert observed.loc["x", "p_value"] == pytest.approx(rank.pvalue, abs=1e-10)
    assert observed.loc["rare", "test"] == "fisher_2x2"
    assert observed.loc["rare", "p_value"] == pytest.approx(fisher_exact([[11, 7], [0, 2]])[1])
    table = odds_ratios(population, y, ["x"], []).iloc[0]
    ratio = (7 / 3) / (2 / 8)
    margin = norm.ppf(0.975) * np.sqrt(1 / 8 + 1 / 2 + 1 / 3 + 1 / 7)
    assert table.odds_ratio == pytest.approx(ratio)
    assert table.ci_low == pytest.approx(ratio * np.exp(-margin))
    assert table.ci_high == pytest.approx(ratio * np.exp(margin))
    result = calibration(y, np.repeat([0.2, 0.7], 10), population.patient_id)
    assert result["calibration_intercept"] == pytest.approx(0, abs=1e-10)
    assert result["calibration_slope"] == pytest.approx(1)
    invalid = odds_ratios(population, x.astype(int), ["x"], [])
    assert "separation" in invalid.status.item()


def test_mrmr_matches_discrete_pairwise_mutual_information():
    pytest.importorskip("sklearn")
    from sklearn.metrics import mutual_info_score

    from ov_radiomics._study_model import _mrmr

    rng = np.random.default_rng(76)
    x = rng.integers(0, 4, size=(128, 8))
    y = ((x[:, 3] + x[:, 1] + rng.normal(size=128)) > 3).astype(int)
    selected, scores = _mrmr(x, y, 4)
    expected = []
    for position in range(4):
        objective = []
        for j in range(x.shape[1]):
            redundancy = [mutual_info_score(x[:, j], x[:, i]) for i in expected]
            score = mutual_info_score(x[:, j], y) - (np.mean(redundancy) if redundancy else 0)
            objective.append(-np.inf if j in expected else score)
        expected.append(int(np.argmax(objective)))
        assert scores[position] == pytest.approx(max(objective))
    assert selected == expected


@pytest.mark.parametrize("method", ["mrmr", "lasso", "rfe", "filter"])
def test_fold_selection_does_not_read_holdout_or_its_own_validation_patients(method):
    from ov_radiomics._study_model import fit_comparison

    data = study.demo_cohort().dropna(subset=["outcome"])
    train = data.loc[data.split == "train"].copy()
    holdout = data.loc[data.split == "val"].copy()
    y = train.outcome.astype(int).to_numpy()

    def fit(train, holdout):
        return fit_comparison(
            train,
            holdout,
            y,
            ["age", "volume", "texture", "noise", "texture_copy", "constant"],
            ["stage"],
            dict(
                folds=3,
                seed=9,
                method=method,
                top_k=3,
                correlation=0.9,
                alpha=0.01,
                variance=0,
                classes=["0", "1"],
                threshold=0.42,
            ),
        )

    initial, selection, equation = fit(train, holdout)
    shifted = holdout.assign(texture=-1e4, age=1e5, stage="never observed")
    perturbed, _, refit = fit(train, shifted)
    assert equation == refit
    pd.testing.assert_frame_equal(initial.loc[train.index], perturbed.loc[train.index])
    assigned = initial.loc[initial.fold == 1].index
    train.loc[assigned, "texture"] = 80
    train.loc[assigned, "noise"] = train.loc[assigned, "volume"]
    _, another, _ = fit(train, holdout)
    columns = ["feature", "status", "rank", "score", "variance"]
    pd.testing.assert_frame_equal(
        selection.loc[selection.fold == 1, columns], another.loc[another.fold == 1, columns]
    )


def test_single_class_holdout_custom_roles_and_leading_zero_ids(tmp_path):
    data = study.demo_cohort().dropna(subset=["outcome"]).copy()
    data.patient_id = data.patient_id.str[1:]
    data.loc[data.split == "val", "outcome"] = "0"
    data.loc[data.split == "val", "stage"] = "new"
    data["split"] = data.split.map({"train": "A", "val": "B"})
    data["outcome"] = data.outcome.map({"1": "case", "0": "control"})
    data = data.rename(columns={"patient_id": "subject", "outcome": "risk", "split": "partition"})
    source = tmp_path / "cohort.csv"
    data.to_csv(source, index=False)
    output = tmp_path / "report"
    summary = study.run_study(
        source,
        output,
        patient="subject",
        split="partition",
        outcome="risk",
        positive="case",
        train_label="A",
        validation_label="B",
        center="center",
        features=["age", "texture"],
        categorical=["stage"],
        adjust=["age", "stage"],
        folds=3,
    )
    assert summary["odds_scope"] == "prespecified"
    assert summary["n_holdout_novel_category"] == summary["n_holdout"]
    metrics = _table(output, "metrics").query("stage=='holdout'")
    assert metrics.status.eq("single_class").all()
    assert metrics.auc.isna().all()
    assert metrics.brier.notna().all()
    assert not (output / "figures" / "roc.png").exists()
    assert not list((output / "figures").glob("confusion-*"))
    assert not list((output / "figures").glob("scores-*"))
    assert _table(output, "delong").status.item() == "too_few_for_delong"
    receipt = pd.read_csv(output / "tables" / "predictions.csv", dtype={"patient_id": str})
    assert "0001" in set(receipt.patient_id)
    assert set(receipt["prediction::Logistic"]) <= {"case", "control"}


def test_input_safeguards_and_no_partial_publication(tmp_path, monkeypatch):
    data = study.demo_cohort()
    output = tmp_path / "study"
    options = dict(features=["age", "texture"], folds=3)
    duplicate = data.copy()
    duplicate.loc[281, "patient_id"] = data.loc[0, "patient_id"]
    with pytest.raises(ValueError, match="unique non-missing"):
        study.run_study(duplicate, output, **options)
    with pytest.raises(ValueError, match="distinct"):
        study.run_study(data, output, features=["outcome", "texture"])
    with pytest.raises(ValueError, match="--validation-label"):
        study.run_study(data, output, validation_label="misnamed", **options)
    with pytest.raises(ValueError, match="folds"):
        study.run_study(data, output, features=["texture"], folds=150)
    with pytest.raises(ValueError, match="threshold"):
        study.run_study(data, output, threshold=np.nan, **options)
    with pytest.raises(ValueError, match="predictor"):
        study.run_study(data.assign(texture=np.inf), output, **options)
    malformed = tmp_path / "malformed.csv"
    malformed.write_text("id,a,a\nx,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique column"):
        study.run_study(malformed, output, **options)
    assert not output.exists()

    from ov_radiomics import _study_report

    def interrupted(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(_study_report, "write_report", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        study.run_study(data, output, **options)
    assert not list(output.iterdir())


def test_in_memory_api_prediction_and_repeated_export(tmp_path):
    from copy import deepcopy

    frame = study.demo_cohort().rename(columns={"patient_id": "编号"})
    result = study.analyze_study(
        frame,
        patient="编号",
        features=["volume", "texture"],
        categorical=["stage"],
        center="center",
        adjust=["volume", "stage"],
        folds=3,
        threshold=0.6,
    )
    assert isinstance(result, study.StudyResult)
    assert result.metrics is result.tables["metrics"]
    assert result.predictions is result.tables["predictions"]
    assert len(result.exclusions) == 2
    assert not list(tmp_path.iterdir())
    held = result.predictions.query("stage == 'holdout'").set_index("patient_id")
    unlabeled = frame.set_index("编号").loc[held.index].rename_axis("编号").reset_index()
    unlabeled = unlabeled.drop(columns=["outcome", "split", "center"]).sample(
        frac=1, random_state=1
    )
    probabilities = result.predict(unlabeled).set_index("patient_id").loc[held.index]
    np.testing.assert_allclose(probabilities.probability, held.Logistic, atol=1e-12)
    assert probabilities.prediction.equals(held["prediction::Logistic"])
    broken = deepcopy(result.model)
    broken["terms"][0]["coefficient"] += 1.0
    with pytest.raises(ValueError, match="coefficient"):
        study.predict_logistic(unlabeled, broken, patient="编号")
    with pytest.raises(ValueError, match="predictor"):
        result.predict(unlabeled.drop(columns=["volume"]))
    before = result.tables["coefficients"].copy()
    for location in (tmp_path / "a", tmp_path / "b"):
        assert result.save(location) == result.summary
        pd.testing.assert_frame_equal(result.tables["coefficients"], before)
        assert _read(location / "model.json") == result.model
        assert not (location / "demo.csv").exists()
        assert "内置模拟数据" in (location / "index.html").read_text(encoding="utf-8")
    assert (tmp_path / "a/model.json").read_bytes() == (tmp_path / "b/model.json").read_bytes()


def test_preserves_center_scope_and_missing_reasons():
    data = study.demo_cohort().dropna(subset=["outcome"]).copy()
    data.loc[data.center == "B", "center"] = "A"
    data.loc[data.center == "C", "outcome"] = "0"
    data.loc[194, "center"] = None
    data.loc[195, "split"] = None
    data.loc[196, ["age", "texture"]] = np.nan
    data.loc[197, ["outcome", "center"]] = None
    result = study.analyze_study(data, features=["age", "texture"], center="center", folds=3)
    assert set(result.exclusions.reason) == {
        "missing_split",
        "missing_center",
        "all_predictors_missing",
        "missing_outcome|missing_center",
    }
    centers = result.tables["centers"].query("model == 'Logistic'").set_index("center")
    assert centers.loc["A", "seen_in_training"]
    assert not centers.loc["C", "seen_in_training"]
    assert centers.loc["C", "status"] == "single_class"
    assert np.isnan(centers.loc["C", "auc"])
    assert np.isfinite(centers.loc["C", "brier"])
    assert result.summary["n_included"] + result.summary["n_excluded"] == len(data)
    invalid = data.copy()
    invalid.loc[210, "outcome"] = "unknown"
    with pytest.raises(ValueError, match="absent from training"):
        study.analyze_study(invalid, features=["age", "texture"], center="center", folds=3)
    with pytest.raises(ValueError, match="unique non-missing"):
        study.analyze_study(pd.concat([data, data.iloc[:1]]), features=["age"], folds=3)
