"""External numerical references and leakage checks for survival comparisons."""

import json
import re
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import survival as sur

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.mark.parametrize(
    "l1_ratio, expected",
    [
        (
            1.0,
            [
                [0.001449027129, 0.21916816858],
                [0.01401155743, 0.41582015636],
                [0.02042471296, 0.51101285638],
                [0.02569209356, 0.58557336579],
                [0.02689911938, 0.60215228946],
            ],
        ),
        (
            0.6,
            [
                [0.01034812489, 0.32646943521],
                [0.01807272878, 0.45765521471],
                [0.02236556836, 0.52885721862],
                [0.02606579706, 0.58864345590],
                [0.02693615621, 0.60244801941],
            ],
        ),
    ],
)
def test_path_matches_glmnet_and_reloads(l1_ratio, expected, tmp_path):
    # R glmnet 5.0, family="cox", Breslow ties, standardize=TRUE, thresh=1e-16.
    d = sur.demo_cohort()
    tr = d.iloc[:160]
    x = tr[["age", "score"]]
    alphas = [0.2, 0.1, 0.05, 0.01, 0.001]
    result = sur.fit_penalized_cox(
        x,
        tr.duration,
        tr.event,
        patients=tr.patient_id,
        folds=3,
        l1_ratio=l1_ratio,
        alphas=alphas,
        tolerance=1e-8,
    )
    np.testing.assert_allclose(result.path, expected, atol=1e-7, rtol=1e-6)
    assert result.cv.kkt.max() <= 1e-8
    assert result.cv.selected.sum() == 1
    assert result.alpha == result.cv.alpha.iloc[result.cv.mean_loss.argmin()]
    assert np.array_equal(result.cv.alpha, np.array(alphas))
    saved = tmp_path / "path.json"
    result.save(saved)
    assert "SIM-" not in saved.read_text()
    restored = sur.PenalizedCoxModel.load(saved)
    pred = result.predict(d, [12, 24, 36])
    after = restored.predict(d[["score", "age"]], [12, 24, 36])
    pd.testing.assert_frame_equal(pred, after, check_exact=True)
    with pytest.raises(FileExistsError):
        result.save(saved)
    broken = restored.to_dict()
    broken["fit"]["baseline"][0]["cumulative_hazard"] = -1.0
    with pytest.raises(ValueError):
        sur.PenalizedCoxModel.from_dict(broken)


def test_grouped_loss_subtracts_same_fit_breslow_log_likelihoods():
    cohort = sur.demo_cohort().iloc[:96].copy()
    t = cohort.duration.to_numpy()
    event = cohort.event.astype(bool).to_numpy()
    x = cohort[["age", "score"]].copy()
    x.loc[::5, "age"] = np.nan
    args = dict(folds=3, alphas=[0.03])
    grouped = sur.fit_penalized_cox(x, t, event, patients=cohort.patient_id, **args)
    separate = sur.fit_penalized_cox(
        x, t, event, patients=cohort.patient_id, cv_loss="heldout", **args
    )
    assert grouped.cv.cv_loss.item() == "grouped"
    assert separate.cv.cv_loss.item() == "heldout"
    for fold in range(1, 4):
        valid = cohort.patient_id.isin(grouped.folds.query("fold == @fold").patient_id).to_numpy()
        train = ~valid
        fitted = sur.fit_penalized_cox(x[train], t[train], event[train], **args)
        eta = x.fillna(x[train].median()).to_numpy() @ fitted.coefficients.coefficient.to_numpy()

        def nll(rows):
            return sum(
                np.log(np.exp(eta[rows & (t >= t[i])]).sum()) - eta[i]
                for i in np.flatnonzero(rows & event)
            )

        n = (valid & event).sum()
        expected = (nll(train | valid) - nll(train)) / n
        assert grouped.cv[f"loss_{fold}"].item() == pytest.approx(expected, abs=1e-10)
        assert separate.cv[f"loss_{fold}"].item() == pytest.approx(nll(valid) / n, abs=1e-10)
    with pytest.raises(ValueError, match="two observed events"):
        sur.fit_penalized_cox(x, t, np.arange(len(x)) < 5, **args)
    with pytest.raises(ValueError, match="cv_loss"):
        sur.fit_penalized_cox(x, t, event, cv_loss="unknown", **args)


def test_screening_penalty_scale_and_medians_are_fit_per_training_fold():
    d = sur.demo_cohort().iloc[:120].copy()
    rng = np.random.default_rng(144)
    x = pd.DataFrame(rng.normal(size=(120, 140)), columns=[f"X{i}" for i in range(140)])
    x["score"] = d.score
    x["constant"] = 1.0
    x["duplicate"] = d.score
    x.loc[::10, "X2"] = np.nan
    x["unmeasured"] = np.nan

    def fit(data):
        sub = d.loc[data.index]
        return sur.fit_penalized_cox(
            data,
            sub.duration,
            sub.event,
            patients=sub.patient_id,
            screen_k=6,
            folds=4,
            seed=773,
            l1_ratio=0.65,
            fractions=[1, 0.4, 0.2, 0.1],
            selection="one_se",
        )

    result = fit(x)
    assert len(result.path.columns) > len(d)
    assert result.screening.retained.sum() == 6
    assert not result.screening.query("feature in ['constant', 'unmeasured']").retained.any()
    assert result.path.iloc[0].eq(0).all()
    best = result.cv.mean_loss.idxmin()
    assert (
        result.alpha
        == result.cv.loc[
            result.cv.mean_loss <= result.cv.mean_loss[best] + result.cv.se_loss[best], "alpha"
        ].max()
    )
    identical = fit(x.sample(frac=1, random_state=4))
    assert result.to_dict() == identical.to_dict()
    mask = d.patient_id.isin(result.folds.query("fold==1").patient_id)
    changed = x.copy()
    changed.loc[mask, "X2"] = 1e4
    changed.loc[mask, "score"] *= -5
    perturbed = fit(changed)
    np.testing.assert_array_equal(result.cv.alpha_1, perturbed.cv.alpha_1)
    selected = result.coefficients.query("selected").feature.tolist()
    pd.testing.assert_frame_equal(result.predict(x, [12]), result.predict(x[selected], [12]))
    assert result.predict(x, [500]).survival_500.isna().all()


@pytest.mark.parametrize(
    "bad",
    [
        {"folds": 1},
        {"screen_k": 0},
        {"l1_ratio": 0},
        {"fractions": [1, 0.1, 0.1]},
        {"fractions": [1.1, 0.5]},
        {"alphas": [0.0]},
        {"alphas": [0.2], "fractions": [0.2]},
        {"selection": "holdout"},
    ],
)
def test_invalid_path_arguments_fail(bad):
    data = sur.demo_cohort().iloc[:40]
    with pytest.raises(ValueError):
        sur.fit_penalized_cox(data[["age"]], data.duration, data.event, **bad)


def test_duplicate_identity_and_shuffled_indexes_rejected():
    data = sur.demo_cohort().iloc[:40]
    with pytest.raises(ValueError, match="unique"):
        sur.fit_penalized_cox(data[["age"]], data.duration, data.event, patients=["p"] * 40)
    with pytest.raises(ValueError, match="indexes"):
        sur.fit_penalized_cox(data[["age"]], data.duration.iloc[::-1], data.event)
    with pytest.raises(ValueError, match="informative"):
        sur.fit_penalized_cox(data.assign(age=1.0)[["age"]], data.duration, data.event)


def test_cox_diagnostics_match_r_survival_383_breslow():
    # R survival 3.8.3 coxph(...,ties="breslow"), cox.zph(transform="identity").
    d = sur.demo_cohort().iloc[:160]
    x = d[["age", "score"]]
    univariate = sur.univariate_cox(x.assign(constant=1.0), d.duration, d.event)
    assert univariate.status.tolist() == ["ok", "ok", "unavailable"]
    np.testing.assert_allclose(
        univariate.coefficient.iloc[:2], [0.029953102682, 0.650849659946], rtol=1e-8
    )
    np.testing.assert_allclose(
        univariate.q_bh.iloc[:2], [0.000408411120765, 8.0133432e-8], rtol=1e-6
    )
    result = sur.schoenfeld(x, d.duration, d.event)
    np.testing.assert_allclose(
        result.tests.chi_square, [1.641046560085, 1.737181512619, 3.177962850957], rtol=1e-8
    )
    np.testing.assert_allclose(
        result.tests.p_value, [0.200181936392, 0.187496344323, 0.204133430988], rtol=1e-8
    )
    np.testing.assert_allclose(
        result.residuals.iloc[0], [1, 13.973440917006, -1.258623903903], rtol=1e-8
    )
    np.testing.assert_allclose(
        result.scaled.iloc[0], [1, 0.14062829255, -1.185952863148], rtol=1e-8
    )
    assert len(result.residuals) == d.event.sum()
    with pytest.raises(ValueError, match="training data"):
        sur.schoenfeld(x + 1, d.duration, d.event, model=sur.fit_cox(x, d.duration, d.event))


def test_ipcw_metric_oracles_and_support():
    # Independent scikit-survival 0.25.0 comparison on an event-before-censor
    # grid. Keep original predictions, move events 0.25 before their integer
    # censoring times and move strict tau by the same amount (test below).
    d = sur.demo_cohort()
    tr, val = d.iloc[:160], d.iloc[160:]
    model = sur.fit_cox(tr[["age", "score"]], tr.duration, tr.event)
    score = model.predict(val, [12, 24, 36])
    params = (tr.duration, tr.event, val.duration, val.event)
    concordance = sur.uno_c_index(*params, score.risk_score, tau=36)
    assert concordance["c_index"] == pytest.approx(0.6076641124434898, abs=1e-12)
    loss = sur.integrated_brier_score(*params, score.iloc[:, 2:], [12, 24, 36])
    assert loss["ibs"] == pytest.approx(0.21094738848211403, abs=1e-10)
    np.testing.assert_allclose(
        loss["brier"], [0.21311712965603263, 0.2088146844890051, 0.21304305529441336], atol=1e-10
    )
    assert (
        sur.uno_c_index(*params, score.risk_score, tau=500)["status"] == "outside_training_followup"
    )
    assert (
        sur.integrated_brier_score(*params, model.predict(val, [12, 500]).iloc[:, 2:], [12, 500])[
            "ibs"
        ]
        is None
    )
    with pytest.raises(ValueError, match="increasing"):
        sur.integrated_brier_score(*params, score.iloc[:, 2:], [24, 12, 36])
    with pytest.raises(ValueError, match="indexes"):
        sur.uno_c_index(*params, score.risk_score.iloc[::-1], tau=36)


def test_independent_ipcw_reference_at_tied_times():
    metrics = pytest.importorskip("sksurv.metrics")
    util = pytest.importorskip("sksurv.util")
    d = sur.demo_cohort()
    tr, va = d.iloc[:160], d.iloc[160:]
    risk = va.score.to_numpy()
    h = np.array([12, 24, 36])
    predictions = np.exp(-np.exp(risk[:, None]) * h / 48)
    # On this integer grid, placing events just before the censoring instants
    # preserves risk sets, control horizons and all pairwise orderings.
    ordered = util.Surv.from_arrays(d.event, d.duration - 0.25 * d.event)
    args = (tr.duration, tr.event, va.duration, va.event)
    expected_auc = metrics.cumulative_dynamic_auc(ordered[:160], ordered[160:], risk, h)[0]
    actual_auc = [sur.time_dependent_roc(*args, risk, t)[0]["auc"] for t in h]
    np.testing.assert_allclose(actual_auc, expected_auc, atol=1e-12, rtol=0)
    actual = sur.integrated_brier_score(*args, predictions, h)
    expected = metrics.brier_score(ordered[:160], ordered[160:], predictions, h)[1]
    np.testing.assert_allclose(actual["brier"], expected, atol=1e-12, rtol=0)
    expected_c = metrics.concordance_index_ipcw(ordered[:160], ordered[160:], risk, tau=35.75)[0]
    assert sur.uno_c_index(*args, risk, tau=36)["c_index"] == pytest.approx(expected_c, abs=1e-12)


def test_calibration_and_ipcw_net_benefit_keep_prediction_ties():
    args = ([1, 2, 2, 3, 4], [1, 1, 0, 1, 1], [1, 2, 2, 4], [1, 1, 0, 1], [0.2, 0.5, 0.1, 0.75])
    result = sur.survival_dca(*args, horizon=2, thresholds=[0.25, 0.5, 0.9])
    assert result.predicted_high.tolist() == [4, 3, 1]
    np.testing.assert_allclose(result.net_benefit, [(2 - 1.5 / 3) / 4, 2 / 4, 0])
    np.testing.assert_allclose(result.treat_all, [(2 - 1.5 / 3) / 4, 0.5 / 4, (2 - 1.5 * 9) / 4])
    with pytest.raises(ValueError):
        sur.survival_dca(*args, horizon=2, thresholds=[1.0])
    km = sur.survival_calibration([1, 2, 2, 4], [1, 1, 0, 1], [0.5] * 4, horizon=2, bins=4)
    assert len(km) == 1 and km.observed.item() == pytest.approx(0.5)
    unsupported = sur.survival_calibration([1, 2], [1, 0], [0.5] * 2, horizon=4)
    assert (
        unsupported.status.item() == "outside_group_followup" and unsupported.observed.isna().all()
    )


def test_competing_events_match_r_multistate_survfit():
    # survfit(Surv(t,factor(cause)) ~ 1) at tied event/censoring times.
    t = [1, 2, 2, 3, 5, 5]
    event = [2, 1, 0, 2, 1, 0]
    a = sur.aalen_johansen(t, event, cause=1)
    b = sur.aalen_johansen(t, event, cause=2)
    np.testing.assert_allclose(a.cumulative_incidence, [0, 1 / 6, 1 / 6, 7 / 18])
    np.testing.assert_allclose(b.cumulative_incidence, [1 / 6, 1 / 6, 7 / 18, 7 / 18])
    np.testing.assert_allclose(a.cumulative_incidence + b.cumulative_incidence + a.event_free, 1)
    assert sur.aalen_johansen(t, [300, 1, 0, 300, 1, 0], cause=300).cumulative_incidence.equals(
        b.cumulative_incidence
    )
    with pytest.raises(ValueError, match="positive"):
        sur.aalen_johansen(t, event, cause=0)
    with pytest.raises(ValueError):
        sur.aalen_johansen(t, [1, 0, 0, -1, 1, 0])


def test_common_cohort_holdout_invariance_and_numeric_bundle(tmp_path):
    data = sur.demo_cohort()
    data.loc[161, "score"] = np.nan
    groups = {"image": ["score"], "clinical": ["age"], "combined": ["score", "age"]}

    def compare(frame):
        return sur.compare_survival(
            frame,
            groups,
            models=["cox", "lasso", "elastic_net"],
            folds=3,
            fractions=[1, 0.4, 0.1],
            horizons=[12, 24],
            seed=7,
        )

    result = compare(data)
    changed = data.sample(frac=1, random_state=8).copy()
    changed.loc[changed.split == "val", "event"] = 0
    changed.loc[changed.split == "val", "age"] += 10
    other = compare(changed)
    assert result.bundle.to_dict() == other.bundle.to_dict()
    assert result.metrics.query("split=='val'").n.eq(79).all()
    assert other.metrics.query("split=='val'").harrell_c.isna().all()
    assert len(result.exclusions) == 1
    assert len(result.predictions) == 239 * 9
    folds = result.tables["folds"]
    assert folds.groupby("patient_id").fold.nunique().eq(1).all()
    assert set(folds.patient_id) == set(data.loc[data.split == "train", "patient_id"])
    location = tmp_path / "models.json"
    location.write_text(json.dumps(result.bundle.to_dict()))
    assert "SIM-" not in location.read_text()
    loaded = sur.load_survival_models(location)
    inputs = data.dropna().drop(columns=["split", "duration", "event"]).iloc[::-1]
    replay = loaded.predict(inputs)
    keys = ["feature_set", "model", "patient_id"]
    expected = result.predictions[replay.columns]
    pd.testing.assert_frame_equal(
        replay.set_index(keys).sort_index(), expected.set_index(keys).sort_index(), check_exact=True
    )


def test_cli_comparison_and_report_files(tmp_path):
    dest = tmp_path / "study"
    sur.main(
        [
            "--demo",
            "--models",
            "lasso",
            "--features",
            "score",
            "age",
            "--output",
            str(dest),
            "--fractions",
            "1",
            "0.4",
            "0.1",
            "--horizons",
            "12",
            "24",
        ]
    )
    assert json.loads((dest / "summary.json").read_bytes())["synthetic"]
    page = (dest / "index.html").read_text(encoding="utf8")
    assert "模拟数据" in page
    for item in re.findall(r'(?:href|src)="([^"]+)"', page):
        assert (dest / item).stat().st_size > 0, item
    loaded = sur.load_survival_models(dest)
    raw = pd.read_csv(dest / "synthetic.csv")
    compare = loaded.predict(raw)
    observed = pd.read_csv(dest / "predictions.csv")
    np.testing.assert_allclose(compare.risk_score, observed.risk_score, rtol=1e-9)
    with pytest.raises(SystemExit):
        sur.main(["--demo", "--models", "lasso", "--features", "score", "--output", str(dest)])


@pytest.mark.parametrize("offset", [-1000.0, 0.0, 1000.0])
def test_log_domain_boosted_baseline_and_legacy_model_reload(offset):
    from ov_radiomics._survival_trees import _boost_baseline

    t = np.array([1.0, 2.0, 2.0, 3.0])
    events = np.array([True, True, False, True])
    with np.errstate(over="raise", divide="raise"):
        baseline, logged = _boost_baseline(t, events, np.full(4, offset))
        model = sur.SurvivalTreeModel(
            "boosting", ["x"], [[[offset]]], offset, 3.0, baseline, log_scale=logged
        )
        payload = json.loads(json.dumps(model.to_dict(), allow_nan=False))
        assert payload["schema"].endswith("v2" if offset else "v1")
        restored = sur.SurvivalTreeModel.from_dict(payload)
        prob = (
            restored.predict(pd.DataFrame({"x": [0.0]}), [0.5, 1.0, 2.0, 3.0])
            .iloc[0, 2:]
            .to_numpy(float)
        )
    expected = np.exp(-np.cumsum([0.0, 1 / 4, 1 / 3, 1.0]))
    np.testing.assert_allclose(prob, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("method", ["rsf", "boosting"])
def test_optional_trees_produce_detached_prediction_state(method):
    ensemble = pytest.importorskip("sksurv.ensemble")
    util = pytest.importorskip("sksurv.util")
    d = sur.demo_cohort()
    x = d[["age", "score"]]
    train = x.iloc[:160]
    holdout = x.iloc[160:]
    y = util.Surv.from_arrays(d.event.iloc[:160], d.duration.iloc[:160])
    fitted = sur.fit_survival_tree(
        train, d.duration.iloc[:160], d.event.iloc[:160], model=method, trees=12
    )
    options = dict(n_estimators=12, random_state=42, max_depth=4, min_samples_leaf=5)
    oracle = (
        ensemble.RandomSurvivalForest(**options, max_features="sqrt", n_jobs=1)
        if method == "rsf"
        else ensemble.GradientBoostingSurvivalAnalysis(**options, loss="coxph", learning_rate=0.05)
    )
    oracle.fit(train.to_numpy(dtype=np.float32), y)
    payload = json.loads(json.dumps(fitted.to_dict()))
    result = sur.SurvivalTreeModel.from_dict(payload).predict(
        holdout[["score", "age"]], [12, 24, 36]
    )
    raw = holdout.to_numpy()
    np.testing.assert_allclose(result.risk_score, oracle.predict(raw), atol=1e-12)
    score = np.stack([curve([12, 24, 36]) for curve in oracle.predict_survival_function(raw)])
    np.testing.assert_allclose(result.iloc[:, 2:], score, atol=1e-12)
    corrupt = deepcopy(payload)
    corrupt["trees"][0][0] = [0, 0.2, 0, 1]
    with pytest.raises(ValueError, match="split"):
        sur.SurvivalTreeModel.from_dict(corrupt)
