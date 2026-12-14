"""Independent checks for native ranking and grouped sparse paths."""

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


def test_binned_mrmr_keeps_ties_and_matches_pairwise_reference():
    score = pytest.importorskip("sklearn.metrics").mutual_info_score
    rankdata = pytest.importorskip("scipy.stats").rankdata
    rng = np.random.default_rng(196)
    x = rng.normal(size=(92, 12)).round(1)
    y = np.argmax(x[:, :3], axis=1)
    codes = [((rankdata(c) - 0.5) * 5 / len(y)).astype(int) for c in x.T]
    ranking = rad.rank_features(x, y, method="mrmr", top_k=6, task="multiclass")
    chosen = []
    for row in ranking.itertuples():
        values = []
        for j, column in enumerate(codes):
            redundancy = np.mean([score(column, codes[i]) for i in chosen]) if chosen else 0
            values.append(score(column, y) - redundancy if j not in chosen else -np.inf)
        assert row.feature_index == np.argmax(values)
        assert row.score == pytest.approx(max(values), abs=1e-12)
        chosen.append(row.feature_index)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_native_rfe_matches_independent_refits(task):
    sklearn = pytest.importorskip("sklearn.linear_model")
    rfe = pytest.importorskip("sklearn.feature_selection").RFE
    rng = np.random.default_rng(17)
    x = rng.normal(size=(180, 15))
    signal = x[:, 0] + 1.2 * x[:, 1] - 0.8 * x[:, 2] + 0.6 * x[:, 3] + rng.normal(size=len(x))
    if task == "regression":
        y = signal
        model = sklearn.Ridge(alpha=1.0, solver="svd")
    else:
        y = np.digitize(signal, [0] if task == "binary" else [-1.0, 1.0])
        model = sklearn.LogisticRegression(max_iter=5000, tol=1e-10)
    fitted = rfe(model, n_features_to_select=4, step=0.15).fit(x, y)
    expected = np.where(fitted.support_)[0]
    result = rad.rank_features(x, y, method="rfe", task=task, top_k=4)
    assert sorted(result.feature_index) == list(expected)
    scores = np.linalg.norm(np.atleast_2d(fitted.estimator_.coef_), axis=0)
    np.testing.assert_allclose(result.sort_values("feature_index").score, scores, atol=2e-5)


def test_lasso_path_matches_independent_fold_preprocessing():
    lasso = pytest.importorskip("sklearn.linear_model").Lasso
    rng = np.random.default_rng(135)
    x = pd.DataFrame(rng.normal(size=(84, 4)), columns=list("abcd"))
    y = 2 * x.a + 0.35 * x.b + rng.normal(size=len(x))
    x.loc[::7, "c"] = np.nan
    path = rad.FeatureSelector(
        backend="rust", task="regression", univariate=None, corr_threshold=None, cv=4
    ).fit_path(x, y, patients=np.repeat(np.arange(42), 2), alphas=[0.001, 0.02, 0.1])

    def scaled(train, test):
        a = train.fillna(train.median())
        return (test.fillna(train.median()) - a.mean()) / a.std(ddof=0)

    for j, alpha in enumerate(path.lasso_path_["alphas"]):
        model = lasso(alpha=alpha, max_iter=10000, tol=1e-11).fit(scaled(x, x), y)
        np.testing.assert_allclose(model.coef_, path.lasso_path_["coefficients"][:, j], atol=2e-7)
        scores = []
        for fit, check in path.fold_indices_:
            a, b = x.iloc[fit], x.iloc[check]
            pred = model.fit(scaled(a, a), y.iloc[fit]).predict(scaled(a, b))
            scores.append(np.mean((pred - y.iloc[check]) ** 2))
        assert path.lasso_cv_results_.mean_mse.iloc[j] == pytest.approx(np.mean(scores), abs=2e-7)


def test_grouped_folds_keep_patients_together_and_reject_mismatched_targets():
    patients = pd.Series(np.repeat(np.arange(16), 2))
    y = patients % 2
    for fit, valid in rad.training_folds(patients, y, cv=4):
        assert not set(patients[fit]) & set(patients[valid])
    y.iloc[0] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        rad.training_folds(patients, y, cv=4)
    with pytest.raises(ValueError, match="aligned"):
        rad.training_folds(patients, y[::-1])
