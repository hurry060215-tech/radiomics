"""Native reclassification versus direct patient enumeration and paired resampling."""

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import evaluation

pytestmark = pytest.mark.usefixtures("native_backend")


def oracle(y, a, b, cutoffs):
    def auc(x):
        distance = x[y == 1, None] - x[y == 0][None, :]
        return np.mean((distance > 0) + 0.5 * (distance == 0))

    shift = b - a
    move = np.sign(np.digitize(b, cutoffs) - np.digitize(a, cutoffs)) if cutoffs else np.sign(shift)
    event = move[y == 1].mean()
    nonevent = -move[y == 0].mean()
    return [
        auc(b) - auc(a),
        ((y - a) ** 2 - (y - b) ** 2).mean(),
        shift[y == 1].mean() - shift[y == 0].mean(),
        event,
        nonevent,
        event + nonevent,
    ]


@pytest.mark.parametrize("cutoffs", [[], [0.2, 0.5, 0.8]])
def test_independent_interval_and_patient_alignment(cutoffs):
    y = np.array([1, 1, 0, 0, 0, 1, 0, 1])
    a = np.array([0.3, 0.6, 0.5, 0.2, 0.6, 0.4, 0.8, 0.2])
    b = np.array([0.8, 0.6, 0.1, 0.1, 0.2, 0.5, 0.9, 0.5])
    observed = evaluation.reclassification(y, a, b, cutoffs=cutoffs, n_bootstrap=100, seed=77)
    np.testing.assert_allclose(observed.estimate, oracle(y, a, b, cutoffs), atol=1e-12)
    random = np.random.RandomState(77)
    rows = []
    for _ in range(100):
        idx = np.r_[random.choice(np.flatnonzero(y), 4), random.choice(np.flatnonzero(1 - y), 4)]
        rows.append(oracle(y[idx], a[idx], b[idx], cutoffs))
    np.testing.assert_allclose(
        observed[["lower", "upper"]], np.quantile(rows, [0.025, 0.975], axis=0).T, atol=1e-12
    )
    paired = pd.DataFrame(dict(patient_id=list("abcdefgh"), outcome=y, old=a, new=b))
    check = evaluation.compare_risk(
        paired.sample(frac=1), "old", "new", cutoffs=cutoffs, n_bootstrap=100, seed=77
    )
    pd.testing.assert_frame_equal(check[observed.columns], observed)


def test_invalid_populations_and_null_comparison():
    y = pd.Series([1, 1, 0, 0])
    a = pd.Series([0, 0.5, 0.5, 1])
    result = evaluation.reclassification(y, a, a, n_bootstrap=20)
    assert (result[["estimate", "lower", "upper"]] == 0).all().all()
    with pytest.raises(ValueError, match="cutoffs"):
        evaluation.reclassification(y, a, a, cutoffs=[0.5, 0.5])
    with pytest.raises(ValueError, match="indices"):
        evaluation.reclassification(y, a, a[::-1])
    with pytest.raises(ValueError, match="two distinct"):
        evaluation.reclassification([1, 0, 0], a[:3], a[:3])


def test_binary_stability_and_direct_selection_use_same_logistic_loss():
    import ov_radiomics as rad

    data = rad.datasets.binary().dropna(subset=["outcome"])
    cols = ["volume", "texture", "age", "noise"]
    train = data.query("split=='train'")
    y = train.outcome.astype(int)
    model = rad.FeatureSelector(backend="rust", univariate=None)
    computed = evaluation.stability(data, cols, method="lasso", cv=3, repeats=1)
    assert computed.attrs["sparse_method"] == "binary_l1_logistic"
    flags = computed.set_index("feature")
    for f, (idx, _) in enumerate(rad.training_folds(train.patient_id, y, cv=3, seed=42), 1):
        fit = model.fit(train[cols].iloc[idx], y.iloc[idx])
        assert fit.sparse_method_ == "binary_l1_logistic"
        assert set(flags.loc[flags[f"repeat_1_fold_{f}"] == 1].index) == set(fit.selected_features_)
    legacy = evaluation.stability(
        data, cols, method="lasso", cv=3, repeats=1, sparse_method="squared_lasso"
    )
    assert legacy.attrs["sparse_method"] == "squared_lasso"
    path = model.fit_path(train[cols], y, patients=train.patient_id, alphas=[0.01, 0.02])
    assert path.sparse_method_ == "squared_lasso"
    j = list(path.lasso_path_["alphas"]).index(path.alpha_)
    np.testing.assert_allclose(
        path.coefficients_, path.lasso_path_["coefficients"][:, j], atol=1e-7
    )


def test_stability_never_learns_from_validation_rows():
    import ov_radiomics as rad

    data = rad.datasets.binary().dropna(subset=["outcome"])

    def run(x):
        return evaluation.stability(
            x, ["volume", "texture", "noise", "age"], top_k=2, cv=3, repeats=3
        )

    first = run(data)
    assert len(first.columns) == 11 and first.frequency.sum() == pytest.approx(2)
    data.loc[data.split == "val", "volume"] = 1e6
    pd.testing.assert_frame_equal(first, run(data))
    repeated = pd.concat([data, data.head(1).assign(split="val")])
    with pytest.raises(ValueError, match="split membership"):
        run(repeated)
