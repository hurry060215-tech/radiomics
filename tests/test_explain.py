"""Independent conditional tree enumeration, patient blocks and raw intervention checks."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import datasets, explain, ml, train_models

pytestmark = pytest.mark.usefixtures("native_backend")
FEATURES = ["texture", "volume", "age"]


def patients():
    data = datasets.binary().dropna(subset=["outcome"]).copy()
    data["scan"] = data.patient_id + "a"
    paired = data.iloc[::4].copy()
    paired["texture"] += 0.45
    paired["scan"] = paired.patient_id + "b"
    return pd.concat([data, paired], ignore_index=True)


def brute_shap(forest, point):
    """Enumerate all coalitions for one binary Rust forest (tiny designs only)."""

    def conditional(nodes, index, observed):
        node = nodes[index]
        if node["kind"] == "leaf":
            return node["prediction"][1]
        feature = node["feature"]
        if feature in observed:
            child = node["left"] if point[feature] <= node["threshold"] else node["right"]
            return conditional(nodes, child, observed)
        return (
            sum(
                nodes[node[side]]["samples"] * conditional(nodes, node[side], observed)
                for side in ("left", "right")
            )
            / node["samples"]
        )

    def expectation(subset):
        return np.mean([conditional(tree["nodes"], 0, set(subset)) for tree in forest])

    contributions = []
    for j in range(len(point)):
        total = 0.0
        for n in range(len(point)):
            for known in combinations([k for k in range(len(point)) if k != j], n):
                gain = expectation((*known, j)) - expectation(known)
                total += gain / (len(point) * comb(len(point) - 1, n))
        contributions.append(total)
    return expectation([]), contributions


def test_tree_shap_matches_path_weights_and_plots():
    pytest.importorskip("shap")
    data = patients()
    result = ml.compare(
        data,
        features=FEATURES,
        models=["RandomForest"],
        sample="scan",
        cv=2,
        model_params={"RandomForest": {"trees": 6, "max_depth": 4}},
    )
    held = data.loc[data.split == "val"].sample(n=11, random_state=7)
    tree = explain.tree_shap(result, held)
    fitted = result.models["RandomForest"]
    probabilities = fitted.predict_proba(held)
    assert tree.unit == "probability" and tree.target_class == "1"
    assert tree.values.index.tolist() == held.scan.tolist()
    np.testing.assert_allclose(tree.output, probabilities[:, 1], atol=1e-12)
    for i, point in enumerate(tree.features.to_numpy()):
        base, contributions = brute_shap(fitted.estimator["state"]["trees"], point)
        assert tree.base_value == pytest.approx(base, abs=1e-12)
        np.testing.assert_allclose(tree.values.iloc[i], contributions, atol=1e-12)
    negative = explain.tree_shap(result, held, target_class="0")
    np.testing.assert_allclose(negative.values, -tree.values, atol=1e-12)
    first = tree.values.iloc[0]
    chart = tree.waterfall(row=first.name, max_display=2)
    assert tree.base_value + sum(bar.get_width() for bar in chart.patches) == pytest.approx(
        tree.output.iloc[0]
    )
    assert len(tree.beeswarm().collections) == len(FEATURES)
    assert tree.dependence("texture", interaction="age").get_xlabel() == "texture"


def test_native_rad_without_selector_and_unsorted_rows():
    pytest.importorskip("shap")
    data = patients().rename(columns={"split": "group", "scan": "ID"})
    fit = train_models(
        data,
        "outcome",
        FEATURES,
        models=["RandomForest"],
        cv=3,
        inner_cv=2,
        backend="rust",
        model_params={"RandomForest": {"trees": 8}},
        scale="standard",
    )
    held = data.loc[data.group == "val"].sample(n=8, random_state=42)
    model = fit.models["RandomForest"]
    shap = explain.tree_shap(model, held[held.columns[::-1]])
    np.testing.assert_allclose(
        shap.base_value + shap.values.sum(axis=1), model.predict_proba(held)[:, 1], atol=1e-12
    )


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("name", ["XGBoost", "CatBoost", "LightGBM"])
def test_booster_contributions_reconstruct_prediction_with_original_class_order(task, name):
    pytest.importorskip(name.lower())
    data = datasets.binary().dropna(subset=["outcome"]).copy()
    if task == "multiclass":
        data["outcome"] = np.resize(["c", "d", "a"], len(data))
    if task == "regression":
        data["outcome"] = 1.2 * data.texture + data.volume / 4
    options = {"iterations": 8} if name == "CatBoost" else {"n_estimators": 8}
    result = ml.compare(
        data, features=FEATURES, task=task, models=[name], cv=2, model_params={name: options}
    )
    held = data.loc[data.split == "val"].iloc[:12]
    direct = result.models[name].predict(held)
    if task == "regression":
        tree = explain.tree_shap(result, held)
        assert tree.unit == "prediction"
        np.testing.assert_allclose(tree.base_value + tree.values.sum(axis=1), direct, atol=1.0e-5)
        return
    margins = []
    for label in result.classes:
        tree = explain.tree_shap(result, held, target_class=label)
        margins.append(tree.base_value + tree.values.sum(axis=1))
    if task == "binary":
        score = np.exp(-np.logaddexp(0.0, -np.column_stack(margins)))
    else:
        score = np.exp(np.column_stack(margins))
        score /= score.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(score, direct, rtol=1e-5, atol=2e-6)


def test_pdp_and_ice_average_by_patient_after_raw_intervention():
    data = patients()
    result = ml.compare(data, features=FEATURES, sample="scan", models=["LR"], cv=2)
    held = data.loc[data.split == "val"].sample(frac=1, random_state=6)
    grid = [-1.0, 0.0, 1.0]
    result_curve = explain.partial_dependence(result, held, "texture", grid=grid)
    assert result_curve.ice.shape == (held.patient_id.nunique(), len(grid))
    for value, mean in zip(grid, result_curve.pdp["mean"]):
        actual = result.predict(held.assign(texture=value)).set_index("patient_id").probability
        assert mean == pytest.approx(actual.mean())
        np.testing.assert_allclose(result_curve.ice[value].loc[actual.index], actual)
    pd.testing.assert_frame_equal(explain.ice(result, held, "texture", grid=grid), result_curve.ice)
    assert len(result_curve.plot().lines) == held.patient_id.nunique() + 1
    with pytest.raises(ValueError, match="Grid"):
        explain.partial_dependence(result, held, "texture", grid=[1, 1])
    with pytest.raises(ValueError, match="unavailable"):
        explain.tree_shap(result, held)


def test_permutation_uses_whole_patient_blocks_and_recovers_baseline():
    data = patients()
    result = ml.compare(data, features=FEATURES, sample="scan", models=["LR"], cv=3)
    held = data.loc[data.split == "val"].sample(frac=1, random_state=3)
    options = dict(seed=37, n_repeats=4)
    score = explain.permutation_importance(result, held, **options)
    again = explain.permutation_importance(result, held.iloc[::-1], **options)
    pd.testing.assert_frame_equal(score, again)
    reference = result.metrics.query("stage=='holdout'").auc.item()
    np.testing.assert_allclose(score.baseline, reference, rtol=1e-13)
    assert score.permutable_rows.eq(len(held)).all()
    with pytest.raises(ValueError, match="one evaluation"):
        explain.permutation_importance(result, data)
    with pytest.raises(ValueError, match="consistent outcome"):
        explain.permutation_importance(result, held.assign(outcome=None))
