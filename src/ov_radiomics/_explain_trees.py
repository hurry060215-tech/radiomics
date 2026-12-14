"""Tree-path-dependent Shapley values in the estimator's actual output space."""

import numpy as np

from ._ml_estimators import optional


def _native_forest(fitted):
    """Convert typed Rust leaves and training node counts to SHAP tree dictionaries."""
    forest = fitted.estimator["state"]
    if forest["kind"] != "forest":
        raise ValueError("TreeSHAP requires a fitted tree ensemble or decision tree.")
    trees = []
    for tree in forest["trees"]:
        nodes = tree["nodes"]
        left = np.full(len(nodes), -1, dtype=np.int32)
        right = left.copy()
        features = left.copy()
        thresholds = np.zeros(len(nodes))
        values = np.zeros((len(nodes), len(fitted.classes) or 1))
        weights = np.zeros(len(nodes))
        for i, node in enumerate(nodes):
            weights[i] = node["samples"]
            if node["kind"] == "leaf":
                values[i] = np.asarray(node["prediction"]) / len(forest["trees"])
            else:
                features[i] = node["feature"]
                left[i] = node["left"]
                right[i] = node["right"]
                thresholds[i] = node["threshold"]
        trees.append(
            dict(
                children_left=left,
                children_right=right,
                children_default=left,
                features=features,
                thresholds=thresholds,
                values=values,
                node_sample_weight=weights,
            )
        )
    return dict(
        trees=trees,
        input_dtype=np.float64,
        internal_dtype=np.float64,
        tree_output="probability" if fitted.classes else "raw_value",
    )


def _boost(fitted, values):
    """Use each booster’s exact tree contributions, including its own bias term."""
    model = fitted.estimator
    if fitted.name == "XGBoost":
        xgb = optional("xgboost", "boost")
        matrix = xgb.DMatrix(values)
        inference = model.get_booster()
        shap = inference.predict(matrix, pred_contribs=True, strict_shape=True)
        scores = inference.predict(matrix, output_margin=True, strict_shape=True)
    elif fitted.name == "LightGBM":
        shap = model.booster_.predict(values, pred_contrib=True, num_threads=1)
        scores = model.booster_.predict(values, raw_score=True, num_threads=1)
    else:
        catboost = optional("catboost", "boost")
        shap = model.get_feature_importance(
            catboost.Pool(values), type="ShapValues", thread_count=1
        )
        scores = model.predict(values, prediction_type="RawFormulaVal", thread_count=1)
    n, p = values.shape
    shap = np.asarray(shap, dtype=float).reshape(n, -1, p + 1)
    bias = shap[:, :, -1]
    if not np.allclose(bias, bias[0], rtol=1e-6, atol=1e-7):
        raise ValueError("Expected a constant TreeSHAP baseline per output.")
    return shap[:, :, :-1].transpose(0, 2, 1), bias[0], np.asarray(scores).reshape(n, -1)


def _shap_matrix(explainer, values):
    raw = explainer.shap_values(values, check_additivity=False)
    if isinstance(raw, list):
        raw = np.stack(raw, axis=2)
    return np.asarray(raw, dtype=float).reshape(len(values), values.shape[1], -1)


def _gradient(fitted, values, shap):
    """Explain each additive regression tree on its corresponding class margin."""
    estimator = fitted.estimator
    scores = np.asarray(estimator.decision_function(values)).reshape(len(values), -1)
    output = np.zeros((*values.shape, scores.shape[1]))
    base = np.zeros(scores.shape[1])
    offset = scores.copy()
    for stage in estimator.estimators_:
        for j, tree in enumerate(stage):
            scale = estimator.learning_rate
            explain = shap.TreeExplainer(tree, feature_perturbation="tree_path_dependent")
            output[:, :, j] += scale * _shap_matrix(explain, values)[:, :, 0]
            base[j] += scale * float(np.asarray(explain.expected_value).reshape(-1)[0])
            offset[:, j] -= scale * tree.predict(values)
    if not np.allclose(offset, offset[0], rtol=1e-7, atol=1e-7):
        raise ValueError("GradientBoosting requires a constant initial prediction for TreeSHAP.")
    return output, base + offset[0], scores


def tree_contributions(fitted, design, code):
    values = design.to_numpy(dtype=float)
    actual = fitted._apply(design)
    margin = False
    if fitted.name in ("CatBoost", "XGBoost", "LightGBM"):
        contributions, base, output = _boost(fitted, values)
        margin = bool(fitted.classes)
    else:
        if fitted.name not in ("RandomForest", "DecisionTree", "ExtraTrees", "GradientBoosting"):
            raise ValueError(f"TreeSHAP is unavailable for {fitted.name}.")
        shap = optional("shap", "explain")
        if fitted.name == "GradientBoosting" and fitted.classes:
            contributions, base, output = _gradient(fitted, values, shap)
            margin = True
        else:
            forest = _native_forest(fitted) if fitted.backend == "rust" else fitted.estimator
            explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
            contributions = _shap_matrix(explainer, values)
            base = np.atleast_1d(explainer.expected_value).astype(float)
            output = actual.reshape(len(values), -1)
    if contributions.shape[2] != output.shape[1] or base.shape != (output.shape[1],):
        raise ValueError("The TreeSHAP outputs disagree with the fitted class order.")
    reconstructed = contributions.sum(axis=1) + base
    if not np.allclose(reconstructed, output, rtol=1e-5, atol=1e-5):
        raise ArithmeticError("TreeSHAP does not reconstruct the saved model output.")
    sign = 1.0
    if margin:
        if output.shape[1] == 1:
            probabilities = np.exp(-np.logaddexp(0.0, -output[:, 0]))
            if not np.allclose(probabilities, actual[:, 1], rtol=1e-5, atol=1e-6):
                raise ValueError("The estimator link differs from binary log odds.")
            sign = 1.0 if code == 1 else -1.0
            code = 0
        else:
            probabilities = np.exp(output - output.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            if not np.allclose(probabilities, actual, rtol=1e-5, atol=1e-6):
                raise ValueError("The estimator link differs from multiclass softmax.")
    unit = (
        ("log_odds" if len(fitted.classes) == 2 else "margin")
        if margin
        else ("probability" if fitted.classes else "prediction")
    )
    return sign * contributions[:, :, code], float(sign * base[code]), sign * output[:, code], unit
