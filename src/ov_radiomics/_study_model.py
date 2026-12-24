"""Training-only feature transforms and shared patient folds for binary studies."""

from itertools import chain

import numpy as np
import pandas as pd

from ._native_common import buffer_array, model_target, numeric_buffer, request
from ._native_learning import _model_spec
from ._native_selection import NativeFeatureSelector
from .plotting import expit
from .selection import rank_features
from .split import training_folds


def _mrmr(values, y, k):
    ranking = rank_features(values, y, method="mrmr", top_k=k)
    return ranking.feature_index.tolist(), ranking.score.tolist()


def _rank(x, y, state, method, top_k):
    """Return selected column positions and their method-specific ranking statistic."""
    values = x.to_numpy()
    k = min(top_k, x.shape[1])
    if method == "mrmr":
        return _mrmr(values, y, k)
    if method == "rfe":
        ranking = rank_features(values, y, method="rfe", top_k=k)
        return ranking.feature_index.tolist(), ranking.score.tolist()
    if method == "lasso":
        sparse = state["sparse"]
        coefficients = np.abs(np.asarray(sparse["coefficients"]["values"]))
        # A sparse solver may report tiny nonzero terms that the native
        # selector deliberately removed using its coefficient threshold.
        score = coefficients[coefficients > state["config"]["coefficient_threshold"]]
    else:
        # Point-biserial correlation on standardized post-filter features.
        score = np.abs(values.T @ (y - y.mean()) / (len(y) * y.std()))
    selected = np.argsort(-score, kind="stable")[:k]
    return selected.tolist(), score[selected].tolist()


def _encode(train, test, numeric, categorical):
    """Reference coding uses the training mode. Track novel categories explicitly."""
    encoded = {name: dict(source=name, level=None) for name in numeric}
    a = {name: train[name] for name in numeric}
    b = {name: test[name] for name in numeric}
    skipped = []
    for name in categorical:
        levels = sorted(train[name].dropna().unique())
        if len(levels) < 2:
            skipped.append(dict(feature=name, status="constant_or_missing_category"))
            continue
        reference = train[name].mode().iloc[0]
        novel = test[name].notna() & ~test[name].isin(levels)
        for level in levels:
            if level == reference:
                continue
            key = f"{name}={level}"
            if key in encoded:
                raise ValueError(f"Ambiguous feature after categorical encoding: {key}")
            encoded[key] = dict(
                source=name,
                level=level,
                reference=reference,
                levels=levels,
                novel_in_evaluation=int(novel.sum()),
            )
            a[key] = train[name].eq(level).fillna(False).astype(float)
            b[key] = test[name].eq(level).fillna(False).astype(float)
    if not a:
        raise ValueError("No informative training predictors after categorical encoding.")
    return pd.DataFrame(a), pd.DataFrame(b), encoded, skipped


def _select(train, test, y, numeric, categorical, options):
    x, z, encoded, audit = _encode(train, test, numeric, categorical)
    lasso = options["method"] == "lasso"
    selector = NativeFeatureSelector(
        backend="rust",
        all_missing="drop",
        univariate=None,
        corr_threshold=options["correlation"],
        variance_threshold=options["variance"],
        lasso=lasso,
        sparse_method="l1_logistic" if lasso else None,
        alpha=options["alpha"],
    )
    fitted = selector.fit_transform(x, y)
    transformed = selector.transform(z)
    selection = selector._state["selection"]
    ranking, scores = _rank(fitted, y, selection, options["method"], options["top_k"])
    names = fitted.columns[ranking].tolist()
    ranks = {name: (i + 1, score) for i, (name, score) in enumerate(zip(names, scores))}
    preprocessing = {r["name"]: r for r in selector._state["preprocessing"]["numeric"]}
    after_variance = {selection["feature_names"][i] for i in selection["after_variance"]}
    dropped = {
        selection["feature_names"][d["removed_index"]]: d for d in selection["correlation_drops"]
    }
    for name, spec in encoded.items():
        status = "not_selected"
        row = dict(feature=name, source=spec["source"], level=spec["level"])
        if name not in preprocessing:
            status = "all_missing"
        elif name not in after_variance:
            status = "low_variance"
        elif name in dropped:
            status = "correlated"
            info = dropped[name]
            row["retained_feature"] = selection["feature_names"][info["retained_index"]]
            row["correlation"] = info["correlation"]
        elif name in ranks:
            status = "selected"
            row["rank"], row["score"] = ranks[name]
        row["status"] = status
        row["variance"] = preprocessing.get(name, {}).get("variance")
        row["novel_in_evaluation"] = spec.get("novel_in_evaluation", 0)
        audit.append(row)
    terms = []
    for name in names:
        spec = encoded[name].copy()
        spec.pop("novel_in_evaluation", None)
        terms.append({**spec, **preprocessing[name]})
    return fitted[names], transformed[names], terms, audit


def fit_comparison(train, holdout, y, numeric, categorical, options):
    """Repeatedly fit every transform and both estimators on the same training rows."""
    seed = options["seed"]
    patient = options.get("patient", "patient_id")
    split = training_folds(train[patient], y, cv=options["folds"], seed=seed)
    final = (np.arange(len(train)), None)
    predictions = []
    selections: list[dict[str, object]] = []
    for fold, (fit, check) in enumerate(chain(split, [final]), start=1):
        final_fit = check is None
        evaluation = holdout if final_fit else train.iloc[check]
        x, z, terms, audit = _select(
            train.iloc[fit], evaluation, y[fit], numeric, categorical, options
        )
        stage = "holdout" if final_fit else "oof"
        selections.extend(dict(stage=stage, fold=None if final_fit else fold, **r) for r in audit)
        inputs = dict(
            data=numeric_buffer(x, typed=True),
            evaluation=numeric_buffer(z, typed=True),
            target=model_target(y[fit], "binary")[0],
        )
        logistic, fitted = request(
            "fit_predict",
            **inputs,
            spec=_model_spec("LR", "binary", {"lambda": 1.0 / len(x), "tolerance": 1e-8}, seed),
            include_fit=final_fit,
        )
        forest, _ = request(
            "fit_predict",
            **inputs,
            spec=_model_spec("RandomForest", "binary", {"trees": 100, "min_samples_leaf": 3}, seed),
            include_fit=False,
        )
        predictions.append(
            pd.DataFrame(
                dict(
                    stage=stage,
                    fold=None if final_fit else fold,
                    Logistic=buffer_array(logistic["probabilities"])[:, 1],
                    RandomForest=buffer_array(forest["probabilities"])[:, 1],
                ),
                index=evaluation.index,
            )
        )
    # The last fit is always the full training cohort. The holdout never selects a model.
    logit = fitted["state"]
    intercept = float(logit["intercepts"][0])
    for term, beta in zip(terms, logit["coefficients"]["values"]):
        term["standardized_coefficient"] = float(beta)
        term["coefficient"] = float(beta / term["scale"])
        intercept -= term["coefficient"] * term["center"]
    model = {
        "schema": "ov-radiomics.study.logistic.v1",
        "classes": options["classes"],
        "threshold": options["threshold"],
        "intercept": intercept,
        "standardized_intercept": float(logit["intercepts"][0]),
        "terms": terms,
    }
    return pd.concat(predictions).sort_index(), pd.DataFrame(selections), model


def explain(model, data):
    """Interventional linear SHAP on log odds with a training-mean background."""
    if model["schema"] != "ov-radiomics.study.logistic.v1" or not model["terms"]:
        raise ValueError("Expected an ov-radiomics study Logistic model.")
    contributions = {}
    novel = np.zeros(len(data), dtype=bool)
    for term in model["terms"]:
        values = data[term["source"]]
        if term["level"] is None:
            values = values.astype(float).fillna(term["median"]).to_numpy()
        else:
            novel |= (values.notna() & ~values.isin(term["levels"])).to_numpy(dtype=bool)
            values = values.eq(term["level"]).fillna(False).to_numpy(dtype=float)
        contributions[term["name"]] = (values - term["center"]) * term["coefficient"]
    shap = pd.DataFrame(contributions, index=data.index)
    logits = model["standardized_intercept"] + shap.sum(axis=1)
    if not np.isfinite(shap.to_numpy()).all() or not np.isfinite(logits).all():
        raise ValueError("Model coefficients or transformed features are not finite.")
    return expit(logits), shap, novel
