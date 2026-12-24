"""Optional scikit-survival estimators with detached numeric tree prediction state."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from ._survival_path import _horizons, _key, _matrix
from ._survival_stats import _aligned, _outcomes, _step


def _leaf_survival(estimator, x):
    # Capture only distinct survival steps, using a representative feature
    # vector from each fitted leaf. No input row is serialized.
    nodes, positions = np.unique(estimator.tree_.apply(x), return_index=True)
    risks = estimator.predict(x[positions])
    functions = estimator.predict_survival_function(x[positions])
    leaves = {}
    for node, risk, curve in zip(nodes, risks, functions):
        changed = np.diff(curve.y, prepend=1.0) != 0.0
        leaves[node] = [float(risk), curve.x[changed].tolist(), curve.y[changed].tolist()]
    return leaves


def _tree(estimator, x, scale):
    tree = estimator.tree_
    leaves = _leaf_survival(estimator, x) if scale is None else {}
    nodes = []
    for i, left in enumerate(tree.children_left):
        if left < 0:
            if scale is None:
                nodes.append(leaves[i])
            else:
                nodes.append([float(tree.value[i, 0, 0] * scale)])
        else:
            nodes.append(
                [
                    int(tree.feature[i]),
                    float(tree.threshold[i]),
                    int(left),
                    int(tree.children_right[i]),
                ]
            )
    return nodes


def _boost_baseline(time, event, risk):
    """Breslow baseline using a log-sum-exp denominator for each risk set."""
    if not np.isfinite(risk).all():
        raise ValueError("Training produced nonfinite tree scores.")
    times, counts = np.unique(time[event], return_counts=True)
    order = np.argsort(time, kind="stable")
    totals = np.logaddexp.accumulate(risk[order][::-1])[::-1]
    increments = np.log(counts) - totals[np.searchsorted(time[order], times)]
    log_hazard = np.logaddexp.accumulate(increments)
    if not np.isfinite(log_hazard).all():
        raise ValueError("Nonfinite log cumulative hazard.")
    # Keep the v1 numeric representation wherever it can carry the curve.
    # Extreme log hazards must never silently become zero or infinity.
    limits: np.finfo[np.float64] = np.finfo(float)
    log_scale = bool(
        log_hazard.min() < np.log(limits.tiny) or log_hazard.max() >= np.log(limits.max)
    )
    hazard = log_hazard if log_scale else np.exp(log_hazard)
    return [times.tolist(), hazard.tolist()], log_scale


def _check_steps(times, values, maximum, *, survival, log_scale=False):
    if not isinstance(times, list) or not isinstance(values, list) or len(times) != len(values):
        raise ValueError("Invalid tree curve lengths.")
    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    if (
        t.ndim != 1
        or y.shape != t.shape
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
        or np.any(t < 0)
        or np.any(t > maximum)
        or np.any(np.diff(t) <= 0)
        or (not log_scale and np.any(y < 0))
    ):
        raise ValueError("Invalid event-time steps.")
    if survival:
        if np.any(np.diff(y) > 0) or np.any(y > 1):
            raise ValueError("Invalid tree survival probabilities.")
    elif not times or np.any(np.diff(y) < 0):
        raise ValueError("Invalid cumulative hazard.")


def _check_tree(nodes, width, maximum, forest):
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("A survival tree needs a root.")
    reachable = {0}
    for i, node in enumerate(nodes):
        if i not in reachable or not isinstance(node, list):
            raise ValueError("Unreachable tree node.")
        if len(node) == 4:
            j, threshold, left, right = node
            if (
                type(j) is not int
                or not 0 <= j < width
                or not np.isfinite(threshold)
                or left == right
                or any(
                    type(c) is not int or not i < c < len(nodes) or c in reachable
                    for c in (left, right)
                )
            ):
                raise ValueError("Invalid survival tree split.")
            reachable.update([left, right])
        elif len(node) == (3 if forest else 1) and np.isfinite(node[0]):
            if forest:
                _check_steps(node[1], node[2], maximum, survival=True)
        else:
            raise ValueError("Invalid survival tree leaf.")


def _apply(trees, x, horizons, forest):
    risk = np.zeros(len(x))
    probabilities = np.zeros((len(x), len(horizons)))
    for tree in trees:
        stack = [(0, np.arange(len(x)))]
        while stack:
            i, rows = stack.pop()
            node = tree[i]
            if len(node) == 4:
                j, threshold, left, right = node
                # sklearn compares a float32 input against a double threshold.
                hits = x[rows, j].astype(np.float64) <= threshold
                if hits.any():
                    stack.append((left, rows[hits]))
                if not hits.all():
                    stack.append((right, rows[~hits]))
            else:
                risk[rows] += node[0]
                if forest:
                    probabilities[rows] += _step(node[1], node[2], horizons, 1.0)
    if forest:
        risk /= len(trees)
        probabilities /= len(trees)
    return risk, probabilities


def _float32(data):
    values = _matrix(data)
    if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("Tree models require complete covariates representable in float32.")
    return values.astype(np.float32)


@dataclass
class SurvivalTreeModel:
    """Serialized numeric decision trees with per-leaf KM steps or a Cox baseline."""

    kind: str
    features: list[str]
    trees: list
    risk_cutoff: float
    max_followup: float
    baseline: list[list[float]]
    log_scale: bool = False

    def to_dict(self):
        payload = dict(
            schema="ov-radiomics.survival-trees.v1",
            kind=self.kind,
            features=list(self.features),
            trees=deepcopy(self.trees),
            risk_cutoff=self.risk_cutoff,
            max_followup=self.max_followup,
            baseline=deepcopy(self.baseline),
        )
        if self.log_scale:
            payload["schema"] = "ov-radiomics.survival-trees.v2"
            payload["log_baseline"] = payload.pop("baseline")
        return payload

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Invalid tree survival model schema.")
        log_scale = values.get("schema") == "ov-radiomics.survival-trees.v2"
        baseline_field = "log_baseline" if log_scale else "baseline"
        fields = {
            "schema",
            "kind",
            "features",
            "trees",
            "risk_cutoff",
            "max_followup",
            baseline_field,
        }
        if (
            set(values) != fields
            or (not log_scale and values["schema"] != "ov-radiomics.survival-trees.v1")
            or (log_scale and values["kind"] != "boosting")
        ):
            raise ValueError("Invalid tree survival model schema.")
        data = deepcopy(values)
        del data["schema"]
        if log_scale:
            data["baseline"] = data.pop("log_baseline")
        model = cls(**data, log_scale=log_scale)
        if (
            model.kind not in ("rsf", "boosting")
            or not isinstance(model.features, list)
            or not model.features
            or not all(isinstance(c, str) and c.strip() for c in model.features)
            or len(set(model.features)) != len(model.features)
            or not isinstance(model.trees, list)
            or not model.trees
            or not np.isfinite(model.risk_cutoff)
            or not 0 <= model.max_followup < np.inf
        ):
            raise ValueError("Invalid tree feature names, follow-up or model details.")
        for tree in model.trees:
            _check_tree(tree, len(model.features), model.max_followup, model.kind == "rsf")
        if model.kind == "boosting":
            if not isinstance(model.baseline, list) or len(model.baseline) != 2:
                raise ValueError("A boosted model requires a cumulative baseline hazard.")
            knots, values = model.baseline
            _check_steps(knots, values, model.max_followup, survival=False, log_scale=log_scale)
        elif model.baseline != []:
            raise ValueError("Forest probabilities must use the fitted leaf curves.")
        return model

    def predict(self, data: pd.DataFrame, horizons: Iterable[float]) -> pd.DataFrame:
        if not set(self.features) <= set(data) or data.columns.has_duplicates:
            raise ValueError("Supply each fitted tree predictor once.")
        times = _horizons(horizons)
        x = _float32(data[self.features])
        risk, probs = _apply(self.trees, x, times, self.kind == "rsf")
        if not np.isfinite(risk).all():
            raise ValueError("Nonfinite tree risk score.")
        if self.kind == "boosting":
            knots, values = self.baseline
            if self.log_scale:
                log_hazard = _step(knots, values, times, -np.inf)
            else:
                with np.errstate(divide="ignore"):
                    log_hazard = np.log(_step(knots, values, times, 0.0))
            probs = np.exp(-np.exp(np.minimum(risk[:, None] + log_hazard, 7.0)))
        probs[:, np.asarray(times) > self.max_followup] = np.nan
        frame = pd.DataFrame(
            dict(risk_score=risk, risk_group=np.where(risk >= self.risk_cutoff, "High", "Low")),
            index=data.index,
        )
        frame[["survival_" + _key(t) for t in times]] = probs
        return frame


def fit_survival_tree(
    data, time, event, *, model="rsf", seed=42, trees=100, max_depth=4, min_samples_leaf=5
):
    """Fit a random survival forest or Cox gradient boosting with optional scikit-survival."""
    try:
        from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
        from sksurv.util import Surv
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[survival-ml] for rsf and boosting.") from exc
    _aligned(data, time, event)
    time, event = _outcomes(time, event)
    x = _float32(data)
    if len(x) != len(time) or not event.any():
        raise ValueError("Require aligned training outcomes and observed failures.")
    options = dict(
        n_estimators=trees,
        random_state=seed,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    if model == "rsf":
        estimator = RandomSurvivalForest(**options, max_features="sqrt", n_jobs=1)
    elif model == "boosting":
        estimator = GradientBoostingSurvivalAnalysis(**options, loss="coxph", learning_rate=0.05)
    else:
        raise ValueError("Choose 'rsf' or 'boosting'.")
    estimator.fit(x, Surv.from_arrays(event, time))
    risk = estimator.predict(x)
    if model == "rsf":
        fitted = [_tree(tree, x, None) for tree in estimator.estimators_]
        baseline = []
        log_scale = False
    else:
        fitted = [_tree(tree, x, estimator.learning_rate) for tree in estimator.estimators_[:, 0]]
        baseline, log_scale = _boost_baseline(time, event, risk)
    saved = SurvivalTreeModel(
        model, list(data), fitted, float(np.median(risk)), float(time.max()), baseline, log_scale
    )
    # An unsupported version of the optional backend must fail closed on conversion.
    check = np.unique(np.quantile(time, [0.25, 0.5, 0.75, 1.0]))
    check = check[check > 0]
    if not len(check):
        raise ValueError("Tree fitting needs positive follow-up.")
    result = saved.predict(data, check)
    curves = estimator.predict_survival_function(x)
    expected = np.stack([_step(c.x, c.y, check, 1.0) for c in curves])
    if not (
        np.allclose(result.risk_score, risk, rtol=1e-10, atol=1e-12)
        and np.allclose(result.iloc[:, 2:], expected, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("This scikit-survival fit cannot be reproduced by the numeric tree model.")
    return saved
