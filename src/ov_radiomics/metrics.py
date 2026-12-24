"""Native binary evaluation with a lazy, explicit Python Golden reference path."""

import importlib

import numpy as np
import pandas as pd

from ._backend import resolve_backend
from ._native_common import request
from ._validation import probabilities


def _reference():
    try:
        return importlib.import_module("ov_radiomics._reference_metrics")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Install ov-radiomics[reference] for the explicit Python reference backend."
        ) from exc


def roc_auc_score(*args, **kwargs):
    # Kept as a lazy compatibility symbol; native calculations never call it.
    return _reference().roc_auc_score(*args, **kwargs)


def binary_metrics(
    y_true,
    y_score,
    threshold=0.5,
    positive_label=1,
    ci_method="delong",
    confidence=0.95,
    n_bootstrap=2000,
    random_state=0,
    backend="auto",
):
    if resolve_backend(backend) is None:
        return _reference().binary_metrics(
            y_true,
            y_score,
            threshold,
            positive_label,
            ci_method,
            confidence,
            n_bootstrap,
            random_state,
            backend="python",
        )
    y, p = probabilities(y_true, y_score, positive_label)
    summary = _native_binary_report(
        y, p, threshold, ci_method, confidence, n_bootstrap, random_state
    )
    output = {
        name: summary[name] for name in ("n", "positive_n", "accuracy", "auc", "ci_low", "ci_high")
    }
    for name in (
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "precision",
        "recall",
        "f1",
        "brier",
        "threshold",
    ):
        output[name] = float(summary[name])
    return pd.Series(output)


def _native_binary_report(y, p, threshold, ci_method, confidence, n_bootstrap, random_state):
    """Shared native report/CI boundary; legacy Series is a display projection."""
    if not 0 <= threshold <= 1 or not 0 < confidence < 1:
        raise ValueError("Invalid threshold or confidence.")
    inputs = dict(y=y.tolist(), scores=p.tolist())
    summary = request("binary_metrics", **inputs, threshold=float(threshold))
    if ci_method == "delong":
        interval = request("delong_interval", **inputs, confidence=confidence)
        low, high = interval["low"], interval["high"]
    elif ci_method == "bootstrap":
        if (
            not isinstance(n_bootstrap, (int, np.integer))
            or isinstance(n_bootstrap, (bool, np.bool_))
            or n_bootstrap < 2
        ):
            raise ValueError(
                "n_bootstrap must be an integer at least 2; fractional replication counts are not"
                " truncated."
            )
        if (
            random_state is None
            or not isinstance(random_state, (int, np.integer))
            or not 0 <= int(random_state) <= 2**32 - 1
        ):
            raise ValueError("Native legacy bootstrap requires an explicit uint32 random_state.")
        interval = request(
            "bootstrap_binary",
            **inputs,
            replicates=int(n_bootstrap),
            seed=int(random_state),
            confidence=confidence,
        )
        low, high = interval["low"], interval["high"]
    elif ci_method is None:
        low, high = np.nan, np.nan
    else:
        raise ValueError("ci_method must be delong, bootstrap, or None.")
    summary.update(ci_low=low, ci_high=high)
    return summary


def delong_test(y_true, score_a, score_b, positive_label=1, backend="auto"):
    if resolve_backend(backend) is None:
        return _reference().delong_test(y_true, score_a, score_b, positive_label, backend="python")
    y, a = probabilities(y_true, score_a, positive_label)
    _, b = probabilities(y_true, score_b, positive_label)
    value = request("delong_test", y=y.tolist(), a=a.tolist(), b=b.tolist())
    return pd.Series(
        {name: float(value[name]) for name in ("auc_a", "auc_b", "difference", "z", "p_value")}
    )


def decision_curve(y_true, scores, thresholds=None, positive_label=1, backend="auto"):
    if resolve_backend(backend) is None:
        return _reference().decision_curve(
            y_true, scores, thresholds, positive_label, backend="python"
        )
    if not isinstance(scores, (dict, pd.DataFrame)):
        scores = {"Model": scores}
    thresholds = np.asarray(np.linspace(0.01, 0.99, 99) if thresholds is None else thresholds)
    if (
        thresholds.ndim != 1
        or not np.isfinite(thresholds).all()
        or ((thresholds <= 0) | (thresholds >= 1)).any()
    ):
        raise ValueError("DCA thresholds must lie strictly between 0 and 1.")
    names = list(scores)
    if not names or set(names) & {"Treat all", "Treat none"}:
        raise ValueError("Supply models with non-reserved names.")
    rows = []
    for name in names:
        y, p = probabilities(y_true, scores[name], positive_label)
        value = request(
            "decision_curve", y=y.tolist(), scores=p.tolist(), thresholds=thresholds.tolist()
        )
        rows.extend(
            (name, t, benefit) for t, benefit in zip(thresholds, value["model_net_benefit"])
        )
    for t, all_value, none_value in zip(thresholds, value["treat_all"], value["treat_none"]):
        rows.extend([("Treat all", t, all_value), ("Treat none", t, none_value)])
    return pd.DataFrame(rows, columns=["model", "threshold", "net_benefit"])


def hosmer_lemeshow(y_true, y_score, n_bins=10, positive_label=1, backend="auto"):
    if resolve_backend(backend) is None:
        return _reference().hosmer_lemeshow(
            y_true, y_score, n_bins, positive_label, backend="python"
        )
    y, p = probabilities(y_true, y_score, positive_label)
    if (
        not isinstance(n_bins, (int, np.integer))
        or isinstance(n_bins, (bool, np.bool_))
        or n_bins < 3
    ):
        raise ValueError(
            "At least three integer requested bins are required; fractional counts are not"
            " truncated."
        )
    value = request("hosmer_lemeshow", y=y.tolist(), scores=p.tolist(), n_bins=int(n_bins))
    # Rust owns quantile edges and every numerical bin assignment. pandas only
    # formats the legacy categorical interval labels for display compatibility.
    edges = np.asarray(value["quantile_edges"], dtype=float)
    labels = pd.cut(
        np.empty(0, dtype=float), edges, precision=3, right=True, include_lowest=True
    ).categories
    # The compact membership indexes point into table. Keep the original
    # interval categories for display, including gaps with no observations.
    observed = np.searchsorted(edges, [row["lower"] for row in value["table"]])
    index = pd.CategoricalIndex(
        pd.Categorical(labels.take(observed), categories=labels, ordered=True), name="bin"
    )
    table = pd.DataFrame(
        {
            "n": [row["n"] for row in value["table"]],
            "observed": np.asarray([int(row["observed"]) for row in value["table"]], dtype=y.dtype),
            "expected": [row["expected"] for row in value["table"]],
        },
        index=index,
    )
    return dict(statistic=value["statistic"], df=value["df"], p_value=value["p_value"], table=table)
