"""Native binary evaluation with a lazy, explicit Python Golden reference path."""

import importlib
from typing import Optional

import numpy as np
import pandas as pd

from ._backend import resolve_backend
from ._native_common import request
from ._validation import probabilities


def _targets(y) -> np.ndarray:
    """Check before narrowing so labels such as 256 cannot wrap to zero."""
    values = np.asarray(y)
    if values.ndim != 1 or values.dtype.kind not in "biu" or np.any((values < 0) | (values > 1)):
        raise ValueError("Native binary labels must be an integer vector containing 0 and 1.")
    return np.require(values, dtype=np.uint8, requirements=["A"])


def _scores(values) -> np.ndarray:
    # The Rust snapshot handles positive, negative, and zero strides.
    return np.require(values, dtype=np.float64, requirements=["A"])


def _curve(operation, *, y, scores, **options):
    """Return NumPy curves, keeping the portable request interface available."""
    native = resolve_backend("rust")
    typed = getattr(native, operation + "_typed", None)
    if typed is None:
        return request(operation, y=y, scores=scores, **options)
    return typed(_targets(y), _scores(scores), **options)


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
    threshold: float = 0.5,
    positive_label: object = 1,
    ci_method: Optional[str] = "delong",
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    random_state: Optional[int] = 0,
    backend: str = "auto",
) -> pd.Series:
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
    bootstrap = None
    if ci_method == "bootstrap":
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
        bootstrap = int(n_bootstrap), int(random_state)
    elif ci_method not in ("delong", None):
        raise ValueError("ci_method must be delong, bootstrap, or None.")
    native = resolve_backend("rust")
    if hasattr(native, "binary_report_typed"):
        return native.binary_report_typed(
            _targets(y),
            _scores(p),
            float(threshold),
            float(confidence) if ci_method is not None else None,
            bootstrap,
        )
    inputs = dict(y=y, scores=p)
    summary = request("binary_metrics", **inputs, threshold=float(threshold))
    if ci_method is None:
        summary.update(ci_low=np.nan, ci_high=np.nan)
    else:
        if bootstrap is None:
            interval = request("delong_interval", **inputs, confidence=confidence)
        else:
            interval = request(
                "bootstrap_binary",
                **inputs,
                replicates=bootstrap[0],
                seed=bootstrap[1],
                confidence=confidence,
            )
        summary.update(ci_low=interval["low"], ci_high=interval["high"])
    return summary


def delong_test(
    y_true, score_a, score_b, positive_label: object = 1, backend: str = "auto"
) -> pd.Series:
    native = resolve_backend(backend)
    if native is None:
        return _reference().delong_test(y_true, score_a, score_b, positive_label, backend="python")
    y, a = probabilities(y_true, score_a, positive_label)
    _, b = probabilities(y_true, score_b, positive_label)
    if hasattr(native, "paired_delong_typed"):
        value = native.paired_delong_typed(_targets(y), _scores(a), _scores(b))
    else:
        value = request("delong_test", y=y, a=a, b=b)
    return pd.Series(
        {name: float(value[name]) for name in ("auc_a", "auc_b", "difference", "z", "p_value")}
    )


def decision_curve(
    y_true, scores, thresholds=None, positive_label: object = 1, backend: str = "auto"
) -> pd.DataFrame:
    native = resolve_backend(backend)
    if native is None:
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
    columns = []
    for name in names:
        y, p = probabilities(y_true, scores[name], positive_label)
        columns.append(p)
    if hasattr(native, "decision_curves_typed"):
        matrix = columns[0][None, :] if len(columns) == 1 else np.stack(columns)
        value = native.decision_curves_typed(_targets(y), _scores(matrix), _scores(thresholds))
        benefits = value["model_net_benefit"]
    else:
        benefits = []
        for p in columns:
            value = request("decision_curve", y=y, scores=p, thresholds=thresholds)
            benefits.append(value["model_net_benefit"])
    rows: list[tuple[object, float, float]] = []
    for name, series in zip(names, benefits):
        rows.extend((name, t, benefit) for t, benefit in zip(thresholds, series))
    for t, all_value, none_value in zip(thresholds, value["treat_all"], value["treat_none"]):
        rows.extend([("Treat all", t, all_value), ("Treat none", t, none_value)])
    return pd.DataFrame(rows, columns=["model", "threshold", "net_benefit"])


def hosmer_lemeshow(
    y_true, y_score, n_bins: int = 10, positive_label: object = 1, backend: str = "auto"
) -> dict:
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
    value = _curve("hosmer_lemeshow", y=y, scores=p, n_bins=int(n_bins))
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
