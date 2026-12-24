"""Patient-level reclassification, paired uncertainty and feature-selection stability."""

from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from ._native_common import request, string_value
from ._native_selection import NativeFeatureSelector, _Vector
from ._validation import probabilities, unique_ids
from .metrics import binary_metrics, decision_curve, delong_test, hosmer_lemeshow
from .modeling import evaluate
from .split import training_folds

__all__ = [
    "compare_risk",
    "reclassification",
    "stability",
    "binary_metrics",
    "decision_curve",
    "delong_test",
    "hosmer_lemeshow",
    "evaluate",
]


def reclassification(
    y: _Vector,
    baseline: _Vector,
    candidate: _Vector,
    *,
    cutoffs: Iterable[float] = (),
    positive: object = 1,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare paired probabilities on the same patients. Empty cutoffs give continuous NRI.

    Estimates are candidate minus baseline except for Brier reduction, which
    is baseline minus candidate. Intervals are paired stratified percentiles.
    """
    truth, a = probabilities(y, baseline, positive)
    _, b = probabilities(y, candidate, positive)
    indexed = [s for s in (y, baseline, candidate) if isinstance(s, pd.Series)]
    if any(
        not series.index.is_unique or not indexed[0].index.equals(series.index)
        for series in indexed
    ):
        raise ValueError("Align all three vectors to identical, unique patient indices.")
    if (
        len(truth) != len(a)
        or len(truth) != len(b)
        or np.asarray(y).ndim != 1
        or np.bincount(truth).min() < 2
    ):
        raise ValueError("Supply at least two distinct patients per class and matching vectors.")
    if (
        type(n_bootstrap) is not int
        or n_bootstrap < 2
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Specify at least two draws and an unsigned 32-bit seed.")
    cuts = list(cutoffs)
    table = pd.DataFrame(
        request(
            "increment",
            labels=truth,
            base=a,
            candidate=b,
            config=dict(cutoffs=cuts, replicates=n_bootstrap, confidence=confidence, seed=seed),
        )
    )
    table["confidence"] = confidence
    table["n"] = len(truth)
    table["nri_type"] = "categorical" if cuts else "continuous"
    table.attrs.update(cutoffs=cuts, seed=seed, n_bootstrap=n_bootstrap, positive=str(positive))
    return table


def compare_risk(
    data: pd.DataFrame,
    baseline: str,
    candidate: str,
    *,
    patient: str = "patient_id",
    outcome: str = "outcome",
    positive: object = 1,
    cutoffs: Iterable[float] = (),
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Validate a paired holdout table and calculate gains with a stable patient order."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Provide a holdout DataFrame with distinct field names.")
    fields = [patient, outcome, baseline, candidate]
    if len(set(fields)) != 4 or not set(fields).issubset(data):
        raise ValueError("Specify four distinct fields for ID, outcome and the two model scores.")
    frame = data[fields].copy()
    frame[patient] = frame[patient].map(string_value)
    unique_ids(frame, patient)
    if frame[patient].str.strip().eq("").any():
        raise ValueError("Patient IDs must be nonempty.")
    paired = frame.set_index(patient).sort_index()
    result = reclassification(
        paired[outcome],
        paired[baseline],
        paired[candidate],
        cutoffs=cutoffs,
        positive=positive,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    result.insert(0, "candidate", candidate)
    result.insert(0, "baseline", baseline)
    return result


def stability(
    data: pd.DataFrame,
    features: Iterable[str],
    *,
    patient: str = "patient_id",
    outcome: str = "outcome",
    split: str = "split",
    train_label: object = "train",
    task: str = "binary",
    method: str = "mrmr",
    top_k: int = 8,
    repeats: int = 10,
    cv: int = 5,
    seed: int = 42,
    alpha: float = 0.01,
    correlation: Optional[float] = 0.9,
    sparse_method: Optional[str] = None,
) -> pd.DataFrame:
    """Repeat the full screening pipeline on development folds, grouped by patient.

    Returns one row per numeric feature including the fold indicators and
    selection frequency. Binary LASSO uses L1 Logistic as in study and ml.
    Use sparse_method="squared_lasso" to reproduce squared-loss binary screening.
    No downstream validation scores enter the ranking.
    """
    if method not in ("mrmr", "rfe", "lasso", "filter") or type(repeats) is not int or repeats < 1:
        raise ValueError("Choose mrmr, rfe, lasso or filter and at least one repeat.")
    if method != "lasso" and sparse_method is not None:
        raise ValueError("sparse_method only applies to LASSO stability.")
    if isinstance(features, str) or not data.columns.is_unique:
        raise ValueError("Supply distinct numerical features.")
    features = list(features)
    if (
        not features
        or len(set(features)) != len(features)
        or not set(features + [patient, outcome, split]).issubset(data)
        or set(features).intersection([patient, outcome, split])
    ):
        raise ValueError("Separate requested feature, patient, outcome and split fields.")
    membership = data[[patient, split]].apply(lambda col: col.map(string_value))
    if membership.isna().any().any() or (membership.groupby(patient)[split].nunique() != 1).any():
        raise ValueError("Complete patient IDs and unique split membership are required.")
    train = data.loc[membership[split] == string_value(train_label)].copy()
    if train.empty or train[outcome].isna().any():
        raise ValueError("A labeled training population is required.")
    if task == "binary":
        classes = sorted(train[outcome].map(string_value).unique())
        if len(classes) != 2:
            raise ValueError("Expected exactly two training classes.")
        train[outcome] = train[outcome].map(string_value).eq(classes[1]).astype(int)
    config: dict[str, Any] = dict(
        task=task,
        backend="rust",
        lasso=method == "lasso",
        sparse_method=sparse_method,
        alpha=alpha,
        univariate=None,
        corr_threshold=correlation,
        all_missing="drop",
    )
    if method in ("mrmr", "rfe"):
        config.update(ranking=method, top_k=top_k)
    flags = {}
    for repeat in range(repeats):
        for fold, (fit, _) in enumerate(
            training_folds(train[patient], train[outcome], task=task, cv=cv, seed=seed + repeat)
        ):
            part = train.iloc[fit]
            selector = NativeFeatureSelector(**config).fit(part[features], part[outcome])
            selected = set(selector.selected_features_)
            flags[f"repeat_{repeat + 1}_fold_{fold + 1}"] = [int(f in selected) for f in features]
    result = pd.DataFrame(flags, index=pd.Index(features, name="feature"))
    result.insert(0, "frequency", result.mean(axis=1))
    result = result.sort_values("frequency", ascending=False, kind="stable").reset_index()
    if method == "lasso":
        result.attrs["sparse_method"] = selector.sparse_method_
    return result
