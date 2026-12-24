"""Patient identity, clinical feature roles and outcomes shared by both engines."""

from importlib import import_module

import numpy as np
import pandas as pd

from ._backend import resolve_backend
from ._native_common import string_value


def _implementation(backend):
    if backend == "python":
        try:
            return import_module("._reference_clinical", __package__)
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Install ov-radiomics[reference] for Python clinical analysis."
            ) from exc
    resolve_backend(backend)
    return import_module("._native_clinical", __package__)


def _fields(data, target, features, categorical, analysis_unit, patient_id, id_col, split=None):
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("Supply nonempty clinical data with distinct column names.")
    if analysis_unit not in ("patient", "sample"):
        raise ValueError("analysis_unit must be patient or sample.")
    column = (
        patient_id if patient_id is not None else ("patient_id" if "patient_id" in data else id_col)
    )
    if column not in data or data[column].isna().any():
        raise ValueError(
            "Clinical analysis requires complete patient identities; specify patient_id or id_col."
        )
    normalized = data[column].map(string_value)
    if any(not v or v != v.strip() for v in normalized):
        raise ValueError("Clinical analysis requires nonempty patient IDs without padding.")
    if analysis_unit == "patient" and normalized.duplicated().any():
        raise ValueError(
            "Repeated patients require prior patient-level aggregation; choose analysis_unit=sample"
            " explicitly only for a row-level descriptive/inference analysis."
        )
    if isinstance(features, str) or isinstance(categorical, str):
        raise ValueError("Declare feature names as sequences.")
    features = list(features)
    categorical = [] if categorical is None else list(categorical)
    identities = {column, id_col, "patient_id", "slide_id", "tile_id", "lesion_id"}
    if target in identities or target == split or split in identities:
        raise ValueError("Keep clinical outcome, identifier and split roles distinct.")
    if (
        not features
        or len(set(features)) != len(features)
        or any(not isinstance(f, str) or not f.strip() for f in features)
        or not set([target, *features]).issubset(data)
        or (split is not None and split not in data)
        or set(features) & (identities | {target, split})
    ):
        raise ValueError("Select unique features separately from ID, outcome and cohort columns.")
    if len(set(categorical)) != len(categorical) or not set(categorical) <= set(features):
        raise ValueError("Categorical columns must be distinct selected features.")
    return features, categorical


def baseline_table(
    data,
    target,
    features,
    continuous=None,
    categorical=None,
    split=None,
    continuous_test="auto",
    categorical_test="auto",
    *,
    backend="rust",
    analysis_unit="patient",
    patient_id=None,
    id_col="ID",
    classes=None,
    positive_label=None,
):
    """Summarize observed values by outcome, separately in each named cohort.

    The default requires one identified patient per row. Supply analysis_unit="sample"
    only for row-level comparisons. Missing outcomes are rejected. Unspecified
    continuous columns are inferred as the complement of categorical columns.
    """
    features, categories = _fields(
        data, target, features, categorical, analysis_unit, patient_id, id_col, split
    )
    if continuous is not None:
        if isinstance(continuous, str):
            raise ValueError("Declare continuous feature names as a sequence.")
        continuous = list(continuous)
        if categorical is None:
            categories = [f for f in features if f not in continuous]
        if (
            len(set(continuous)) != len(continuous)
            or set(continuous) & set(categories)
            or set(continuous) | set(categories) != set(features)
        ):
            raise ValueError(
                "Continuous and categorical names must partition the selected features."
            )
    observed = [string_value(v) for v in data[target]]
    if any(not v or not v.strip() for v in observed):
        raise ValueError("Baseline analysis requires nonmissing outcome classes.")
    if isinstance(classes, str):
        raise ValueError("Declare an ordered sequence of class names.")
    levels = sorted(set(observed)) if classes is None else [string_value(v) for v in classes]
    if positive_label is not None:
        positive = string_value(positive_label)
        if (
            len(levels) != 2
            or positive not in levels
            or (classes is not None and levels[1] != positive)
        ):
            raise ValueError("positive_label must be the second binary class.")
        levels = [v for v in levels if v != positive] + [positive]
    if (
        len(levels) < 2
        or len(set(levels)) != len(levels)
        or any(not s or not s.strip() for s in levels)
        or not set(observed) <= set(levels)
    ):
        raise ValueError("Declare distinct baseline classes covering all observed outcomes.")
    mapping = {c: i for i, c in enumerate(levels)}
    labels = [mapping[v] for v in observed]
    cohorts = None if split is None else [string_value(v) for v in data[split]]
    if cohorts is not None and any(not c or not c.strip() for c in cohorts):
        raise ValueError("Baseline analysis requires complete cohort labels.")
    test = {"mannwhitney": "mann_whitney", "t": "student_t", "kruskal": "kruskal_wallis"}.get(
        continuous_test, continuous_test
    )
    cat_test = {"chi2": "chi_square"}.get(categorical_test, categorical_test)
    if test not in ("auto", "mann_whitney", "student_t", "welch", "kruskal_wallis"):
        raise ValueError("Unknown continuous baseline test.")
    if test not in ("auto", "kruskal_wallis") and len(levels) != 2:
        raise ValueError("The requested continuous test requires exactly two classes.")
    if cat_test == "fisher" and len(levels) != 2:
        raise ValueError("Fisher exact test is available for 2x2 tables only.")
    if cat_test not in ("auto", "fisher", "chi_square"):
        raise ValueError("Unknown categorical baseline test.")
    return _implementation(backend).baseline_table(
        data, features, categories, levels, labels, cohorts, test, cat_test, analysis_unit
    )


def multivariable_logistic(
    data,
    target,
    features,
    categorical=None,
    reference=None,
    confidence=0.95,
    *,
    positive_label=1,
    analysis_unit="patient",
    patient_id=None,
    id_col="ID",
    tolerance=1e-12,
    max_iterations=200,
    backend="rust",
):
    """Fit unpenalized complete-case Logit with explicit class and reference levels.

    Both engines validate identities before excluding incomplete records. The
    numeric table contains coefficients, standard errors, z, two-sided P values,
    odds ratios and Wald limits. The engine-specific fitted object varies.
    """
    features, categorical = _fields(
        data, target, features, categorical, analysis_unit, patient_id, id_col
    )
    reference = {str(k): string_value(v) for k, v in (reference or {}).items()}
    if not set(reference) <= set(categorical) or any(v is None for v in reference.values()):
        raise ValueError("Reference categories must refer to selected categorical features.")
    if (
        not 0 < confidence < 1
        or not 0 < tolerance < np.inf
        or isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 1
    ):
        raise ValueError("Invalid clinical confidence, tolerance or iteration limit.")
    observed = [string_value(v) for v in data[target]]
    classes = {v for v in observed if v is not None}
    positive = string_value(positive_label)
    if len(classes) != 2 or positive not in classes or any(not c.strip() for c in classes):
        raise ValueError(
            "Clinical Logistic requires exactly two observed classes and explicit positive_label."
        )
    y = [None if v is None else int(v == positive) for v in observed]
    return _implementation(backend).multivariable_logistic(
        data,
        features,
        categorical,
        reference,
        y,
        confidence,
        analysis_unit,
        tolerance,
        int(max_iterations),
    )


def univariate_logistic(
    data,
    target,
    features,
    categorical=None,
    reference=None,
    confidence=0.95,
    *,
    positive_label=1,
    analysis_unit="patient",
    patient_id=None,
    id_col="ID",
    tolerance=1e-12,
    max_iterations=200,
    backend="rust",
):
    """Fit one clinical model per feature, preserving each complete-case count."""
    features, categorical = _fields(
        data, target, features, categorical, analysis_unit, patient_id, id_col
    )
    if not set(reference or {}) <= set(categorical):
        raise ValueError("Reference categories must refer to selected categorical features.")
    rows = []
    for feature in features:
        result = multivariable_logistic(
            data,
            target,
            [feature],
            categorical=[feature] if feature in categorical else [],
            reference={feature: reference[feature]} if reference and feature in reference else None,
            confidence=confidence,
            positive_label=positive_label,
            analysis_unit=analysis_unit,
            patient_id=patient_id,
            id_col=id_col,
            tolerance=tolerance,
            max_iterations=max_iterations,
            backend=backend,
        )
        table = result.table.loc[result.table.term != "const"].copy()
        table["feature"], table["n_used"], table["n_dropped"] = (
            feature,
            result.n_used,
            result.n_dropped,
        )
        rows.append(table)
    combined = pd.concat(rows, ignore_index=True)
    combined.attrs = {"analysis_unit": analysis_unit}
    return combined


def icc(*args, backend="rust", **kwargs):
    if backend == "python":
        raise ValueError(
            "ICC is a typed native API; its independent Python reference is an acceptance fixture."
        )
    return _implementation(backend).icc(*args, **kwargs)


def __getattr__(name):
    if name == "LogisticAnalysis":
        return getattr(_implementation("python"), name)
    raise AttributeError(name)
