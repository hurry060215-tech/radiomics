"""Observed-data clinical views; inference and summaries run in Rust."""

from copy import deepcopy
from dataclasses import dataclass

import pandas as pd

from ._native_common import numeric_buffer, request, tabular


@dataclass
class NativeLogisticAnalysis:
    table: pd.DataFrame
    model: dict
    n_used: int
    n_dropped: int
    reference: dict
    analysis_unit: str


def multivariable_logistic(
    data, features, categorical, reference, y, confidence, analysis_unit, tolerance, max_iterations
):
    fitted = request(
        "clinical_logistic",
        data=tabular(data, features, categorical, typed=True),
        target=y,
        features=features,
        reference=reference,
        config=dict(
            confidence=confidence,
            tolerance=tolerance,
            max_iterations=max_iterations,
            rank_tolerance=1e-12,
        ),
    )
    table = pd.DataFrame(
        dict(
            term=fitted["terms"],
            coefficient=fitted["coefficient"],
            standard_error=fitted["standard_error"],
            z=fitted["z"],
            p_value=fitted["p_values"],
            odds_ratio=[float(v) for v in fitted["odds_ratio"]],
            ci_low=[float(v) for v in fitted["odds_ratio_ci_lower"]],
            ci_high=[float(v) for v in fitted["odds_ratio_ci_upper"]],
        )
    )
    fitted["analysis_unit"] = analysis_unit
    table.attrs.update(
        analysis_unit=analysis_unit, n_used=fitted["n_used"], n_dropped=fitted["n_dropped"]
    )
    return NativeLogisticAnalysis(
        table,
        fitted,
        fitted["n_used"],
        fitted["n_dropped"],
        deepcopy(fitted["reference_categories"]),
        analysis_unit,
    )


def baseline_table(
    data,
    features,
    categorical,
    classes,
    labels,
    cohorts,
    continuous_test,
    categorical_test,
    analysis_unit,
):
    fitted = request(
        "baseline",
        data=tabular(data, features, categorical, typed=True),
        classes=classes,
        labels=labels,
        features=features,
        cohorts=cohorts,
        config=dict(continuous_test=continuous_test, categorical_test=categorical_test),
    )
    rows = []
    for native in fitted["rows"]:
        row = dict(
            cohort=native["cohort"],
            feature=native["feature"],
            type="categorical" if native["feature"] in categorical else "continuous",
            p_value=float(native["p_value"]),
            test=native["method"],
        )
        for group in native["groups"]:
            prefix = "class_" + group["class_label"] + "_"
            for key, value in group.items():
                if key in ("type", "class_index", "class_label"):
                    continue
                key = {"sd_ddof1": "sd", "q25": "q1", "q75": "q3"}.get(key, key)
                row[prefix + key] = (
                    float(value)
                    if isinstance(value, str) and value in ("NaN", "Inf", "-Inf")
                    else value
                )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs.update(analysis_unit=analysis_unit, n_input=fitted["n_input"], native_report=fitted)
    return table


def icc(data, *, kind, confidence=0.95):
    """Complete balanced subject×reader matrix, explicit ICC(2,1) or ICC(3,1)."""
    return request("icc", data=numeric_buffer(data, typed=True), kind=kind, confidence=confidence)
