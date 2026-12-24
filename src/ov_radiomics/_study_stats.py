"""Observed-data summaries and complete-case inference for a binary study."""

import numpy as np
import pandas as pd

from .clinical import baseline_table, multivariable_logistic


def _adjust_bh(values):
    p = values.dropna().sort_values()
    scaled = p * len(p) / np.arange(1, len(p) + 1)
    return scaled.iloc[::-1].cummin().clip(upper=1).reindex(values.index)


def nomogram_points(model):
    """Map raw training ranges to one set of additive points on the Logistic equation."""
    terms = model["terms"]
    slopes = np.array([term["coefficient"] for term in terms])
    low = np.array([term["minimum"] for term in terms])
    high = np.array([term["maximum"] for term in terms])
    zero = np.where(slopes >= 0, low, high)
    stop = np.where(slopes >= 0, high, low)
    spans = (stop - zero) * slopes
    factor = 100 / max(spans) if max(spans) else 1.0
    baseline = model["standardized_intercept"] + np.dot(
        slopes, zero - np.array([term["center"] for term in terms])
    )
    rows = []
    for i, term in enumerate(terms):
        span = spans[i] * factor
        count = 2 if term["level"] is not None else max(2, min(6, int(span / 13) + 1))
        for value, points in zip(np.linspace(zero[i], stop[i], count), np.linspace(0, span, count)):
            rows.append(
                dict(
                    feature=term["name"],
                    value=value,
                    points=points,
                    points_per_logit=factor,
                    zero_points_logit=baseline,
                )
            )
    return pd.DataFrame(rows)


def _categorical_effect(row, rng):
    """Cramér's V and, for sparse K×2 tables, a randomization p-value at fixed margins."""
    observed = np.asarray(row["contingency"]["values"]).reshape(-1, 2)
    expected = np.asarray(row["expected_counts"]["values"]).reshape(-1, 2)
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    if len(observed) > 2 and np.min(expected) < 5:
        margin = observed.sum(axis=1)
        n0 = observed[:, 0].sum()
        extreme = 0
        # Draw in batches to bound memory for many categorical levels.
        for _ in range(20):
            a = rng.multivariate_hypergeometric(margin, n0, size=500)
            sampled = (a - expected[:, 0]) ** 2 / expected[:, 0]
            sampled += (margin - a - expected[:, 1]) ** 2 / expected[:, 1]
            extreme += (sampled.sum(axis=1) >= statistic - 1e-12).sum()
        row["p_value"] = (extreme + 1) / 10001
        row["method"] = "conditional_chi_square_mc_10000"
    return np.sqrt(statistic / observed.sum())


def _describe(group, levels):
    n = group["n"]
    if not n:
        return "—"
    if group["type"] == "categorical":
        counts = group["counts"]
        return ", ".join(
            f"{level} {counts.get(level, 0)} ({counts.get(level, 0) / n:.1%})" for level in levels
        )
    return f"{group['median']:.4g} [{group['q25']:.4g}, {group['q75']:.4g}]"


def compare_groups(data, grouping, group_names, options):
    """Report observed group distributions and one effect size per original variable."""
    frame = data.copy(deep=False)
    # Keep both reserved roles internal even when users supplied names like 'group'.
    role = "__study_group__"
    while role in data:
        role += "_"
    frame[role] = np.asarray(grouping, dtype=int)
    numeric, categories = options["features"], options["categorical"]
    native = baseline_table(
        frame,
        role,
        numeric + categories,
        continuous=numeric,
        categorical=categories,
        classes=["0", "1"],
        backend="rust",
        patient_id=options["patient"],
    )
    rng = np.random.default_rng(options["seed"])
    rows = []
    for row in native.attrs["native_report"]["rows"]:
        a, b = row["groups"]
        effect = np.nan
        if a["type"] == "continuous":
            measure = "rank_biserial"
            if a["n"] and b["n"]:
                # Rust reports U for group 0; a positive value means group 1 is higher.
                effect = 1 - 2 * float(row["statistic"]) / (a["n"] * b["n"])
        else:
            measure = "cramers_v"
            if row["expected_counts"]:
                effect = _categorical_effect(row, rng)
        levels = sorted(set(a.get("counts", [])) | set(b.get("counts", [])))
        result = dict(feature=row["feature"], type=a["type"])
        for group, label in zip((a, b), group_names):
            result[label] = _describe(group, levels)
            result[label + "_n"] = group["n"]
            result[label + "_missing"] = group["missing"]
        rows.append(
            dict(
                **result,
                test=row["method"],
                p_value=float(row["p_value"]),
                effect_type=measure,
                effect=effect,
            )
        )
    result = pd.DataFrame(rows)
    result["q_bh"] = _adjust_bh(result["p_value"])
    return result


def _logit_table(x, y, patient_ids):
    # Keep user-defined predictor names distinct from the intercept and role names.
    design = pd.DataFrame(np.asarray(x, dtype=float))
    design.columns = [f"v{i}" for i in range(x.shape[1])]
    result = multivariable_logistic(
        design.assign(y=np.asarray(y), patient_id=np.asarray(patient_ids)),
        "y",
        list(design),
        backend="rust",
        patient_id="patient_id",
    )
    return result.table


def odds_ratios(train, y, names, categorical):
    """Wald intervals for the prespecified or explicitly exploratory training model."""
    complete = train[names].dropna()
    response = pd.Series(y, index=train.index).loc[complete.index]
    terms, design = [], []
    for name in names:
        if name in categorical:
            levels = sorted(complete[name].unique())
            if len(levels) < 2:
                return _unavailable(len(train), len(complete), f"Only one level in {name}.")
            for level in levels[1:]:
                terms.append(dict(feature=name, level=level, reference=levels[0]))
                design.append(complete[name].eq(level).astype(float))
        else:
            terms.append(dict(feature=name, level=None, reference=None))
            design.append(complete[name])
    try:
        result = _logit_table(pd.concat(design, axis=1), response, complete.index)
    except ValueError as error:
        return _unavailable(len(train), len(complete), str(error))
    table = pd.concat([pd.DataFrame(terms), result.iloc[1:].reset_index(drop=True)], axis=1)
    table = table.drop(columns="term")
    return table.assign(n_used=len(complete), n_dropped=len(train) - len(complete), status="ok")


def _unavailable(n, used, reason):
    return pd.DataFrame([dict(n_used=used, n_dropped=n - used, status=reason)])


def _calibration_in_the_large(y, offset):
    """Fit one intercept at fixed slope 1. The score is monotone in the intercept."""
    observed = np.mean(y)
    if not 0.0 < observed < 1.0:
        return np.nan
    # At the lower bound all probabilities are <= prevalence, and conversely
    # for the upper bound. Probabilities were clipped before taking logits.
    target = np.log(observed) - np.log1p(-observed)
    lower, upper = target - offset.max(), target - offset.min()
    for _ in range(64):
        mid = (lower + upper) / 2
        if mid == lower or mid == upper:
            break
        if np.mean(1 / (1 + np.exp(-mid - offset))) < observed:
            lower = mid
        else:
            upper = mid
    return float((lower + upper) / 2)


def calibration(y, p, patient_ids):
    """Report both fixed-unit-slope CITL and joint logistic recalibration."""
    clipped = np.clip(p, 1e-10, 1 - 1e-10)
    logits = np.log(clipped) - np.log1p(-clipped)
    citl = _calibration_in_the_large(y, logits)
    result = dict(
        calibration_in_the_large=citl,
        citl_status="ok" if np.isfinite(citl) else "single_observed_class",
        calibration_intercept=np.nan,
        calibration_slope=np.nan,
        n_clipped=int(np.count_nonzero(clipped != p)),
    )
    try:
        table = _logit_table(logits[:, None], y, patient_ids)
    except ValueError as error:
        return dict(**result, calibration_status=str(error))
    result.update(
        calibration_intercept=float(table.coefficient.iloc[0]),
        calibration_slope=float(table.coefficient.iloc[1]),
    )
    return dict(**result, calibration_status="ok")
