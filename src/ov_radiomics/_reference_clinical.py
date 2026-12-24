"""Independent SciPy / statsmodels engines behind the shared clinical API."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from ._native_common import string_value


def _column(series, categorical):
    if categorical:
        return pd.Series([string_value(x) for x in series], dtype=object)
    if pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError("Clinical measurements must be real.")
    try:
        values = series.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Clinical measurements must be numeric. Declare categorical columns."
        ) from exc
    if np.isinf(values).any():
        raise ValueError("Clinical measurements cannot contain infinities.")
    return pd.Series(values)


def _continuous(values, method):
    if method == "auto":
        method = "mann_whitney" if len(values) == 2 else "kruskal_wallis"
    if method == "mann_whitney":
        return method, stats.mannwhitneyu(*values, alternative="two-sided").pvalue
    if method == "kruskal_wallis":
        if np.unique(np.concatenate(values)).size == 1:
            return "constant_or_absent_class", np.nan
        return method, stats.kruskal(*values).pvalue
    if min(map(len, values)) < 2:
        return "insufficient_observations", np.nan
    return method, stats.ttest_ind(*values, equal_var=method == "student_t").pvalue


def _categorical(values, method):
    counts = pd.concat([s.value_counts() for s in values], axis=1).fillna(0).to_numpy(dtype=int)
    if method == "fisher" and counts.shape != (2, 2):
        raise ValueError("Fisher exact test is available for 2x2 tables only.")
    if counts.shape[0] < 2:
        return "constant_or_absent_class", np.nan
    _, p, _, expected = stats.chi2_contingency(counts, correction=False)
    if method == "fisher" or (method == "auto" and counts.shape == (2, 2) and (expected < 5).any()):
        return "fisher_2x2", stats.fisher_exact(counts)[1]
    return "chi_square_no_yates", p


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
    """Use observed values separately by feature under the public role contract."""
    labels = np.asarray(labels)
    cohorts = np.asarray(cohorts if cohorts is not None else ["all"] * len(labels))
    columns = {feature: _column(data[feature], feature in categorical) for feature in features}
    rows = []
    for cohort in sorted(set(cohorts)):
        groups = [(cohorts == cohort) & (labels == i) for i in range(len(classes))]
        for feature in features:
            category = feature in categorical
            row = dict(
                cohort=cohort,
                feature=feature,
                type="categorical" if category else "continuous",
                p_value=np.nan,
                test="insufficient_observations",
            )
            values = []
            for name, group in zip(classes, groups):
                observed = columns[feature][group].dropna()
                values.append(observed)
                prefix = f"class_{name}_"
                row[prefix + "n"] = len(observed)
                row[prefix + "missing"] = int(group.sum() - len(observed))
                if category:
                    row[prefix + "counts"] = observed.value_counts().to_dict()
                    row[prefix + "proportions"] = observed.value_counts(normalize=True).to_dict()
                else:
                    row[prefix + "mean"] = observed.mean()
                    row[prefix + "sd"] = observed.std()
                    row[prefix + "median"] = observed.median()
                    row[prefix + "q1"] = observed.quantile(0.25)
                    row[prefix + "q3"] = observed.quantile(0.75)
            if all(len(s) for s in values):
                if category:
                    row["test"], row["p_value"] = _categorical(values, categorical_test)
                else:
                    row["test"], row["p_value"] = _continuous(values, continuous_test)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs.update(analysis_unit=analysis_unit, n_input=len(data))
    return table


@dataclass
class LogisticAnalysis:
    table: pd.DataFrame
    model: object
    n_used: int
    n_dropped: int
    reference: dict
    analysis_unit: str = "patient"


def multivariable_logistic(
    data, features, categorical, reference, y, confidence, analysis_unit, tolerance, max_iterations
):
    """Fit complete cases in the same term order as the native clinical solver."""
    columns = pd.DataFrame({f: _column(data[f], f in categorical) for f in features})
    response = pd.Series(y, dtype=float)
    valid = response.notna() & columns.notna().all(axis=1)
    complete = columns[valid]
    if response[valid].nunique() != 2:
        raise ValueError("Clinical inference requires both outcomes among complete cases.")
    design = {"const": np.ones(len(complete))}
    used_reference = {}
    for f in features:
        if f not in categorical:
            if f in design:
                raise ValueError("Duplicate clinical term.")
            design[f] = complete[f].to_numpy(dtype=float)
            continue
        levels = sorted(complete[f].unique())
        if len(levels) < 2:
            raise ValueError(f"Complete-case categorical feature '{f}' has no comparison level.")
        base = reference.get(f, levels[0])
        if base not in levels:
            raise ValueError(f"Reference {base} absent from {f}.")
        used_reference[f] = base
        for value in levels:
            if value == base:
                continue
            term = f"{f}_{value}"
            if term in design:
                raise ValueError("Duplicate clinical term.")
            design[term] = complete[f].eq(value).to_numpy(dtype=float)
    x = pd.DataFrame(design, index=complete.index)
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError("Insufficient complete cases or rank-deficient design matrix.")
    try:
        fitted = sm.Logit(response[valid], x).fit(disp=False, maxiter=max_iterations, tol=tolerance)
    except (np.linalg.LinAlgError, PerfectSeparationError) as exc:
        raise ValueError("Logistic inference failed. Check separation or rank deficiency.") from exc
    if not fitted.mle_retvals["converged"] or not np.isfinite(fitted.params).all():
        raise ValueError("Logistic inference did not converge.")
    ci = fitted.conf_int(alpha=1 - confidence)
    table = pd.DataFrame(
        dict(
            term=x.columns,
            coefficient=fitted.params.to_numpy(),
            standard_error=fitted.bse.to_numpy(),
            z=fitted.tvalues.to_numpy(),
            p_value=fitted.pvalues.to_numpy(),
            odds_ratio=np.exp(fitted.params.to_numpy()),
            ci_low=np.exp(ci.iloc[:, 0].to_numpy()),
            ci_high=np.exp(ci.iloc[:, 1].to_numpy()),
        )
    )
    n_used = len(complete)
    table.attrs.update(analysis_unit=analysis_unit, n_used=n_used, n_dropped=len(data) - n_used)
    return LogisticAnalysis(
        table, fitted, n_used, len(data) - n_used, used_reference, analysis_unit
    )
