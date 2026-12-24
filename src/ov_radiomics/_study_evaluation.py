"""Common patient-level evaluation of cross-fitted and held-out predictions."""

import numpy as np
import pandas as pd

from ._native_common import request
from ._study_stats import calibration
from .metrics import _curve, binary_metrics, decision_curve, delong_test

MODELS = ("Logistic", "RandomForest")


def _summary(y, p, threshold, interval):
    actual = y == 1
    high = p >= threshold
    tp = int(np.sum(high & actual))
    tn = int(np.sum(~high & ~actual))
    counts = dict(
        n=len(y),
        positive_n=int(actual.sum()),
        threshold=threshold,
        tp=tp,
        fp=int(high.sum()) - tp,
        tn=tn,
        fn=int(actual.sum()) - tp,
    )
    if not actual.any() or actual.all():
        return dict(
            **counts,
            status="single_class",
            auc=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            accuracy=(tp + tn) / len(y),
            brier=float(np.mean((y - p) ** 2)),
            sensitivity=tp / len(y) if actual.all() else np.nan,
            specificity=tn / len(y) if not actual.any() else np.nan,
        )
    can_estimate = np.bincount(y).min() >= 2
    result = binary_metrics(
        y,
        p,
        threshold=threshold,
        ci_method="delong" if can_estimate and interval else None,
        backend="rust",
    ).to_dict()
    result.update(counts)
    result["status"] = "ok" if can_estimate else "too_few_for_delong"
    return result


def _auc_variance(y, p):
    """DeLong variance of one AUC, including a half-credit for every tie."""
    a = np.sort(p[y == 1])
    b = np.sort(p[y == 0])
    if min(len(a), len(b)) < 2:
        return np.nan

    def placements(subjects, others):
        lo = np.searchsorted(others, subjects, side="left")
        hi = np.searchsorted(others, subjects, side="right")
        return (lo + hi) / (2 * len(others))

    return np.var(placements(a, b), ddof=1) / len(a) + np.var(placements(b, a), ddof=1) / len(b)


def _heterogeneity(sites, metric):
    """Fixed-effect inverse-variance Cochran Q across disjoint validation centers."""
    valid = sites.loc[sites[metric + "_variance"].gt(0) & sites[metric].notna()]
    result = dict(
        metric=metric,
        n_centers=len(sites),
        n_used=len(valid),
        pooled=np.nan,
        q=np.nan,
        df=np.nan,
        p_value=np.nan,
        i_squared_pct=np.nan,
    )
    if len(valid) < 2:
        return dict(**result, status="too_few_positive_variances")
    weights = 1 / valid[metric + "_variance"].to_numpy()
    values = valid[metric].to_numpy()
    pooled = np.average(values, weights=weights)
    q: float = np.sum(weights * (values - pooled) ** 2)
    df = len(valid) - 1
    result.update(
        pooled=pooled,
        q=q,
        df=df,
        p_value=request("chi_square_sf", x=float(q), df=float(df)),
        i_squared_pct=100 * max(0, 1 - df / q) if q > 0 else 0,
    )
    return dict(**result, status="ok")


def _by_center(holdout, threshold, train_centers):
    centers, heterogeneity, sensitivity = [], [], []
    y = holdout.outcome.to_numpy(dtype=int)
    for name in MODELS:
        p = holdout[name].to_numpy()
        overall = _summary(y, p, threshold, False)
        rows = []
        for site in sorted(holdout.center.unique()):
            mask = holdout.center.eq(site).to_numpy(dtype=bool)
            a, b = y[mask], p[mask]
            rows.append(
                dict(
                    center=site,
                    model=name,
                    seen_in_training=site in train_centers,
                    **_summary(a, b, threshold, True),
                    **calibration(a, b, holdout.loc[mask, "patient_id"]),
                    auc_variance=_auc_variance(a, b),
                    brier_variance=np.var((a - b) ** 2, ddof=1) / len(a) if len(a) > 1 else np.nan,
                )
            )
            if not mask.all():
                reduced = _summary(y[~mask], p[~mask], threshold, False)
                sensitivity.append(
                    dict(
                        excluded_center=site,
                        model=name,
                        **reduced,
                        delta_auc=reduced["auc"] - overall["auc"],
                        delta_brier=reduced["brier"] - overall["brier"],
                    )
                )
        centers.extend(rows)
        for metric in ("auc", "brier"):
            heterogeneity.append(dict(model=name, **_heterogeneity(pd.DataFrame(rows), metric)))
    results = dict(centers=pd.DataFrame(centers), heterogeneity=pd.DataFrame(heterogeneity))
    if sensitivity:
        results["sensitivity"] = pd.DataFrame(sensitivity)
    return results


def _clinical_utility(y, scores, threshold):
    thresholds = np.unique(np.r_[np.arange(1, 100) / 100, threshold])
    thresholds = thresholds[(thresholds > 0) & (thresholds < 1)]
    impact = []
    for name, p in scores.items():
        for t in thresholds:
            high = p >= t
            tp = int(np.count_nonzero(high & (y == 1)))
            impact.append(
                dict(
                    model=name,
                    threshold=t,
                    n=len(y),
                    predicted_high=int(high.sum()),
                    true_high=tp,
                    false_high=int(high.sum()) - tp,
                    predicted_per_1000=1000 * high.mean(),
                    true_per_1000=1000 * tp / len(y),
                )
            )
    impact = pd.DataFrame(impact)
    if np.unique(y).size == 2:
        curves = decision_curve(y, scores, thresholds=thresholds, backend="rust")
    else:
        # The native binary boundary requires both classes. Count-based net benefit
        # remains defined even with no events, as does the clinical impact curve.
        curves = impact[["model", "threshold"]].copy()
        odds = impact.threshold / (1 - impact.threshold)
        curves["net_benefit"] = (impact.true_high - impact.false_high * odds) / len(y)
        treat_all = y.mean() - (1 - y.mean()) * thresholds / (1 - thresholds)
        curves = pd.concat(
            [
                curves,
                pd.DataFrame(dict(model="Treat all", threshold=thresholds, net_benefit=treat_all)),
                pd.DataFrame(dict(model="Treat none", threshold=thresholds, net_benefit=0.0)),
            ],
            ignore_index=True,
        )
    return dict(clinical_impact=impact, dca=curves)


def _calibration_bins(y, scores):
    rows = []
    for name, p in scores.items():
        if np.unique(y).size == 1:
            rows.append(dict(model=name, bin=1, n=len(y), predicted=p.mean(), observed=y[0]))
            continue
        curve = _curve(
            "calibration_curve",
            y=y,
            scores=p,
            n_bins=min(10, len(y)),
            strategy="quantile",
        )
        for group, expected, observed in zip(
            curve["nonempty_bins"], curve["mean_predicted"], curve["fraction_positive"]
        ):
            rows.append(
                dict(
                    model=name,
                    bin=int(group) + 1,
                    n=int(curve["bin_counts"][group]),
                    predicted=expected,
                    observed=observed,
                )
            )
    return pd.DataFrame(rows)


def evaluate_comparison(predictions: pd.DataFrame, threshold: float):
    """Keep held-out estimates separate from descriptive pooled OOF results."""
    summaries, folds = [], []
    train = predictions.loc[predictions.stage == "oof"]
    holdout = predictions.loc[predictions.stage == "holdout"]
    for stage, group in predictions.groupby("stage", sort=True):
        y = group.outcome.to_numpy(dtype=int)
        for name in MODELS:
            p = group[name].to_numpy()
            summaries.append(
                dict(
                    stage=stage,
                    model=name,
                    **_summary(y, p, threshold, stage == "holdout"),
                    **calibration(y, p, group.patient_id),
                )
            )
    for fold, group in train.groupby("fold", sort=True):
        y = group.outcome.to_numpy(dtype=int)
        for name in MODELS:
            folds.append(
                dict(
                    fold=int(fold),
                    model=name,
                    **_summary(y, group[name].to_numpy(), threshold, False),
                )
            )
    y = holdout.outcome.to_numpy(dtype=int)
    scores = {name: holdout[name].to_numpy() for name in MODELS}
    if np.bincount(y, minlength=2).min() >= 2:
        first, second = scores.values()
        test = dict(**delong_test(y, first, second, backend="rust").to_dict(), status="ok")
    else:
        test = dict(
            status="too_few_for_delong",
            auc_a=np.nan,
            auc_b=np.nan,
            difference=np.nan,
            z=np.nan,
            p_value=np.nan,
        )
    results = dict(
        metrics=pd.DataFrame(summaries),
        cv_metrics=pd.DataFrame(folds),
        delong=pd.DataFrame([dict(model_a=MODELS[0], model_b=MODELS[1], **test)]),
        calibration=_calibration_bins(y, scores),
        **_clinical_utility(y, scores, threshold),
    )
    if np.bincount(y, minlength=2).min() >= 2:
        from .evaluation import reclassification

        results["increment"] = reclassification(
            y, scores["Logistic"], scores["RandomForest"], n_bootstrap=1000, seed=42
        ).assign(baseline="Logistic", candidate="RandomForest")
    if "center" in predictions:
        results.update(_by_center(holdout, threshold, set(train.center)))
    return results
