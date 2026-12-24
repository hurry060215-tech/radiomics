"""Right-censored, single-event survival estimators for one row per patient."""

from dataclasses import dataclass
from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from ._native_common import request

_Z95 = NormalDist().inv_cdf(0.975)


def _native(backend, method, **fields):
    if backend not in ("rust", "auto"):
        raise ValueError("backend must be 'auto', 'rust', or 'python'.")
    for name in ("event", "train_event"):
        if name in fields:
            fields[name] = fields[name].astype(np.uint8)
    return request("survival", input=dict(method=method, **fields))["result"]


def _aligned(*inputs):
    indexes = [v.index for v in inputs if isinstance(v, (pd.Series, pd.DataFrame))]
    if any(not indexes[0].equals(index) for index in indexes[1:]):
        raise ValueError("Patient indexes must match in the same order.")


def _outcomes(time, event):
    _aligned(time, event)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    if not time.size or time.ndim != 1 or event.shape != time.shape:
        raise ValueError("Provide matching, nonempty time and event vectors.")
    if not np.isfinite(time).all() or (time < 0).any():
        raise ValueError("Follow-up times must be finite and nonnegative.")
    if not np.isin(event, (0, 1)).all():
        raise ValueError("Use event=1 for observed events and 0 for right censoring.")
    return time, event.astype(bool)


def _risk_vector(time, risk):
    scores = np.asarray(risk, dtype=float)
    if scores.shape != time.shape or not np.isfinite(scores).all():
        raise ValueError("Supply one finite risk score per patient.")
    return scores


def _counts(time, event):
    times, index, total = np.unique(time, return_inverse=True, return_counts=True)
    deaths = np.bincount(index[event], minlength=len(times))
    at_risk = total[::-1].cumsum()[::-1]
    return times, at_risk, deaths, total - deaths


def kaplan_meier(time, event, *, backend="rust"):
    """KM with 95% log-log Greenwood intervals, including censor-only times."""
    time, event = _outcomes(time, event)
    if backend != "python":
        return pd.DataFrame(_native(backend, "kaplan_meier", time=time, event=event))
    times, at_risk, deaths, censored = _counts(time, event)
    survival = np.cumprod(1 - deaths / at_risk)
    denominator = at_risk.astype(float) * (at_risk - deaths)
    increments = np.zeros_like(survival)
    np.divide(deaths, denominator, out=increments, where=denominator > 0)
    inside = (survival > 0) & (survival < 1)
    log_s = np.log(survival[inside])
    margin = _Z95 * np.sqrt(increments.cumsum()[inside]) / -log_s
    lower, upper = survival.copy(), survival.copy()
    lower[inside] = np.exp(log_s * np.exp(margin))
    upper[inside] = np.exp(log_s * np.exp(-margin))
    return pd.DataFrame(
        dict(
            time=times,
            at_risk=at_risk,
            events=deaths,
            censored=censored,
            survival=survival,
            lower_95=lower,
            upper_95=upper,
        )
    )


def logrank(time, event, group, *, backend="rust"):
    """Two-sided, two-group log-rank test with a tie-adjusted null variance."""
    _aligned(time, event, group)
    time, event = _outcomes(time, event)
    group = np.asarray(group)
    if group.shape != time.shape or pd.isna(group).any():
        raise ValueError("Supply one non-missing group per patient.")
    levels = pd.unique(group)
    if len(levels) > 2:
        raise ValueError("The log-rank test accepts two groups.")
    first = group == levels[0]
    if backend != "python":
        return _native(backend, "logrank", time=time, event=event, group=first.astype(np.uint8))
    if len(levels) < 2:
        return dict(status="one_group", chi_square=None, p_value=None)
    times, n, d, _ = _counts(time, event)
    sorted_times = np.sort(time[first])
    n1 = len(sorted_times) - np.searchsorted(sorted_times, times)
    p = n1 / n
    difference = (first & event).sum() - np.dot(d, p)
    variance: np.float64 = np.sum(p * (1 - p) * d * (n - d) / np.maximum(n - 1, 1))
    if variance <= 0:
        return dict(status="no_informative_events", chi_square=None, p_value=None)
    chi_square = float(difference**2 / variance)
    return dict(status="ok", chi_square=chi_square, p_value=erfc(sqrt(chi_square / 2)))


def concordance_index(time, event, risk, *, backend="rust"):
    """Harrell C. Higher risk predicts an earlier event; tied scores get half credit."""
    _aligned(time, event, risk)
    time, event = _outcomes(time, event)
    risk = _risk_vector(time, risk)
    if backend != "python":
        return _native(backend, "concordance_index", time=time, event=event, risk=risk)
    concordant = tied = pairs = 0
    for i in np.flatnonzero(event):
        # An event precedes censoring at the same time. Two tied events do not compare.
        compare = (time > time[i]) | ((time == time[i]) & ~event)
        other = risk[compare]
        pairs += len(other)
        concordant += np.count_nonzero(risk[i] > other)
        tied += np.count_nonzero(risk[i] == other)
    return dict(
        status="ok" if pairs else "no_comparable_pairs",
        comparable_pairs=pairs,
        c_index=(concordant + 0.5 * tied) / pairs if pairs else None,
    )


def _step(times, values, at, initial, *, side="right"):
    return np.r_[initial, values][np.searchsorted(times, at, side=side)]


def time_dependent_roc(train_time, train_event, time, event, risk, horizon, *, backend="rust"):
    """Cumulative/dynamic ROC using 1/G(T-) for cases and exact score ties.

    G is the reverse Kaplan–Meier estimate on training data. All controls at
    the horizon have identical weight 1/G(h), which cancels from the FPR.
    """
    _aligned(time, event, risk)
    train_time, train_event = _outcomes(train_time, train_event)
    time, event = _outcomes(time, event)
    risk = _risk_vector(time, risk)
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Specify a positive finite horizon.")
    if backend != "python":
        result = _native(
            backend,
            "time_dependent_roc",
            train_time=train_time,
            train_event=train_event,
            time=time,
            event=event,
            risk=risk,
            horizon=horizon,
        )
        curve = pd.DataFrame(result.pop("curve"), columns=["threshold", "fpr", "tpr"])
        return result, curve
    case = (time <= horizon) & event
    control = time > horizon
    info = dict(
        horizon=float(horizon),
        cases=int(case.sum()),
        controls=int(control.sum()),
        censored_by_horizon=int((~case & ~control).sum()),
        auc=None,
    )
    times, at_risk, deaths, censored = _counts(train_time, train_event)
    # Reverse KM removes failures at t before estimating the censoring hazard at t.
    g = np.cumprod(1 - censored / np.maximum(at_risk - deaths, 1))
    reason = None
    if horizon > times[-1]:
        reason = "outside_training_followup"
    elif _step(times, g, horizon, 1.0) <= 0:
        reason = "no_censoring_support"
    elif not case.any():
        reason = "no_cases"
    elif not control.any():
        reason = "no_controls"
    if reason:
        return dict(info, status=reason), pd.DataFrame(columns=["threshold", "fpr", "tpr"])

    included = case | control
    order = np.argsort(-risk[included], kind="stable")
    scores = risk[included][order]
    weights = np.zeros_like(time)
    weights[case] = 1 / _step(times, g, time[case], 1.0, side="left")
    if not np.isfinite(weights.sum()):
        raise ValueError("Censoring weights exceed numerical range.")
    positives = weights[included][order].cumsum()
    negatives = control[included][order].cumsum()
    # Emit one ROC vertex per distinct score, preserving half credit for tied pairs.
    end = np.r_[scores[:-1] != scores[1:], True]
    tpr = np.r_[0.0, positives[end] / positives[-1]]
    fpr = np.r_[0.0, negatives[end] / negatives[-1]]
    auc = float(np.dot(np.diff(fpr), (tpr[1:] + tpr[:-1]) / 2))
    curve = pd.DataFrame(dict(threshold=np.r_[np.nan, scores[end]], fpr=fpr, tpr=tpr))
    return dict(info, status="ok", auc=auc), curve


def _survival(hazard, risk):
    if hazard == 0:
        return np.ones_like(risk)
    # On the log-hazard scale, survival is already numerically zero above 7.
    return np.exp(-np.exp(np.minimum(np.log(hazard) + risk, 7.0)))


@dataclass
class CoxModel:
    """Breslow Cox fit. The baseline corresponds to the training mean covariates."""

    effects: pd.DataFrame
    baseline: pd.DataFrame
    max_followup: float
    risk_cutoff: float
    backend: str = "rust"

    def to_dict(self):
        """Return a numeric model accepted by the native predict_cox request."""
        return dict(
            effects=self.effects.to_dict("records"),
            baseline=self.baseline.to_dict("records"),
            max_followup=self.max_followup,
            risk_cutoff=self.risk_cutoff,
        )

    @classmethod
    def from_dict(cls, model):
        """Read a saved Cox model. The native predictor checks its numerical contract."""
        if not isinstance(model, dict) or set(model) != {
            "effects",
            "baseline",
            "max_followup",
            "risk_cutoff",
        }:
            raise ValueError("Invalid Cox model schema.")
        effects = pd.DataFrame(model["effects"])
        baseline = pd.DataFrame(model["baseline"])
        if effects.empty or baseline.empty or "feature" not in effects:
            raise ValueError("The Cox model requires fitted features and baseline hazards.")
        return cls(effects, baseline, model["max_followup"], model["risk_cutoff"])

    def predict(self, data, horizons):
        """Predict centered log relative hazard and survival at supported horizons."""
        if data.columns.duplicated().any() or not set(self.effects.feature) <= set(data):
            raise ValueError("Provide each fitted predictor exactly once.")
        x = data.loc[:, self.effects.feature].to_numpy(dtype=float)
        horizons = [float(t) for t in horizons]
        if (
            not horizons
            or len(set(horizons)) != len(horizons)
            or not all(np.isfinite(t) and t > 0 for t in horizons)
        ):
            raise ValueError("Specify distinct, positive, finite horizons.")
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Cox prediction requires nonempty finite covariates.")
        keys = ["survival_" + str(t).removesuffix(".0") for t in horizons]
        if self.backend != "python":
            rows = _native(
                self.backend,
                "predict_cox",
                model=self.to_dict(),
                features=self.effects.feature.tolist(),
                values=x,
                horizons=horizons,
            )
            result = pd.DataFrame(rows, index=data.index)
            result[keys] = np.asarray(result.pop("survival").tolist(), dtype=float)
            return result
        risk = (x - self.effects.center.to_numpy()) @ self.effects.coefficient.to_numpy()
        if not np.isfinite(risk).all():
            raise ValueError("Cox prediction requires finite covariates and scores.")
        result = pd.DataFrame(
            {"risk_score": risk, "risk_group": np.where(risk >= self.risk_cutoff, "High", "Low")},
            index=data.index,
        )
        for horizon, key in zip(horizons, keys):
            if horizon > self.max_followup:
                result[key] = np.nan
                continue
            hazard = _step(self.baseline.time, self.baseline.cumulative_hazard, horizon, 0.0)
            result[key] = _survival(hazard, risk)
        return result


class _UnstableTrial(ValueError):
    """Cox trial step lost finite risk sets or derivatives."""


def _partial_likelihood(x, event, at, deaths, beta):
    """Breslow partial log likelihood, score and negative Hessian in O(n p²)."""
    eta = x @ beta
    shift = eta.max()
    weight = np.exp(eta - shift)
    totals = weight[::-1].cumsum()[::-1][at]
    if np.any(totals < np.finfo(float).tiny):
        raise _UnstableTrial("Numerically unstable Cox fit; check separation or extreme values.")
    likelihood = eta[event].sum() - deaths @ (np.log(totals) + shift)
    wx = weight[:, None] * x
    means = wx[::-1].cumsum(axis=0)[::-1][at] / totals[:, None]
    score = x[event].sum(axis=0) - deaths @ means
    # Sum each subject's second moment only over failures preceding their exit.
    increments = np.zeros_like(eta)
    increments[at] = deaths / totals
    info = x.T @ (wx * increments.cumsum()[:, None]) - means.T @ (deaths[:, None] * means)
    baseline = (deaths / totals) * np.exp(-shift)
    if (
        not all(np.isfinite(v).all() for v in (likelihood, score, info, baseline))
        or (baseline <= 0).any()
    ):
        raise _UnstableTrial("Cox likelihood, derivatives or baseline are out of range.")
    return likelihood, score, info, baseline


def fit_cox(data, time, event, *, backend="rust"):
    """Fit unpenalized Cox PH to a numeric feature DataFrame and aligned outcome arrays."""
    _aligned(data, time, event)
    time, event = _outcomes(time, event)
    if not isinstance(data, pd.DataFrame) or data.empty or len(data) != len(time):
        raise ValueError("Provide a nonempty numeric feature DataFrame aligned with follow-up.")
    if data.columns.duplicated().any() or not all(isinstance(c, str) and c.strip() for c in data):
        raise ValueError("Covariates must have unique names.")
    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not event.any():
        raise ValueError("Cox fitting requires finite covariates and observed training events.")
    if backend != "python":
        model = _native(
            backend,
            "fit_cox",
            time=time,
            event=event,
            values=values,
            features=data.columns.tolist(),
        )
        return CoxModel.from_dict(model)
    center, scale = values.mean(axis=0), values.std(axis=0)
    order = np.argsort(time, kind="stable")
    if (scale == 0).any() or values.shape[1] >= len(values):
        raise ValueError("Cox training covariates must be nonconstant and full rank.")
    x = (values[order] - center) / scale
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Cox training covariates must be nonconstant and full rank.")
    time, event = time[order], event[order]
    times, deaths = np.unique(time[event], return_counts=True)
    at = np.searchsorted(time, times)
    beta = np.zeros(x.shape[1])
    state = _partial_likelihood(x, event, at, deaths, beta)
    for _ in range(60):
        likelihood, score, info, increments = state
        try:
            delta = np.linalg.solve(info, score)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular Cox information matrix; check training covariates.") from exc
        if np.max(np.abs(delta)) < 1e-10:
            break
        # Step halving guards against overshooting on heavily censored samples.
        for _ in range(28):
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
                    next_state = _partial_likelihood(x, event, at, deaths, beta + delta)
            except (_UnstableTrial, FloatingPointError):
                delta *= 0.5
                continue
            if next_state[0] >= likelihood - 1e-11:
                break
            delta *= 0.5
        else:
            raise ValueError("Cox optimization stalled; reduce collinearity or separation.")
        beta += delta
        state = next_state
    else:
        raise ValueError("Cox fit did not converge; check for separation.")
    if np.linalg.eigvalsh(info).min() <= 1e-10:
        raise ValueError("Cox fit is singular or separated.")
    coefficients = beta / scale
    se = np.sqrt(np.linalg.inv(info).diagonal()) / scale
    limits = np.array([coefficients, coefficients - _Z95 * se, coefficients + _Z95 * se])
    if not np.isfinite(limits).all() or (np.abs(limits) > 709).any():
        raise ValueError("Unstable hazard ratios; rescale features or check for separation.")
    hr, lower, upper = np.exp(limits)
    effects = pd.DataFrame(
        dict(
            feature=data.columns,
            center=center,
            minimum=values.min(axis=0),
            maximum=values.max(axis=0),
            coefficient=coefficients,
            standard_error=se,
            hazard_ratio=hr,
            lower_95=lower,
            upper_95=upper,
            p_value=[erfc(abs(z) / sqrt(2)) for z in coefficients / se],
        )
    )
    baseline = pd.DataFrame(dict(time=times, cumulative_hazard=increments.cumsum()))
    cutoff = np.median((values - center) @ coefficients)
    return CoxModel(effects, baseline, float(time.max()), float(cutoff), "python")
