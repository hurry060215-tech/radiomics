"""Event-time performance, competing risks and proportional-hazards checks."""

from dataclasses import dataclass
from math import erfc, sqrt
from numbers import Integral
from typing import Optional, TypedDict

import numpy as np
import pandas as pd

from ._native_common import request
from ._survival_path import _horizons, _matrix
from ._survival_stats import (
    _aligned,
    _native,
    _outcomes,
    _risk_vector,
    fit_cox,
    kaplan_meier,
)


def aalen_johansen(time, event, *, cause: int = 1) -> pd.DataFrame:
    """Cumulative incidence of one cause. Zero means censored, other positive codes compete."""
    _aligned(time, event)
    time = np.asarray(time, dtype=float)
    codes = np.asarray(event, dtype=float)
    if (
        not isinstance(cause, Integral)
        or isinstance(cause, bool)
        or not 0 < int(cause) < 2**32
        or time.ndim != 1
        or codes.shape != time.shape
        or not np.isfinite(codes).all()
        or np.any(codes < 0)
        or np.any(codes >= 2**32)
        or np.any(codes != np.floor(codes))
        or not np.isfinite(time).all()
    ):
        raise ValueError("Use nonnegative integer cause codes and a positive cause of interest.")
    result = request(
        "survival",
        input=dict(
            method="aalen_johansen", time=time, event=codes.astype(np.uint32), cause=int(cause)
        ),
    )
    return pd.DataFrame(result["result"]).assign(cause=int(cause))


def uno_c_index(train_time, train_event, time, event, risk, *, tau):
    """Uno concordance with 1/G(T-)² for events strictly before tau."""
    _aligned(time, event, risk)
    train_time, train_event = _outcomes(train_time, train_event)
    time, event = _outcomes(time, event)
    return _native(
        "rust",
        "uno_c_index",
        train_time=train_time,
        train_event=train_event,
        time=time,
        event=event,
        risk=_risk_vector(time, risk),
        tau=_horizons([tau])[0],
    )


def _scores(train_time, train_event, time, event, survival, horizon, thresholds):
    _aligned(time, event, survival)
    train_time, train_event = _outcomes(train_time, train_event)
    time, event = _outcomes(time, event)
    p = np.asarray(survival, dtype=float)
    if p.shape != time.shape:
        raise ValueError("Specify one survival probability per evaluation patient.")
    if horizon > train_time.max():
        return dict(horizon=horizon, status="outside_training_followup", brier=None, curve=[])
    if not np.isfinite(p).all():
        raise ValueError("Within follow-up, predicted survival probabilities must be finite.")
    return _native(
        "rust",
        "score_horizon",
        time=time,
        event=event,
        train_time=train_time,
        train_event=train_event,
        survival=p,
        horizon=horizon,
        thresholds=thresholds,
    )


class _IntegratedBrier(TypedDict):
    times: list[float]
    brier: list[Optional[float]]
    ibs: Optional[float]
    status: str


def integrated_brier_score(
    train_time, train_event, time, event, survival, horizons
) -> _IntegratedBrier:
    """Trapezoidal IPCW loss with event weights 1/G(T-) and control weights 1/G(h)."""
    _aligned(time, event, survival)
    times = _horizons(horizons)
    if len(times) < 2 or times != sorted(times):
        raise ValueError("Provide at least two increasing times for integrated Brier score.")
    p = np.asarray(survival, dtype=float)
    if p.shape != (len(time), len(times)):
        raise ValueError("Survival probabilities must be patients by requested horizons.")
    scores = [
        _scores(train_time, train_event, time, event, p[:, j], h, []) for j, h in enumerate(times)
    ]
    return _integrate(scores)


def _integrate(scores) -> _IntegratedBrier:
    result: _IntegratedBrier = dict(
        times=[row["horizon"] for row in scores],
        brier=[row["brier"] for row in scores],
        ibs=None,
        status="ok",
    )
    missing = next((row["status"] for row in scores if row["status"] != "ok"), None)
    if missing is not None:
        result["status"] = missing
    elif len(scores) < 2:
        result["status"] = "need_multiple_times"
    else:
        values = np.asarray(result["brier"])
        widths = np.diff(result["times"])
        result["ibs"] = float(np.average((values[1:] + values[:-1]) / 2, weights=widths))
    return result


def survival_dca(train_time, train_event, time, event, survival, *, horizon, thresholds=None):
    """IPCW net benefit with event weights 1/G(T-) and control weights 1/G(h)."""
    thresholds = _thresholds(thresholds)
    result = _scores(
        train_time, train_event, time, event, survival, _horizons([horizon])[0], thresholds
    )
    if result["status"] != "ok":
        raise ValueError(f"Decision curve unavailable: {result['status']}.")
    return pd.DataFrame(result["curve"])


def _thresholds(values):
    if values is None:
        return np.arange(1, 100) / 100
    grid = np.asarray(values, dtype=float)
    if (
        grid.ndim != 1
        or not grid.size
        or not np.isfinite(grid).all()
        or grid.min() <= 0
        or grid.max() >= 1
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("Use strictly increasing thresholds in (0,1).")
    return grid


def survival_calibration(time, event, survival, *, horizon, bins=5):
    """Group predicted failure risk by quantile, preserving ties. Observe risk by KM."""
    _aligned(time, event, survival)
    time, event = _outcomes(time, event)
    h = _horizons([horizon])[0]
    p = _risk_vector(time, survival)
    if (
        not isinstance(bins, Integral)
        or isinstance(bins, bool)
        or bins < 1
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Use valid probabilities and a positive bin count.")
    risk = 1.0 - p
    bounds = np.unique(np.quantile(risk, np.linspace(0.0, 1.0, min(int(bins), len(time)) + 1)))
    groups = np.searchsorted(bounds[1:-1], risk, side="left")
    rows: list[dict[str, object]] = []
    for i in np.unique(groups):
        mask = groups == i
        km = kaplan_meier(time[mask], event[mask])
        at = np.searchsorted(km.time, h, side="right") - 1
        observed = lower = upper = 0.0
        if at >= 0:
            row = km.iloc[at]
            observed = 1 - row.survival
            lower = 1 - row.upper_95
            upper = 1 - row.lower_95
        supported = h <= time[mask].max() or observed == 1.0
        rows.append(
            dict(
                horizon=h,
                bin=len(rows) + 1,
                n=int(mask.sum()),
                predicted=float(risk[mask].mean()),
                observed=float(observed) if supported else np.nan,
                lower_95=float(lower) if supported else np.nan,
                upper_95=float(upper) if supported else np.nan,
                at_risk=int(np.sum(mask & (time >= h))),
                status="ok" if supported else "outside_group_followup",
            )
        )
    return pd.DataFrame(rows)


def univariate_cox(data, time, event, *, backend="rust"):
    """Fit each development predictor separately. Return complete-case counts and BH q."""
    _aligned(data, time, event)
    x = _matrix(data)
    time, event = _outcomes(time, event)
    if len(time) != len(data):
        raise ValueError("Align training features, times and events.")
    results = []
    for j, name in enumerate(data.columns):
        valid = np.isfinite(x[:, j])
        row = dict(
            feature=name,
            n=int(valid.sum()),
            events=int(event[valid].sum()),
            n_missing=int((~valid).sum()),
            p_value=np.nan,
        )
        try:
            fit = fit_cox(data.loc[valid, [name]], time[valid], event[valid], backend=backend)
        except ValueError as error:
            row.update(status="unavailable", reason=str(error))
        else:
            row.update(fit.effects.iloc[0].to_dict(), status="ok", reason="")
        results.append(row)
    table = pd.DataFrame(results)
    p = table.p_value.dropna().sort_values(kind="stable")
    bh = p * len(p) / np.arange(1, len(p) + 1)
    table["q_bh"] = bh.iloc[::-1].cummin().clip(upper=1).reindex(table.index)
    return table


@dataclass
class ProportionalHazards:
    """Raw and scaled event residuals indexed by event row, and score tests."""

    residuals: pd.DataFrame
    scaled: pd.DataFrame
    tests: pd.DataFrame


def schoenfeld(data, time, event, *, model=None):
    """Cox time-interaction score tests using the identity time transform and Breslow ties.

    Use the training rows of an unpenalized Cox fit. As in cox.zph, each
    interaction adjusts for every main effect; a joint test is also reported.
    """
    _aligned(data, time, event)
    time, event = _outcomes(time, event)
    _matrix(data)
    if model is None:
        model = fit_cox(data, time, event)
    names = model.effects.feature.tolist()
    if len(data) != len(time) or set(names) != set(data) or not event.any():
        raise ValueError("Use the fitted Cox training rows and covariates.")
    x = data[names].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.allclose(
        x.mean(axis=0), model.effects.center, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("Schoenfeld residuals require the same finite training data.")
    order = np.argsort(time, kind="stable")
    time, event = time[order], event[order]
    x = x[order] - model.effects.center.to_numpy()
    beta = model.effects.coefficient.to_numpy()
    eta = x @ beta
    n, p = x.shape
    event_time = time[event]
    centered = event_time.mean()
    moments = np.zeros((3, p, p))
    residual = np.zeros((n, p))
    weight = 0.0
    first = np.zeros(p)
    second = np.zeros((p, p))
    shift = -np.inf
    starts = np.r_[0, np.flatnonzero(np.diff(time)) + 1, n]
    for start, end in reversed(list(zip(starts[:-1], starts[1:]))):
        block = x[start:end]
        maximum = max(shift, float(np.max(eta[start:end])))
        factor = np.exp(shift - maximum)
        shift = maximum
        w = np.exp(eta[start:end] - shift)
        weight = factor * weight + w.sum()
        first = factor * first + w @ block
        second = factor * second + (block.T * w) @ block
        deaths = event[start:end].sum()
        if deaths:
            mean = first / weight
            residual[start:end] = block - mean
            variance = deaths * (second / weight - np.outer(mean, mean))
            t = time[start] - centered
            moments[0] += variance
            moments[1] += t * variance
            moments[2] += t * t * variance
    residual = residual[event]
    info, cross, interaction = moments
    score = residual.sum(axis=0)
    if np.any(np.abs(score) > 1e-5 * (1 + np.sqrt(np.maximum(0, np.diag(info))))):
        raise ValueError("Schoenfeld residuals require the original fitted training rows.")
    index = data.index[order[event]]
    raw = pd.DataFrame(residual, index=index, columns=names)
    raw.insert(0, "event_time", event_time)
    try:
        scaled_values = np.linalg.solve(info, residual.T).T * len(residual) + beta
        adjusted = interaction - cross.T @ np.linalg.solve(info, cross)
        u = (event_time - centered) @ residual
        if np.linalg.matrix_rank(adjusted) < p:
            raise np.linalg.LinAlgError
        global_test = float(u @ np.linalg.solve(adjusted, u))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Insufficient event variation for proportional-hazards tests.") from exc
    values = np.square(u) / np.diag(adjusted)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Time-interaction information is singular.")
    tests = pd.DataFrame(
        dict(
            feature=names,
            chi_square=values,
            df=1,
            p_value=[erfc(sqrt(value / 2.0)) for value in values],
        )
    )
    tests.loc[len(tests)] = [
        "GLOBAL",
        global_test,
        p,
        request("chi_square_sf", x=global_test, df=float(p)),
    ]
    scaled = pd.DataFrame(scaled_values, index=index, columns=names)
    scaled.insert(0, "event_time", event_time)
    return ProportionalHazards(raw, scaled, tests)
