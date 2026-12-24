"""Training-only regularized Cox selection, refitting and portable scoring."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from ._survival_stats import _aligned, _native, _outcomes


def _horizons(horizons):
    values = [float(x) for x in horizons]
    if (
        not values
        or not all(np.isfinite(x) and x > 0 for x in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("Specify distinct positive finite horizons.")
    return values


def _key(t):
    return str(float(t)).removesuffix(".0")


def _matrix(data):
    if not isinstance(data, pd.DataFrame) or data.empty or data.columns.duplicated().any():
        raise ValueError("Provide a nonempty DataFrame with unique named covariates.")
    if not all(isinstance(c, str) and c.strip() for c in data):
        raise ValueError("Covariates must have unique names.")
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in data.dtypes):
        raise ValueError("Cox covariates must be real numbers.")
    x = data.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(x).any():
        raise ValueError("Infinite Cox covariates are unsupported.")
    return x


def _impute(x):
    # All-missing training columns are held constant and excluded by the native score test.
    observed = np.isfinite(x).any(axis=0)
    medians = np.zeros(x.shape[1])
    medians[observed] = np.nanmedian(x[:, observed], axis=0)
    return np.where(np.isnan(x), medians, x), medians


def _folds(event, folds, seed):
    if (
        isinstance(folds, bool)
        or not isinstance(folds, Integral)
        or folds < 2
        or 2 * folds > event.sum()
    ):
        raise ValueError("Require at least two folds and two observed events per validation fold.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    rng = np.random.default_rng(seed)
    membership = np.empty(len(event), dtype=int)
    for status in (True, False):
        positions = rng.permutation(np.flatnonzero(event == status))
        membership[positions] = np.arange(len(positions)) % folds
    return membership


def _event_losses(time, event, eta):
    """Breslow negative partial log likelihood contributions, in event row order."""
    order = np.argsort(time, kind="stable")
    denom = np.logaddexp.accumulate(eta[order][::-1])[::-1]
    return denom[np.searchsorted(time[order], time[event])] - eta[event]


def _loss(time, event, eta, valid, cv_loss):
    """Compute the held-out loss or the grouped full-minus-training loss per held-out event."""
    if cv_loss == "heldout":
        return float(_event_losses(time[valid], event[valid], eta[valid]).mean())
    # Evaluate both likelihoods at the SAME training-only coefficients, using
    # the same training-fold median imputation, centering and feature set.
    train = ~valid
    full = _event_losses(time, event, eta)
    restricted = _event_losses(time[train], event[train], eta[train])
    # Difference before summation avoids subtracting two large totals.
    full[train[event]] -= restricted
    return float(full.sum() / event[valid].sum())


def _path(x, time, event, columns, config):
    return _native(
        "rust", "fit_cox_path", values=x, time=time, event=event, features=columns, config=config
    )


@dataclass
class PenalizedCoxModel:
    """The selected penalized linear predictor and the training Breslow baseline.

    Cross-validation observations and coefficient paths live in the development
    object. Only prediction parameters are serialized by to_dict().
    """

    _fit: dict
    medians: list
    alpha: float
    l1_ratio: float
    cv: pd.DataFrame = field(default_factory=pd.DataFrame)
    path: pd.DataFrame = field(default_factory=pd.DataFrame)
    screening: pd.DataFrame = field(default_factory=pd.DataFrame)
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def coefficients(self):
        return pd.DataFrame(
            {
                "feature": self._fit["features"],
                "coefficient": self._fit["coefficients"],
                "center": self._fit["center"],
                "median": self.medians,
                "selected": np.asarray(self._fit["coefficients"]) != 0,
            }
        )

    @property
    def risk_cutoff(self):
        return self._fit["risk_cutoff"]

    @property
    def max_followup(self):
        return self._fit["max_followup"]

    @property
    def baseline(self):
        return pd.DataFrame(self._fit["baseline"])

    def to_dict(self):
        """Return JSON-compatible numeric prediction state without training rows."""
        return {
            "schema": "ov-radiomics.coxnet.v1",
            "fit": deepcopy(self._fit),
            "medians": list(self.medians),
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
        }

    @classmethod
    def from_dict(cls, values):
        if (
            not isinstance(values, dict)
            or set(values) != {"schema", "fit", "medians", "alpha", "l1_ratio"}
            or values["schema"] != "ov-radiomics.coxnet.v1"
        ):
            raise ValueError("Invalid penalized Cox model schema.")
        fit = values["fit"]
        if not isinstance(fit, dict) or not isinstance(fit.get("features"), list):
            raise ValueError("Expected named Cox coefficients.")
        medians = np.asarray(values["medians"], dtype=float)
        if (
            medians.shape != (len(fit["features"]),)
            or not np.isfinite(medians).all()
            or not 0 < values["l1_ratio"] <= 1
            or not 0 < values["alpha"] < np.inf
        ):
            raise ValueError("Invalid Cox imputation statistics or penalty.")
        _native(
            "rust",
            "predict_penalized_cox",
            model=fit,
            features=fit["features"],
            values=medians[None, :],
            horizons=[1.0],
        )
        return cls(
            deepcopy(fit), medians.tolist(), float(values["alpha"]), float(values["l1_ratio"])
        )

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        payload = json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=2)
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(payload)

    def predict(self, data, horizons):
        """Apply the locked score and cutoff, accepting just the selected raw variables."""
        horizons = _horizons(horizons)
        names = self._fit["features"]
        needed = [name for name, coef in zip(names, self._fit["coefficients"]) if coef != 0]
        if (
            not isinstance(data, pd.DataFrame)
            or not len(data)
            or data.columns.duplicated().any()
            or not set(needed) <= set(data)
        ):
            raise ValueError("Provide each selected covariate exactly once.")
        x = _matrix(data[needed].reindex(columns=names))
        x = np.where(np.isnan(x), self.medians, x)
        rows = _native(
            "rust",
            "predict_penalized_cox",
            model=self._fit,
            features=names,
            values=x,
            horizons=horizons,
        )
        frame = pd.DataFrame(rows, index=data.index)
        frame[["survival_" + _key(h) for h in horizons]] = np.asarray(
            frame.pop("survival").tolist(), dtype=float
        )
        return frame


def fit_penalized_cox(
    data,
    time,
    event,
    *,
    patients=None,
    l1_ratio=1.0,
    folds=5,
    seed=42,
    alphas=None,
    fractions=None,
    screen_k=None,
    selection="min",
    cv_loss="grouped",
    tolerance=1e-7,
    max_iterations=12000,
):
    """Cross-validate and refit a native LASSO / elastic-net Cox model on development rows.

    For relative grids, each fold calculates its own alpha_max. The grouped
    loss subtracts training from full partial likelihood contributions at the
    training fit. Choose cv_loss="heldout" for validation-only risk sets.
    Input row indexes identify patients unless an
    explicit aligned patient vector is supplied. Missing predictors are imputed
    using each training fold's observed medians.
    """
    _aligned(data, time, event, patients)
    time, event = _outcomes(time, event)
    x = _matrix(data)
    if len(x) != len(time):
        raise ValueError("Training covariates and outcomes must have the same length.")
    if patients is None:
        patients = data.index
    ids = pd.Series(np.asarray(patients), dtype="string").str.strip()
    if len(ids) != len(x) or ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Use one unique nonempty patient identifier per training row.")
    ids = ids.astype(str).to_numpy()
    order = np.argsort(ids, kind="stable")
    x, time, event, ids = x[order], time[order], event[order], ids[order]
    if cv_loss not in ("grouped", "heldout"):
        raise ValueError("Choose cv_loss='grouped' or 'heldout'.")
    if selection not in ("min", "one_se"):
        raise ValueError("Choose selection='min' or 'one_se'.")
    if not 0 < l1_ratio <= 1 or isinstance(l1_ratio, bool):
        raise ValueError("Require 0 < l1_ratio <= 1.")
    if screen_k is not None and (
        isinstance(screen_k, bool) or not isinstance(screen_k, Integral) or screen_k <= 0
    ):
        raise ValueError("screen_k must be a positive integer.")
    if alphas is not None and fractions is not None:
        raise ValueError("Specify either absolute alphas or relative fractions.")
    if alphas is None and fractions is None:
        fractions = np.geomspace(1, 0.04, 12)
    grid = np.asarray(fractions if alphas is None else alphas, dtype=float)
    if (
        grid.ndim != 1
        or not len(grid)
        or not np.isfinite(grid).all()
        or min(grid) <= 0
        or len(set(grid)) != len(grid)
        or (alphas is None and max(grid) > 1)
    ):
        raise ValueError("Provide unique positive penalties; fractions must be at most 1.")
    grid = np.sort(grid)[::-1]
    config = dict(
        grid=grid,
        relative=alphas is None,
        l1_ratio=float(l1_ratio),
        screen_k=screen_k,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
    columns = data.columns.tolist()
    membership = _folds(event, folds, seed)
    losses = np.empty((len(grid), folds))
    penalties = np.empty_like(losses)
    for f in range(folds):
        valid = membership == f
        train = ~valid
        design, medians = _impute(x[train])
        path = _path(design, time[train], event[train], columns, config)
        check = np.where(np.isnan(x), medians, x)
        for i, point in enumerate(path["path"]):
            model = point["model"]
            risk = (check - model["center"]) @ np.asarray(model["coefficients"])
            losses[i, f] = _loss(time, event, risk, valid, cv_loss)
            penalties[i, f] = point["alpha"]
    if not np.isfinite(losses).all():
        raise ValueError("Nonfinite survival CV loss. Review predictor ranges.")
    design, medians = _impute(x)
    final = _path(design, time, event, columns, config)
    path = final["path"]
    mean = losses.mean(axis=1)
    se = losses.std(axis=1, ddof=1) / np.sqrt(folds)
    chosen = int(np.argmin(mean))
    if selection == "one_se":
        chosen = int(np.flatnonzero(mean <= mean[chosen] + se[chosen])[0])
    cv = pd.DataFrame(
        dict(
            alpha=[row["alpha"] for row in path],
            fraction=grid if alphas is None else np.nan,
            cv_loss=cv_loss,
            mean_loss=mean,
            se_loss=se,
            selected=np.arange(len(grid)) == chosen,
            nonzero=[np.count_nonzero(row["model"]["coefficients"]) for row in path],
            iterations=[row["iterations"] for row in path],
            kkt=[row["kkt"] for row in path],
        )
    )
    for fold in range(folds):
        cv[f"loss_{fold + 1}"] = losses[:, fold]
        cv[f"alpha_{fold + 1}"] = penalties[:, fold]
    coef = pd.DataFrame(
        [p["model"]["coefficients"] for p in path],
        columns=columns,
        index=pd.Index(cv.alpha, name="alpha"),
    )
    screening = pd.DataFrame(
        dict(
            feature=columns,
            score_z=final["scores"],
            scale=final["scales"],
            retained=np.isin(np.arange(len(columns)), final["screened"]),
        )
    )
    splits = pd.DataFrame(dict(patient_id=ids, fold=membership + 1))
    best = path[chosen]
    return PenalizedCoxModel(
        best["model"], medians.tolist(), best["alpha"], float(l1_ratio), cv, coef, screening, splits
    )
