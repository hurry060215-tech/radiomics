"""Train-only ComBat with explicit frozen center parameters and optional additive effects."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ._native_common import (
    buffer_array,
    measurement_protocol,
    numeric_buffer,
    request,
    string_value,
)


def _names(names):
    values = [names] if isinstance(names, str) else list(names)
    if len(values) != len(set(values)) or not all(isinstance(x, str) and x.strip() for x in values):
        raise ValueError("Specify distinct, nonempty column names.")
    return values


def _levels(column):
    values = column.map(string_value)
    if any(not v or v != v.strip() for v in values):
        raise ValueError(f"Missing or whitespace-padded labels in {column.name}.")
    return values.to_numpy(dtype=str)


def _numeric(data, names):
    if not set(names).issubset(data.columns):
        raise ValueError("Missing required covariate or feature columns.")
    frame = data[names]
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("Complex measurements are unsupported.")
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(
            "ComBat needs complete, finite observations. Impute on training data first."
        )
    return values


def _basis(data, terms, *, fit=False):
    columns, penalties = [], []
    for term in terms:
        name = term["name"]
        if name not in data:
            raise ValueError("Missing covariate: " + name)
        if term["kind"] == "categorical":
            levels = _levels(data[name])
            if fit:
                term["levels"] = sorted(set(levels.tolist()))
                if len(term["levels"]) < 2:
                    raise ValueError(f"Constant categorical covariate: {name}")
            if set(levels) - set(term["levels"]):
                raise ValueError(f"Unknown level in {name}.")
            for level in term["levels"][1:]:
                columns.append((levels == level).astype(float))
                penalties.append(0.0)
            continue
        values = _numeric(data, [name])[:, 0]
        if fit:
            term["center"], term["scale"] = float(values.mean()), float(values.std())
        if not term["scale"] > 0:
            raise ValueError(f"Constant or invalid covariate: {name}")
        x = (values - term["center"]) / term["scale"]
        columns.append(x)
        penalties.append(0.0)
        if term["kind"] == "smooth":
            # Natural cubic regression spline with linear tails. All knots
            # and the scaling are fixed once on the development observations.
            if fit:
                knots = np.unique(np.quantile(x, np.linspace(0, 1, term["knots_count"])))
                if len(knots) < 3:
                    raise ValueError("A smooth term needs at least three distinct knots.")
                term["knots"] = knots.tolist()
            knots = term["knots"]

            def difference(knot):
                return (np.maximum(x - knot, 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3) / (
                    knots[-1] - knot
                )

            last = difference(knots[-2])
            for knot in knots[:-2]:
                columns.append(difference(knot) - last)
                penalties.append(term["penalty"])
    return (np.column_stack(columns) if columns else np.empty((len(data), 0))), penalties


def _matrix(data, batch, features, terms, sites, *, fit=False):
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("Use a nonempty DataFrame with unique column names.")
    if batch not in data or not features:
        raise ValueError("Specify the center and radiomics feature columns.")
    labels = _levels(data[batch])
    if set(labels) - set(sites):
        raise ValueError("Unknown center. Use independent calibration records with adapt().")
    design, penalties = _basis(data, terms, fit=fit)
    codes = {name: i for i, name in enumerate(sites)}
    inputs = dict(
        data=numeric_buffer(_numeric(data, features), typed=True),
        design=numeric_buffer(design, typed=True),
        batch=[codes[label] for label in labels],
    )
    return inputs, penalties


class ComBat:
    """Learn center-specific shifts and scales. Supply the training rows to fit.

    `method` can be parametric, nonparametric or location_scale. A smooth
    covariate uses a penalized additive natural spline (ComBat-GAM). Unknown
    centers are rejected until a separate calibration table is supplied.
    """

    def __init__(
        self,
        batch="center",
        covariates=(),
        *,
        features=None,
        categorical=(),
        smooth=(),
        method="parametric",
        reference=None,
        knots=5,
        penalty=1.0,
    ):
        self.batch = batch
        self.covariates, self.categorical, self.smooth = map(
            _names, (covariates, categorical, smooth)
        )
        self.features = None if features is None else _names(features)
        self.method, self.reference = method, string_value(reference)
        self.knots, self.penalty = knots, float(penalty)
        if (
            type(knots) is not int
            or knots < 3
            or not np.isfinite(self.penalty)
            or self.penalty <= 0
        ):
            raise ValueError("Use at least three knots and a positive, finite smoothing penalty.")
        if method not in ("parametric", "nonparametric", "location_scale"):
            raise ValueError("Choose parametric, nonparametric or location_scale.")
        if set(self.smooth).intersection(self.categorical):
            raise ValueError("A smooth covariate must be numeric.")
        if not set(self.smooth + self.categorical).issubset(self.covariates):
            raise ValueError("Include categorical and smooth terms in covariates.")
        if not isinstance(batch, str) or not batch.strip() or batch in self.covariates:
            raise ValueError("Specify a distinct batch column.")

    def fit(self, data, *, features=None):
        """Fit to the specified training cohort without retaining individual rows."""
        if (
            not isinstance(data, pd.DataFrame)
            or self.batch not in data
            or not data.columns.is_unique
        ):
            raise ValueError("Missing center column or duplicated fields.")
        names = self.features if features is None else _names(features)
        if names is None:
            reserved = {
                "ID",
                "patient_id",
                "sample_id",
                "target",
                "outcome",
                "group",
                "split",
                "label",
                "time",
                "duration",
                "event",
                "center",
            }
            names = [
                name
                for name in data
                if name not in [self.batch, *self.covariates]
                and name not in reserved
                and pd.api.types.is_numeric_dtype(data[name])
            ]
        if not names or set(names).intersection([self.batch, *self.covariates]):
            raise ValueError("Specify measured features separately from covariates and center.")
        if data.attrs.get("ov_radiomics_harmonization"):
            raise ValueError("Use unadjusted inputs to fit harmonization.")
        sites = sorted(set(_levels(data[self.batch]).tolist()))
        if self.reference is not None and self.reference not in sites:
            raise ValueError("The reference center must occur in training.")
        terms = []
        for name in self.covariates:
            if name in self.categorical:
                terms.append(dict(name=name, kind="categorical"))
            elif name in self.smooth:
                terms.append(
                    dict(name=name, kind="smooth", knots_count=self.knots, penalty=self.penalty)
                )
            else:
                terms.append(dict(name=name, kind="linear"))
        args, penalties = _matrix(data, self.batch, names, terms, sites, fit=True)
        state = request(
            "combat_fit",
            **args,
            config=dict(
                method=self.method,
                reference=None if self.reference is None else sites.index(self.reference),
                penalties=penalties,
            ),
        )
        self._state, self.columns_, self.sites_, self.terms_ = state, names, sites, terms
        self.training_sites_ = list(sites)
        self._input = deepcopy(measurement_protocol(data))
        if self._input:
            self._input["features"] = {
                k: v for k, v in self._input["features"].items() if k in names
            }
        return self

    def _check(self, data):
        if not hasattr(self, "_state"):
            raise ValueError("Fit or load a harmonizer first.")
        if data.attrs.get("ov_radiomics_harmonization"):
            raise ValueError("Inputs are already harmonized.")
        report = request(
            "compare_protocols",
            names=self.columns_,
            expected=self._input,
            supplied=measurement_protocol(data),
        )
        if report["conflicts"]:
            raise ValueError(f"Conflicting measurement protocol: {report['conflicts'][0]}")

    def transform(self, data):
        """Apply saved parameters row by row without observing validation distributions."""
        self._check(data)
        args, _ = _matrix(data, self.batch, self.columns_, self.terms_, self.sites_)
        values = buffer_array(request("combat_transform", state=self._state, **args))
        result = data.copy()
        adjusted = pd.DataFrame(values, index=data.index, columns=self.columns_)
        result = pd.concat([result.drop(columns=self.columns_), adjusted], axis=1)[data.columns]
        result.attrs = deepcopy(data.attrs)
        identity = self.fingerprint
        result.attrs["ov_radiomics_harmonization"] = identity
        protocol = deepcopy(measurement_protocol(data)) or {"schema_version": 1, "features": {}}
        for name in self.columns_:
            term = protocol["features"].setdefault(name, {})
            term["normalization"] = {"prior": term.get("normalization"), "combat": identity}
        result.attrs.pop("input_protocol", None)
        result.attrs["ov_radiomics_protocol_json"] = json.dumps(protocol, separators=(",", ":"))
        return result

    def fit_transform(self, data, *, features=None):
        return self.fit(data, features=features).transform(data)

    def adapt(self, calibration):
        """Return a new model for previously unseen sites, preserving all original parameters."""
        self._check(calibration)
        if self.batch not in calibration:
            raise ValueError("Calibration has no center column.")
        sites = sorted(set(_levels(calibration[self.batch]).tolist()))
        if set(sites).intersection(self.sites_):
            raise ValueError("Calibration may only contain new centers.")
        args, _ = _matrix(calibration, self.batch, self.columns_, self.terms_, sites)
        new = deepcopy(self)
        new._state = request("combat_extend", state=self._state, **args)
        new.sites_.extend(sites)
        return new

    def to_dict(self):
        if not hasattr(self, "_state"):
            raise ValueError("Fit a harmonizer first.")
        return deepcopy(
            dict(
                schema="ov-radiomics.combat.v1",
                batch=self.batch,
                features=self.columns_,
                sites=self.sites_,
                training_sites=self.training_sites_,
                terms=self.terms_,
                state=self._state,
                input_protocol=self._input,
            )
        )

    @property
    def fingerprint(self):
        """Identity of the original fit, stable across independent new-site calibration."""
        raw = self.to_dict()
        raw["sites"] = raw["training_sites"]
        raw["state"]["batches"] = raw["state"]["batches"][: len(self.training_sites_)]
        return hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @property
    def diagnostics(self):
        return pd.DataFrame(
            [
                dict(
                    center=site,
                    n=state["count"],
                    calibration=site not in self.training_sites_,
                    constant_features=len(self._state["constants"]),
                    zero_variance_features=len(state["zero_variance"]),
                )
                for site, state in zip(self.sites_, self._state["batches"])
            ]
        )

    def save(self, path):
        data = self.to_dict()
        data["sha256"] = hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        with Path(path).open("x", encoding="utf8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        expected = data.pop("sha256", None)
        if (
            expected
            != hashlib.sha256(
                json.dumps(data, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
        ):
            raise ValueError("ComBat state checksum mismatch.")
        if data.get("schema") != "ov-radiomics.combat.v1":
            raise ValueError("Unknown harmonization schema.")
        state = data["state"]
        request("combat_validate", state=state)
        sites, training, features = map(
            _names, (data["sites"], data["training_sites"], data["features"])
        )
        if (
            len(features) != len(state["scale"])
            or len(sites) != len(state["batches"])
            or sites[: len(training)] != training
            or len(training) < 2
        ):
            raise ValueError("Inconsistent harmonization schema.")
        ref = state["config"]["reference"]
        terms = data["terms"]
        smooth = [t for t in terms if t["kind"] == "smooth"]
        result = cls(
            batch=data["batch"],
            features=features,
            covariates=[t["name"] for t in terms],
            categorical=[t["name"] for t in terms if t["kind"] == "categorical"],
            smooth=[t["name"] for t in smooth],
            reference=None if ref is None else sites[ref],
            method=state["config"]["method"],
            knots=smooth[0]["knots_count"] if smooth else 5,
            penalty=smooth[0]["penalty"] if smooth else 1,
        )
        result._state, result.columns_, result.sites_, result.terms_ = state, features, sites, terms
        result.training_sites_, result._input = training, data["input_protocol"]
        return result

    def diagnose(self, data):
        """Report the fraction of observed variation explained by center, before and after."""
        corrected = self.transform(data)
        rows = []
        for name, frame in (("before", data), ("after", corrected)):
            x = _numeric(frame, self.columns_)
            mean = x.mean(axis=0)
            total = ((x - mean) ** 2).sum(axis=0)
            between = np.zeros_like(total)
            labels = _levels(frame[self.batch])
            for label in sorted(set(labels)):
                values = x[labels == label]
                between += len(values) * (values.mean(axis=0) - mean) ** 2
            eta = np.divide(between, total, out=np.full_like(total, np.nan), where=total > 0)
            rows.append(pd.DataFrame({"feature": self.columns_, "stage": name, "eta_squared": eta}))
        return pd.concat(rows, ignore_index=True)

    def plot(self, data, *, method="pca", feature=None, seed=42):
        """Shared two-dimensional PCA/UMAP projection or per-site distributions."""
        from matplotlib.figure import Figure

        from .plot_style import CATEGORICAL, style_axes

        corrected = self.transform(data)
        labels = _levels(data[self.batch])
        columns = [feature] if feature is not None else self.columns_
        if not set(columns).issubset(self.columns_):
            raise ValueError("Select a feature used by this harmonizer.")
        matrix = np.vstack([_numeric(f, columns) for f in (data, corrected)])
        if feature is None:
            matrix -= matrix.mean(axis=0)
            matrix /= np.where(matrix.std(axis=0) > 0, matrix.std(axis=0), 1)
            if method == "pca":
                if min(matrix.shape) < 2:
                    raise ValueError("Provide at least two features for PCA.")
                matrix = matrix @ np.linalg.svd(matrix, full_matrices=False)[2][:2].T
            elif method == "umap":
                from ._optional import umap_class

                UMAP = umap_class()

                matrix = UMAP(n_components=2, random_state=seed).fit_transform(matrix)
            else:
                raise ValueError("Choose pca or umap.")
        fig = Figure(figsize=(9, 4), constrained_layout=True)
        for ax, values, title in zip(fig.subplots(1, 2), np.split(matrix, 2), ("Before", "After")):
            style_axes(ax)
            for i, site in enumerate(sorted(set(labels))):
                points = values[labels == site]
                color = CATEGORICAL[i % len(CATEGORICAL)]
                if feature is None:
                    ax.scatter(*points.T, s=15, color=color, label=site, alpha=0.8)
                    ax.set(xlabel=method.upper() + " 1", ylabel=method.upper() + " 2")
                else:
                    ax.hist(
                        points[:, 0],
                        bins=np.linspace(matrix.min() - 1e-9, matrix.max() + 1e-9, 16),
                        alpha=0.5,
                        label=site,
                        color=color,
                    )
                    ax.set(xlabel=feature, ylabel="Count")
            ax.set_title(title)
            ax.legend(frameon=False)
        return fig
