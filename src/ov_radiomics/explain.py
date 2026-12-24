"""Explain fixed estimators on observed inputs, with explicit prediction units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._explain_trees import tree_contributions
from ._ml_estimators import FittedModel, _InputTable
from ._ml_planning import identifiers
from ._ml_scores import METRICS, objective, patient_predictions
from ._native_common import measurement_protocol, string_value
from ._types import ModelBundle
from .plot_style import COLORS, DIVERGING, style_axes
from .study import _labels, _numeric, _read

if TYPE_CHECKING:
    from ._native_learning import NativeTrainingResult
    from .ml import Comparison

__all__ = [
    "TreeExplanation",
    "EffectCurve",
    "tree_shap",
    "permutation_importance",
    "partial_dependence",
    "ice",
]


def _pipeline(result, model):
    if isinstance(result, (FittedModel, ModelBundle)):
        pipeline = result
        config = {}
    else:
        name = model or result.best_model
        if name not in result.models:
            raise ValueError(f"Unknown model {name}. Choose from {list(result.models)}.")
        pipeline = result.models[name]
        config = result.config
    if isinstance(pipeline, ModelBundle):
        raw = pipeline.to_dict()
        manifest = raw["manifest"]
        if manifest["training_configuration"]["model_kind"] != "pipeline":
            raise ValueError("Select a single fitted pipeline for explanation.")
        fit = raw["fitted"]
        pipeline = FittedModel(
            fit["model"]["spec"]["model"],
            "rust",
            manifest["task"],
            manifest["classes"],
            dict(preprocessing=fit["preprocessing"], selection=fit["selector"]),
            fit["model"],
            manifest["training_configuration"].get("input_protocol"),
        )
    if not isinstance(pipeline, FittedModel):
        raise ValueError("Supply an ml.Comparison or a native fitted pipeline.")
    return pipeline, config


def _class(fitted, target_class):
    if fitted.task == "regression":
        if target_class is not None:
            raise ValueError("A continuous target has no class label.")
        return 0, None
    if target_class is None:
        if len(fitted.classes) > 2:
            raise ValueError("Specify target_class for multiclass explanations.")
        target_class = fitted.classes[1]
    label = string_value(target_class)
    if label not in fitted.classes:
        raise ValueError(f"Choose a class from {fitted.classes}.")
    return fitted.classes.index(label), label


def _axis(ax, size):
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots(figsize=size)
    return style_axes(ax)


def _limit(max_display):
    if not isinstance(max_display, int) or max_display < 1:
        raise ValueError("max_display must be a positive integer.")


@dataclass
class TreeExplanation:
    """Additive contributions indexed by observation and fitted design column."""

    values: pd.DataFrame
    features: pd.DataFrame
    base_value: float
    output: pd.Series
    target_class: object
    unit: str
    model: str

    @property
    def importance(self) -> pd.Series:
        return self.values.abs().mean().sort_values(ascending=False).rename("mean_absolute_shap")

    def beeswarm(self, *, max_display=16, ax=None):
        """Plot signed effects with deterministic stacking within horizontal bins."""
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        _limit(max_display)
        order = self.importance.head(max_display).index[::-1]
        ax = _axis(ax, (8, max(3.4, 0.44 * len(order) + 1.4)))
        for y, name in enumerate(order):
            x = self.values[name].to_numpy()
            feature = self.features[name].to_numpy()
            lo, hi = np.asarray(np.percentile(feature, [5, 95]))
            color = np.clip((feature - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(x), 0.5)
            bins = np.digitize(x, np.linspace(x.min(), x.max(), 40))
            levels = np.zeros(len(x))
            for k in np.unique(bins):
                points = np.flatnonzero(bins == k)
                levels[points] = np.arange(len(points)) - (len(points) - 1) / 2
            jitter = levels / max(1.0, np.max(abs(levels))) * 0.34
            ax.scatter(
                x,
                y + jitter,
                c=color,
                cmap=DIVERGING,
                vmin=0,
                vmax=1,
                alpha=0.8,
                linewidths=0,
                s=17,
            )
        ax.axvline(0, color=COLORS["neutral"], lw=0.9)
        ax.set(
            yticks=range(len(order)),
            yticklabels=list(order),
            xlabel=f"SHAP value ({self.unit})",
            title=f"{self.model} · TreeSHAP",
        )
        bar = ax.figure.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap=DIVERGING), ax=ax, pad=0.02
        )
        bar.set_ticks([0, 1])
        bar.set_ticklabels(["Low", "High"])
        bar.set_label("Feature value")
        return ax

    def waterfall(self, row=0, *, max_display=12, ax=None):
        """Decompose one observation from its reference value to the fitted output."""
        _limit(max_display)
        if isinstance(row, (int, np.integer)):
            values = self.values.iloc[row]
        else:
            values = self.values.loc[row]
        ordered = values.reindex(values.abs().sort_values(ascending=False).index)
        if len(ordered) > max_display:
            head = ordered.iloc[: max_display - 1]
            ordered = pd.concat(
                [
                    head,
                    pd.Series(
                        [ordered.iloc[max_display - 1 :].sum()],
                        index=[f"Other {len(ordered) - max_display + 1} terms"],
                    ),
                ]
            )
        ordered = ordered.iloc[::-1]
        ax = _axis(ax, (8, max(3.2, 0.45 * len(ordered) + 1.5)))
        running = self.base_value
        for i, delta in enumerate(ordered):
            color = COLORS["positive"] if delta >= 0 else COLORS["negative"]
            ax.barh(i, delta, left=running, color=color, height=0.68)
            running += delta
            if i + 1 < len(ordered):
                ax.plot([running] * 2, [i + 0.34, i + 0.66], color=COLORS["neutral"], lw=0.85)
        ax.axvline(self.base_value, color=COLORS["neutral"], ls="--", lw=0.8)
        ax.axvline(running, color=COLORS["ink"], lw=0.8)
        ax.set(
            yticks=range(len(ordered)),
            yticklabels=ordered.index,
            xlabel=f"Reference {self.base_value:.4g} → output {running:.4g} ({self.unit})",
            title=f"{self.model} · {values.name}",
        )
        return ax

    def dependence(self, feature, *, interaction=None, ax=None):
        """Show the fitted-design value against its signed contribution."""
        if feature not in self.values or interaction is not None and interaction not in self.values:
            raise ValueError("Choose an encoded design term from explanation.features.columns.")
        ax = _axis(ax, (6.4, 4.2))
        kwargs = (
            dict(color=COLORS["primary"])
            if interaction is None
            else dict(c=self.features[interaction], cmap=DIVERGING)
        )
        artist = ax.scatter(
            self.features[feature], self.values[feature], alpha=0.75, s=23, **kwargs
        )
        if interaction is not None:
            ax.figure.colorbar(artist, ax=ax, label=interaction)
        ax.axhline(0, color=COLORS["neutral"], lw=0.8, ls="--")
        ax.set(xlabel=feature, ylabel=f"SHAP value ({self.unit})", title=self.model)
        return ax


def tree_shap(
    result: Union[Comparison, NativeTrainingResult, ModelBundle, FittedModel],
    data: _InputTable,
    *,
    model: Optional[str] = None,
    target_class: object = None,
) -> TreeExplanation:
    """Compute path-dependent TreeSHAP for a fitted tree model, without refitting.

    The feature matrix uses fitted scaling and one-hot encoding. Contributions
    are per observation, before patient averaging. Booster contributions use
    their raw margin; forest classifications use class probabilities.
    """
    pipeline, config = _pipeline(result, model)
    code, label = _class(pipeline, target_class)
    x = pipeline.transform(data)
    frame = _read(data)
    sample = config.get("sample", config.get("id_col", "ID"))
    if sample in frame:
        keys = _labels(frame[sample])
        if keys.isna().any() or keys.duplicated().any():
            raise ValueError("Use unique sample IDs to label per-observation SHAP values.")
        x.index = keys
    elif isinstance(data, pd.DataFrame) and data.index.is_unique:
        x.index = data.index
    effects, baseline, output, unit = tree_contributions(pipeline, x, code)
    return TreeExplanation(
        pd.DataFrame(effects, index=x.index, columns=x.columns),
        x,
        baseline,
        pd.Series(output, index=x.index, name=unit),
        label,
        unit,
        pipeline.name,
    )


def _identified(result, data, model):
    pipeline, config = _pipeline(result, model)
    if not all(key in config for key in ("patient", "sample", "outcome")):
        raise ValueError("Use an ml.Comparison for patient-level effect analysis.")
    frame = _read(data)
    identifiers(frame, config)
    protocol = measurement_protocol(data)
    if protocol is not None:
        frame.attrs["input_protocol"] = protocol
    return pipeline, config, frame


def _blocks(patients: pd.Series) -> list[np.ndarray]:
    sizes: dict[int, list[np.ndarray]] = {}
    for group in patients.groupby(patients, sort=True).indices.values():
        sizes.setdefault(len(group), []).append(group)
    movable = [np.asarray(group) for group in sizes.values() if len(group) > 1]
    if not movable:
        raise ValueError("Need at least two patients with equal observation counts to permute.")
    return movable


def permutation_importance(
    result: Comparison,
    data: _InputTable,
    *,
    model: Optional[str] = None,
    features: Optional[Iterable[str]] = None,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Permute each raw predictor between patient blocks with equal sample counts.

    Supply one labeled evaluation group. The loss in patient-level discrimination
    or increase in RMSE is averaged over independent patient-block permutations.
    """
    pipeline, config, frame = _identified(result, data, model)
    if not isinstance(n_repeats, int) or n_repeats < 1:
        raise ValueError("n_repeats must be positive.")
    target = config["outcome"]
    if target not in frame:
        raise ValueError("Permutation importance requires observed evaluation outcomes.")
    if config["split"] in frame and frame[config["split"]].nunique(dropna=False) > 1:
        raise ValueError("Supply one evaluation cohort at a time.")
    if isinstance(features, str):
        features = [features]
    names = pipeline.features if features is None else list(features)
    if not names or not set(names).issubset(pipeline.features) or len(set(names)) != len(names):
        raise ValueError("Select distinct fitted raw feature names.")
    frame = frame.sort_values(
        list(dict.fromkeys([config["patient"], config["sample"]]))
    ).reset_index(drop=True)
    patients = frame[config["patient"]]
    y = _numeric(frame[target]) if pipeline.task == "regression" else _labels(frame[target])
    if y.isna().any() or y.groupby(patients).nunique().gt(1).any():
        raise ValueError("Evaluation requires a complete, consistent outcome per patient.")
    if pipeline.classes:
        y = y.map({label: i for i, label in enumerate(pipeline.classes)})
        if y.isna().any():
            raise ValueError("Unknown class in evaluation records.")

    def score():
        predictions = patient_predictions(
            patients, pipeline.predict(frame), config, pipeline.name, outcome=y
        )
        return objective(predictions, config)

    reference = score()
    direction = -1 if pipeline.task == "regression" else 1
    blocks = _blocks(patients)
    count = sum(group.size for group in blocks)
    records = []
    for name in names:
        rng = np.random.default_rng(seed)
        values = frame[name].to_numpy(copy=True)
        contributions = []
        for _ in range(n_repeats):
            permuted = values.copy()
            for group in blocks:
                permuted[group] = values[group[rng.permutation(len(group))]]
            frame[name] = permuted
            contributions.append(direction * (reference - score()))
        frame[name] = values
        records.append(
            dict(
                feature=name,
                mean_drop=np.mean(contributions),
                std_drop=np.std(contributions),
                baseline=reference,
                metric=METRICS[pipeline.task],
                n_repeats=n_repeats,
                permutable_rows=count,
                n_rows=len(frame),
            )
        )
    return pd.DataFrame(records).sort_values("mean_drop", ascending=False).reset_index(drop=True)


@dataclass
class EffectCurve:
    """Averaged partial dependence and each patient's conditional response curve."""

    feature: str
    pdp: pd.DataFrame
    ice: pd.DataFrame
    unit: str
    model: str

    def plot(self, *, ax=None, show_ice=True):
        ax = _axis(ax, (6.4, 4.2))
        x = self.pdp.value.to_numpy()
        if show_ice:
            ax.plot(
                x,
                self.ice.to_numpy().T,
                color=COLORS["neutral"],
                lw=0.7,
                alpha=min(0.35, 10 / max(len(self.ice), 1)),
            )
        ax.plot(x, self.pdp["mean"], color=COLORS["primary"], lw=2.4, label="Partial dependence")
        ax.set(title=self.model, xlabel=self.feature, ylabel=self.unit)
        ax.legend(frameon=False)
        return ax


def partial_dependence(
    result: Comparison,
    data: _InputTable,
    feature: str,
    *,
    grid: Optional[Union[Sequence[float], np.ndarray]] = None,
    model: Optional[str] = None,
    target_class: object = None,
) -> EffectCurve:
    """Vary a raw numeric input and average other measurements within patients first."""
    pipeline, config, frame = _identified(result, data, model)
    if feature not in pipeline.features or feature in config["categorical"]:
        raise ValueError("Select a retained numeric predictor for partial dependence.")
    code, label = _class(pipeline, target_class)
    if grid is None:
        observed = _numeric(frame[feature]).dropna()
        if observed.empty:
            raise ValueError("Specify a grid for a predictor with no observed values.")
        grid = np.unique(np.quantile(observed, np.linspace(0.05, 0.95, 21)))
    points = np.asarray(grid, dtype=float)
    if (
        points.ndim != 1
        or not len(points)
        or not np.isfinite(points).all()
        or np.any(np.diff(points) <= 0)
    ):
        raise ValueError("Grid values must be finite, distinct and increasing.")
    curves = {}
    for value in points:
        frame[feature] = value
        prediction = pipeline.predict(frame)
        scores = prediction[:, code] if pipeline.classes else prediction
        curves[value] = pd.Series(scores).groupby(frame[config["patient"]], sort=False).mean()
    ice_frame = pd.DataFrame(curves)
    pdp = pd.DataFrame(
        dict(
            value=points,
            mean=ice_frame.mean().values,
            q10=ice_frame.quantile(0.1).values,
            q90=ice_frame.quantile(0.9).values,
            n_patients=len(ice_frame),
        )
    )
    unit = f"P({label})" if pipeline.classes else "Prediction"
    return EffectCurve(feature, pdp, ice_frame, unit, pipeline.name)


def ice(result: Comparison, data: _InputTable, feature: str, **options: Any) -> pd.DataFrame:
    """Return a patient-by-grid ICE table for the same fitted model."""
    return partial_dependence(result, data, feature, **options).ice
