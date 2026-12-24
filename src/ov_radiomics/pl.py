"""Research figures with an axes-first interface and context-local styling."""

from contextlib import contextmanager
from contextvars import ContextVar
from statistics import NormalDist

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import is_color_like

from . import plotting
from ._style import CATEGORICAL, COLORS, DIVERGING, SEQUENTIAL, style_axes
from ._validation import probabilities, verified_index
from .metrics import _curve, decision_curve

_DEFAULT = (CATEGORICAL, 10, 110)
_STYLE: ContextVar[tuple[tuple[object, ...], float, float]] = ContextVar(
    "radiomics_style", default=_DEFAULT
)


def set_style(*, palette="radiomics", font_size: float = 10, dpi: float = 110):
    """Set defaults for this context without mutating matplotlib.rcParams."""
    colors = CATEGORICAL if isinstance(palette, str) and palette == "radiomics" else palette
    if isinstance(colors, str) or not len(colors) or not all(is_color_like(c) for c in colors):
        raise ValueError("Choose radiomics or a sequence of Matplotlib colors.")
    if not (np.isfinite(font_size) and np.isfinite(dpi) and font_size > 0 and dpi > 0):
        raise ValueError("Use positive finite font size and DPI.")
    return _STYLE.set((tuple(colors), float(font_size), float(dpi)))


@contextmanager
def style(**kwargs):
    """Temporarily style a group of figures, restoring the previous settings on exit."""
    token = set_style(**kwargs)
    try:
        yield
    finally:
        _STYLE.reset(token)


def _axes(ax, size=(6.4, 4.6), projection=None):
    if ax is None:
        _, ax = plt.subplots(
            figsize=size,
            dpi=_STYLE.get()[2],
            constrained_layout=True,
            subplot_kw={"projection": projection} if projection else {},
        )
    if not projection:
        style_axes(ax)
    ax.set_prop_cycle(color=_STYLE.get()[0])
    return ax


def _format(ax):
    _, size, _ = _STYLE.get()
    ax.tick_params(labelsize=size * 0.9)
    ax.xaxis.label.set_fontsize(size)
    ax.yaxis.label.set_fontsize(size)
    ax.title.set_fontsize(size * 1.15)
    if ax.get_legend():
        for text in ax.get_legend().get_texts():
            text.set_fontsize(size * 0.85)
    return ax


def _color(i):
    palette = _STYLE.get()[0]
    return palette[i % len(palette)]


def _binary(result, group=None, target_class=None):
    if hasattr(result, "_view"):
        return result._view(group, target_class)
    if hasattr(result, "patient_scores"):
        if target_class is None:
            return result.patient_scores() if group is None else result.patient_scores(group)
        return result.patient_scores(group, target_class=target_class)
    if isinstance(result, tuple) and len(result) == 2:
        y, raw = result
        frame = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(plotting._scores(raw))
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Provide at least one uniquely named prediction column.")
        for col in frame:
            truth, _ = probabilities(y, frame[col])
        return pd.Series(truth, index=frame.index), frame
    data = result.predictions
    if "Logistic" in data and "RandomForest" in data:
        selected = data.loc[data.stage == ("holdout" if group is None else group)]
        if selected.empty:
            raise ValueError("Choose holdout or oof.")
        selected = verified_index(selected, "patient_id")
        return selected.outcome, selected[["Logistic", "RandomForest"]]
    raise ValueError("Pass a fitted binary study, ML comparison, or (0/1 outcomes, scores).")


def _band(y, p, draws, confidence, seed):
    if not (0 < confidence < 1 and type(draws) is int and draws >= 2):
        raise ValueError("Use at least two bootstrap draws and confidence in (0,1).")
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if min(len(positive), len(negative)) < 2:
        raise ValueError("ROC intervals require at least two observations per class.")
    curves = []
    for _ in range(draws):
        idx = np.concatenate([rng.choice(part, len(part)) for part in (positive, negative)])
        curve = _curve("roc_curve", y=y[idx], scores=p[idx])
        # Interpolate at the top of vertical ROC segments, including tied scores.
        fpr = np.asarray(curve["false_positive_rate"])
        tpr = np.asarray(curve["true_positive_rate"])
        curves.append(np.interp(grid, fpr, tpr))
    alpha = (1 - confidence) / 2
    return grid, *np.quantile(curves, [alpha, 1 - alpha], axis=0)


def roc(result, *, group=None, target_class=None, bootstrap=0, confidence=0.95, seed=42, ax=None):
    """ROC and optional pointwise stratified bootstrap intervals on paired patient rows."""
    y, scores = _binary(result, group, target_class)
    ax = plotting.plot_roc(
        y, scores, ax=_axes(ax), palette=[_color(i) for i in range(scores.shape[1])]
    )
    if bootstrap:
        for i, name in enumerate(scores):
            truth, p = probabilities(y, scores[name])
            x, lo, hi = _band(truth, p, bootstrap, confidence, seed)
            ax.fill_between(x, lo, hi, alpha=0.13, color=_color(i))
    return _format(ax)


def pr(result, *, group=None, target_class=None, ax=None):
    """Precision-recall curves with the prevalence and average precision."""
    y, scores = _binary(result, group, target_class)
    ax = _axes(ax)
    for i, name in enumerate(scores):
        truth, p = probabilities(y, scores[name])
        curve = _curve("precision_recall_curve", y=truth, scores=p)
        ax.step(
            curve["recall"],
            curve["precision"],
            # Recall is descending. AP assigns precision[i] to the next interval.
            where="post",
            color=_color(i),
            label=f"{name} · AP {curve['average_precision']:.3f}",
        )
    ax.axhline(float(np.mean(truth)), ls="--", lw=1, color=COLORS["neutral"], label="Prevalence")
    ax.set(
        xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title="Precision–recall"
    )
    ax.legend(frameon=False)
    return _format(ax)


def calibration(result, *, group=None, target_class=None, bins=8, confidence=0.95, ax=None):
    """Calibration with Wilson intervals for observed event rates; equal scores stay together."""
    if type(bins) is not int or bins < 2 or not 0 < confidence < 1:
        raise ValueError("Use at least two bins and confidence in (0,1).")
    y, scores = _binary(result, group, target_class)
    ax = _axes(ax)
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    for i, name in enumerate(scores):
        truth, p = probabilities(y, scores[name])
        cuts = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
        labels = np.searchsorted(cuts, p, side="left")
        values = []
        for b in np.unique(labels):
            use = labels == b
            n = use.sum()
            rate = truth[use].mean()
            center = (rate + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            values.append(
                [p[use].mean(), rate, max(rate - center + half, 0), max(center + half - rate, 0)]
            )
        x, rate, low, high = np.array(values).T
        ax.fill_between(x, rate - low, rate + high, color=_color(i), alpha=0.08)
        ax.errorbar(x, rate, yerr=[low, high], label=name, fmt="o-", capsize=2.5, color=_color(i))
    ax.plot([0, 1], [0, 1], "--", color=COLORS["neutral"], lw=1)
    ax.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        title="Calibration",
        xlabel="Mean predicted probability",
        ylabel="Observed fraction",
    )
    ax.legend(frameon=False)
    return _format(ax)


def dca(result, *, group=None, target_class=None, thresholds=None, ax=None, ylim=None):
    y, scores = _binary(result, group, target_class)
    curve = decision_curve(y, scores, thresholds=thresholds, backend="rust")
    return _format(plotting.plot_dca(curve, ax=_axes(ax), ylim=ylim))


def site_roc(result, *, bootstrap=0, seed=42):
    """Facets share the same model colors. Single-class centers show counts."""
    data = result.predictions.query("stage == 'holdout'")
    if "center" not in data or data.center.isna().any() or data.empty:
        raise ValueError("A binary study with declared holdout centers is required.")
    sites = sorted(data.center.unique())
    cols = min(3, len(sites))
    rows = (len(sites) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.4 * cols, 4 * rows),
        squeeze=False,
        constrained_layout=True,
        dpi=_STYLE.get()[2],
    )
    for ax, site in zip(axes.flat, sites):
        sub = verified_index(data.loc[data.center == site], "patient_id")
        if sub.outcome.nunique() == 2:
            n = min(sub.outcome.value_counts())
            roc(
                (sub.outcome, sub[["Logistic", "RandomForest"]]),
                bootstrap=bootstrap if n >= 2 else 0,
                seed=seed,
                ax=ax,
            )
        else:
            ax.text(0.5, 0.5, "One outcome class", ha="center", transform=ax.transAxes)
        ax.set_title(f"{site}  ·  {len(sub)} patients")
    for ax in list(axes.flat)[len(sites) :]:
        ax.set_visible(False)
    return fig


def _metric_frame(result, metrics, group):
    frame = result.metrics
    if "stage" in frame:
        frame = frame.loc[frame.stage == "holdout"]
    if group is not None:
        frame = frame.loc[frame.group == group]
    if frame.empty or frame.model.duplicated().any():
        raise ValueError("Select a single holdout group with one row per model.")
    return frame.set_index("model")[list(metrics)].astype(float)


def heatmap(
    result,
    *,
    metrics=("auc", "accuracy", "sensitivity", "specificity", "brier"),
    group=None,
    ax=None,
):
    frame = _metric_frame(result, metrics, group)
    ax = _axes(ax, (7.2, max(3, 0.55 * len(frame) + 1.8)))
    ax.grid(False)
    im = ax.imshow(frame.to_numpy(), cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(np.arange(len(frame.columns)), frame.columns, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(frame)), frame.index)
    for (i, j), v in np.ndenumerate(frame.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.3f}" if np.isfinite(v) else "—",
            ha="center",
            va="center",
            color="white" if im.norm(v) > 0.6 else COLORS["ink"],
        )
    ax.set_title("Holdout metrics")
    return _format(ax)


def radar(
    result, *, metrics=("auc", "accuracy", "sensitivity", "specificity", "f1"), group=None, ax=None
):
    values = _metric_frame(result, metrics, group)
    if (
        len(metrics) < 3
        or not np.isfinite(values).all().all()
        or not ((values >= 0) & (values <= 1)).all().all()
    ):
        raise ValueError("Choose at least three finite scores in [0, 1].")
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    ax = _axes(ax, (6.5, 5.3), "polar")
    if ax.name != "polar":
        raise ValueError("A radar chart requires a polar axis.")
    for i, (name, row) in enumerate(values.iterrows()):
        ax.plot(
            np.r_[angles, angles[0]], np.r_[row.values, row.iloc[0]], label=name, color=_color(i)
        )
    ax.set_xticks(angles, metrics)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1.06), frameon=False)
    return _format(ax)


def forest(result, *, ax=None):
    """ICC, adjusted odds ratios or Cox hazard ratios with their stored intervals."""
    if isinstance(result, pd.DataFrame):
        frame = result
    elif hasattr(getattr(result, "model", None), "effects"):
        frame = result.model.effects
    else:
        frame = result.tables["odds_ratios"]
    if "hazard_ratio" in frame:
        value, lo, hi, base, title = "hazard_ratio", "lower_95", "upper_95", 1, "Hazard ratio"
    elif "odds_ratio" in frame:
        value, lo, hi, base, title = "odds_ratio", "ci_low", "ci_high", 1, "Odds ratio"
    elif "estimate" in frame:
        value, lo, hi, base, title = "estimate", "ci_low", "ci_high", 0, "ICC"
    else:
        raise ValueError("A fitted model with estimable intervals or an ICC table is required.")
    frame = frame.loc[frame[value].notna()].copy()
    if frame.empty:
        raise ValueError("No estimable rows.")
    ax = _axes(ax, (7.5, max(3, 0.45 * len(frame) + 1.7)))
    y = np.arange(len(frame))
    labels = frame.feature.astype(str)
    if "level" in frame:
        labels = labels + frame.level.map(lambda level: "" if pd.isna(level) else f" = {level}")
    ax.grid(False)
    ax.hlines(y, frame[lo], frame[hi], color=_color(0), linewidth=1.7)
    ax.scatter(frame[value], y, c=_color(0), s=30, zorder=3)
    ax.set_yticks(y, labels)
    ax.axvline(base, ls="--", color=COLORS["neutral"], lw=1)
    ax.invert_yaxis()
    if base == 1:
        ax.set_xscale("log")
    ax.set(xlabel=title, title=title + " and confidence interval")
    return _format(ax)


def stability(result, *, matrix=False, top=24, ax=None):
    """Show per-fold inclusion or the fraction of development fits selecting each variable."""
    table = result if isinstance(result, pd.DataFrame) else result.selection_stability
    table = table.sort_values("frequency", ascending=False).head(top)
    ax = _axes(ax, (8, max(3, 0.34 * len(table) + 1.6)))
    if matrix:
        cells = table.filter(regex="^repeat_")
        if cells.empty:
            raise ValueError("Supply the repeated-fold table from evaluation.stability.")
        ax.grid(False)
        ax.imshow(cells, cmap=SEQUENTIAL, aspect="auto", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(np.arange(len(cells.columns)), np.arange(1, len(cells.columns) + 1))
        ax.set_xlabel("Development fold")
    else:
        ax.barh(np.arange(len(table)), table.frequency, color=_color(0))
        ax.set(xlim=(0, 1), xlabel="Selection frequency")
    ax.set_yticks(np.arange(len(table)), table.feature)
    ax.invert_yaxis()
    return _format(ax)


def raincloud(scores, groups, *, seed=42, ax=None):
    """Show the distribution, individual observations and median of a risk score."""
    if (
        isinstance(scores, pd.Series)
        and isinstance(groups, pd.Series)
        and not scores.index.equals(groups.index)
    ):
        raise ValueError("Scores and groups must be aligned.")
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    if (
        scores.ndim != 1
        or groups.shape != scores.shape
        or not np.isfinite(scores).all()
        or pd.isna(groups).any()
        or not len(scores)
    ):
        raise ValueError("Supply aligned finite scores and nonmissing groups.")
    unique = pd.unique(groups)
    ax = _axes(ax)
    rng = np.random.default_rng(seed)
    for i, name in enumerate(unique):
        values = scores[groups == name]
        if len(values) > 1 and np.ptp(values) > 0:
            violin = ax.violinplot(values, positions=[i], showextrema=False, widths=0.8)["bodies"][
                0
            ]
            vertices = violin.get_paths()[0].vertices
            vertices[:, 0] = np.minimum(vertices[:, 0], i)
            violin.set_facecolor(_color(i))
        ax.scatter(
            i + rng.uniform(0.05, 0.29, len(values)), values, color=_color(i), s=10, alpha=0.55
        )
        ax.hlines(np.median(values), i - 0.18, i + 0.18, color=COLORS["ink"], linewidth=2.3)
    ax.set_xticks(np.arange(len(unique)), unique)
    ax.set(ylabel="Risk score", title="Risk score distribution")
    return _format(ax)


def waterfall(scores, *, baseline=0.0, ax=None):
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not np.isfinite(baseline)
    ):
        raise ValueError("Supply finite one-dimensional scores and a finite baseline.")
    changes = np.sort(values) - baseline
    ax = _axes(ax, (8, 4))
    ax.bar(
        np.arange(len(values)),
        changes,
        width=0.94,
        color=np.where(changes >= 0, _color(1), _color(0)),
    )
    ax.axhline(0, color=COLORS["neutral"], lw=0.8)
    ax.set(xlabel="Ordered patients", ylabel="Score minus baseline", title="Risk scores")
    return _format(ax)


def nomogram(result, *, page: int = 1):
    """Display the fitted Logistic or Cox points scale without refitting."""
    if hasattr(result, "tables") and "nomogram" in result.tables:
        from ._study_report import _nomogram as logistic_nomogram

        pages = logistic_nomogram(None, result.model, result.tables["nomogram"])
        if type(page) is not int or not 1 <= page <= len(pages):
            raise ValueError("Unknown nomogram page.")
        return pages[page - 1]
    if hasattr(getattr(result, "model", None), "effects"):
        from ._survival_report import _nomogram as survival_nomogram

        ax = survival_nomogram(result, None)
        if ax is False:
            raise ValueError("No nonzero survival effect to plot.")
        return ax
    return plotting.plot_nomogram(result)


def survival(result, *, feature_set=None, model=None, split=None):
    """Show the original KM panels, or use the stored curves of one model comparison."""
    from ._survival_report import _km_figure

    if hasattr(result, "model") and hasattr(result, "km"):
        if any(x is not None for x in (feature_set, model, split)):
            raise ValueError("Use feature_set, model and split for survival comparisons only.")
        return _km_figure(result, None)
    if "km" not in getattr(result, "tables", {}):
        raise ValueError("A survival study with saved Kaplan-Meier curves is required.")
    values = result.tables["km"]
    for column, key in (("feature_set", feature_set), ("model", model), ("split", split)):
        if key is not None:
            values = values.loc[values[column] == key]
    if values.empty:
        raise ValueError("No survival curves for the chosen feature set, model and split.")
    groups = list(values.groupby(["feature_set", "model", "split"], sort=False))
    cols = min(len(groups), 3)
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, squeeze=False, figsize=(4.7 * cols, 3.8 * rows), constrained_layout=True
    )
    for ax, ((name, method, role), part) in zip(axes.flat, groups):
        for i, (stratum, g) in enumerate(part.groupby("group", sort=True)):
            g = g.sort_values("time")
            ax.step(
                np.r_[0, g.time],
                np.r_[1, g.survival],
                where="post",
                label=str(stratum),
                color=_color(i),
            )
            marks = g.loc[g.censored > 0]
            ax.plot(marks.time, marks.survival, "+", color=_color(i))
        unit = result.summary.get("survival", result.summary).get("unit", "")
        ax.set(
            xlabel=f"Time ({unit})" if unit else "Time",
            ylabel="Survival",
            title=f"{name} / {method} / {role}",
            ylim=(-0.03, 1.03),
        )
        ax.legend(frameon=False)
        _format(ax)
    for ax in list(axes.flat)[len(groups) :]:
        ax.set_visible(False)
    return fig


def confusion_matrix(
    result, *, model=None, group=None, target_class=None, threshold=None, **options
):
    """Plot one fitted model at its recorded cutoff or an explicit comparison cutoff."""
    truth, scores = _binary(result, group, target_class)
    if model is None:
        if scores.shape[1] != 1:
            raise ValueError(f"Choose one model from {list(scores)}.")
        model = scores.columns[0]
    if model not in scores:
        raise ValueError("Unknown model for this group.")
    if threshold is None:
        metrics = getattr(result, "metrics", None)
        if isinstance(metrics, pd.DataFrame) and "threshold" in metrics:
            limits = metrics.threshold.dropna().unique()
            if len(limits) == 1:
                threshold = float(limits[0])
        if threshold is None:
            threshold = getattr(result, "config", {}).get("threshold", 0.5)
    return plotting.plot_confusion_matrix(truth, scores[model], threshold=threshold, **options)


def residuals(result, *, model=None, group=None, ax=None):
    """Inspect held-out residuals for an identified continuous-outcome comparison."""
    table = getattr(result, "predictions", None)
    if (
        table is None
        or not {"model", "prediction", "y_true", "group"} <= set(table)
        or any(c.startswith("probability::") for c in table)
    ):
        raise ValueError("A regression comparison is required.")
    data = table.loc[table.y_true.notna()]
    if group is not None:
        data = data.loc[data.group == group]
    if data.group.nunique() != 1:
        raise ValueError("Choose one observed regression group.")
    if model is not None:
        data = data.loc[data.model == model]
    if data.empty:
        raise ValueError("No observations for this model.")
    ax = _axes(ax)
    for i, (name, part) in enumerate(data.groupby("model", sort=False)):
        ax.scatter(
            part.prediction, part.y_true - part.prediction, label=name, color=_color(i), alpha=0.8
        )
    ax.axhline(0, color=COLORS["neutral"], linestyle="--")
    ax.set(xlabel="Predicted value", ylabel="Observed minus predicted", title="Residuals")
    ax.legend(frameon=False)
    return _format(ax)


def risk_panel(result, features, *, split=None, patient="patient_id"):
    """Align a feature heatmap and event times with sorted validation Cox scores."""
    label = result.summary["validation"]["label"] if split is None else split
    rows = result.predictions.loc[result.predictions.split == label].sort_values("risk_score")
    if rows.empty or patient not in features or features[patient].duplicated().any():
        raise ValueError("Choose a nonempty split and unique feature rows.")
    matrix = features.set_index(patient).loc[rows.patient_id].to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or matrix.shape[1] == 0:
        raise ValueError("Display complete finite numeric predictors.")
    matrix = (matrix - matrix.mean(axis=0)) / np.where(
        matrix.std(axis=0) > 0, matrix.std(axis=0), 1.0
    )
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(9, 6),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, 1.4]},
        dpi=_STYLE.get()[2],
    )
    x = np.arange(len(rows))
    style_axes(axes[0]).scatter(x, rows.risk_score, c=_color(0), s=10)
    axes[0].set_ylabel("Cox score")
    style_axes(axes[1])
    for i, name in enumerate(["Censored", "Event"]):
        part = rows.event.to_numpy() == i
        axes[1].scatter(x[part], rows.duration.to_numpy()[part], s=16, color=_color(i), label=name)
    axes[1].legend(frameon=False)
    axes[1].set_ylabel(result.summary["unit"])
    heat = axes[2].imshow(
        matrix.T, aspect="auto", cmap=DIVERGING, vmin=-3, vmax=3, interpolation="nearest"
    )
    axes[2].set_yticks(np.arange(matrix.shape[1]), features.drop(columns=patient).columns)
    axes[2].set_xlabel("Patients ordered by risk")
    fig.colorbar(heat, ax=axes[2], label="Display z score")
    return fig


def shap(result, *, ax=None, top=20):
    if hasattr(result, "beeswarm"):
        return result.beeswarm(ax=ax)
    values = result.tables["shap"].filter(regex=r"^shap::").abs().mean().nlargest(top)
    values.index = values.index.map(lambda name: name.removeprefix("shap::"))
    ax = _axes(ax, (7.5, max(3, 0.35 * len(values) + 1.8)))
    ax.barh(values.index[::-1], values.iloc[::-1], color=_color(0))
    ax.set(xlabel="Mean |SHAP| on log odds", title="Holdout feature contributions")
    return _format(ax)


def embedding(data, groups=None, *, method="pca", seed=42, ax=None, **kwargs):
    if method == "umap":
        from ._optional import umap_class

        UMAP = umap_class()

        coords = UMAP(n_components=2, random_state=seed, **kwargs).fit_transform(data)
    elif method == "pca":
        x = np.asarray(data, dtype=float)
        if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
            raise ValueError("PCA needs two or more rows and columns with finite values.")
        x = x - x.mean(axis=0)
        coords = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
    else:
        return plotting.plot_embedding(
            data, groups, method=method, ax=ax, random_state=seed, **kwargs
        )
    ax = _axes(ax)
    if groups is None:
        ax.scatter(*coords.T, color=_color(0), s=16)
    else:
        labels = np.asarray(groups)
        if len(labels) != len(coords) or pd.isna(labels).any():
            raise ValueError("Embedding groups must align with observations.")
        for i, group in enumerate(pd.unique(labels)):
            ax.scatter(*coords[labels == group].T, color=_color(i), label=group, s=16, alpha=0.8)
        ax.legend(frameon=False)
    ax.set(title=method.upper() + " · exploratory", xlabel="Component 1", ylabel="Component 2")
    return _format(ax)


def panel(plots, *, columns=2, width=5.5, height=4.3):
    """Compose callables accepting ax= into a publication figure."""
    plots = list(plots)
    if not plots or type(columns) is not int or columns < 1:
        raise ValueError("Choose one or more panels and positive columns.")
    columns = min(columns, len(plots))
    rows = (len(plots) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(columns * width, rows * height),
        constrained_layout=True,
        dpi=_STYLE.get()[2],
    )
    for fn, ax in zip(plots, axes.flat):
        fn(ax=ax)
    for ax in list(axes.flat)[len(plots) :]:
        ax.set_visible(False)
    return fig


def distribution(data, feature, *, group=None, bins=20, ax=None):
    """Compare observed distributions with common bin edges and sample counts."""
    ax = _axes(ax)
    frame = data[[feature] + ([group] if group else [])].dropna()
    values = frame[feature].to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Supply a nonempty finite measurement column.")
    edges = np.histogram_bin_edges(values, bins=bins)
    parts = frame.groupby(group, sort=False, observed=True) if group else [("All", frame)]
    for i, (label, rows) in enumerate(parts):
        ax.hist(
            rows[feature].to_numpy(dtype=float),
            bins=edges,
            color=_color(i),
            alpha=0.5,
            label=f"{label} (n={len(rows)})",
        )
    ax.set(xlabel=feature, ylabel="Observations", title="Feature distribution")
    ax.legend(frameon=False)
    return _format(ax)


correlation = plotting.plot_correlation
weights = plotting.plot_feature_weights
lasso_path = plotting.plot_lasso_path
lasso_cv = plotting.plot_lasso_cv
confusion = plotting.plot_confusion_matrix
scores = plotting.plot_prediction_scores
