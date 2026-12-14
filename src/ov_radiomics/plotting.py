"""Matplotlib/seaborn plots; no file writes or model refits while plotting."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from ._style import CATEGORICAL, COLORS, DIVERGING, SEQUENTIAL, style_axes
from ._validation import probabilities


def expit(value):
    return np.exp(-np.logaddexp(0.0, -np.asarray(value)))


def logit(value):
    value = np.asarray(value)
    return np.log(value) - np.log1p(-value)


def _axis(ax=None, figsize=(6, 4), title=None):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        ax.set_prop_cycle(color=CATEGORICAL)
    if title:
        ax.set_title(title)
    return style_axes(ax)


def _scores(scores):
    return scores if isinstance(scores, (dict, pd.DataFrame)) else {"Model": scores}


def plot_roc(y_true, scores, ax=None, figsize=(6, 5), title="ROC", palette=None, backend="auto"):
    ax = _axis(ax, figsize, title)
    previous = sum(" (AUC=" in line.get_label() for line in ax.lines)
    for i, (name, score) in enumerate(_scores(scores).items()):
        y, p = probabilities(y_true, score)
        from ._backend import resolve_backend
        from ._native_common import request

        if resolve_backend(backend) is None:
            from sklearn.metrics import roc_auc_score, roc_curve

            fpr, tpr, _ = roc_curve(y, p)
            area = roc_auc_score(y, p)
        else:
            curve = request("roc_curve", y=y.tolist(), scores=p.tolist())
            fpr, tpr = curve["false_positive_rate"], curve["true_positive_rate"]
            area = request("binary_metrics", y=y.tolist(), scores=p.tolist(), threshold=0.5)["auc"]
        if palette is None:
            color = CATEGORICAL[(previous + i) % len(CATEGORICAL)]
        else:
            color = palette[name] if isinstance(palette, Mapping) else palette[i]
        ax.plot(fpr, tpr, label=f"{name} (AUC={area:.3f})", color=color, linewidth=2)
    if not any(line.get_label() == "_roc_chance" for line in ax.lines):
        ax.plot([0, 1], [0, 1], "--", color=COLORS["neutral"], linewidth=1, label="_roc_chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False)
    return ax


def plot_calibration(
    y_true,
    scores,
    n_bins=10,
    strategy="quantile",
    ax=None,
    figsize=(6, 5),
    title="Calibration",
    backend="auto",
):
    ax = _axis(ax, figsize, title)
    for i, (name, score) in enumerate(_scores(scores).items()):
        y, p = probabilities(y_true, score)
        from ._backend import resolve_backend
        from ._native_common import request

        if resolve_backend(backend) is None:
            from sklearn.calibration import calibration_curve

            observed, predicted = calibration_curve(y, p, n_bins=n_bins, strategy=strategy)
        else:
            curve = request(
                "calibration_curve",
                y=y.tolist(),
                scores=p.tolist(),
                n_bins=n_bins,
                strategy=strategy,
            )
            observed, predicted = curve["fraction_positive"], curve["mean_predicted"]
        ax.plot(predicted, observed, "o-", label=name, color=CATEGORICAL[i % len(CATEGORICAL)])
    ax.plot([0, 1], [0, 1], "--", color=COLORS["neutral"], linewidth=1)
    ax.set(
        xlabel="Mean predicted probability", ylabel="Observed proportion", xlim=(0, 1), ylim=(0, 1)
    )
    ax.legend(frameon=False)
    return ax


def plot_dca(curve, ax=None, figsize=(6, 5), title="Decision curve", ylim=None):
    ax = _axis(ax, figsize, title)
    i = 0
    for name, group in curve.groupby("model", sort=False):
        if name in ("Treat all", "Treat none"):
            color, line = COLORS["neutral"], "--" if name == "Treat all" else ":"
        else:
            color, line = CATEGORICAL[i % len(CATEGORICAL)], "-"
            i += 1
        ax.plot(group.threshold, group.net_benefit, label=name, color=color, linestyle=line)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit")
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(frameon=False)
    return ax


def plot_confusion_matrix(
    y_true,
    y_score,
    threshold=0.5,
    class_names=("Negative", "Positive"),
    normalize=False,
    ax=None,
    figsize=(5, 4),
    title="Confusion matrix",
    cmap=SEQUENTIAL,
    backend="auto",
):
    y, p = probabilities(y_true, y_score)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    # Counts are returned by the shared core, including its threshold convention.
    from ._backend import resolve_backend
    from ._native_common import request

    if resolve_backend(backend) is None:
        from sklearn.metrics import confusion_matrix

        matrix = confusion_matrix(y, p >= threshold, labels=[0, 1])
    else:
        counts = request("binary_metrics", y=y.tolist(), scores=p.tolist(), threshold=threshold)
        matrix = np.asarray(counts["confusion"]["counts"]).reshape(2, 2)
    if normalize:
        matrix = np.divide(
            matrix,
            matrix.sum(axis=1, keepdims=True),
            out=np.zeros_like(matrix, dtype=float),
            where=matrix.sum(axis=1, keepdims=True) != 0,
        )
    ax = _axis(ax, figsize, title)
    ax.grid(False)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.figure.colorbar(image, ax=ax)
    for i in range(2):
        for j in range(2):
            rgb = image.to_rgba(matrix[i, j])[:3]
            text_color = "white" if np.dot(rgb, [0.299, 0.587, 0.114]) < 0.54 else COLORS["ink"]
            ax.text(
                j,
                i,
                format(matrix[i, j], ".2f" if normalize else "d"),
                ha="center",
                va="center",
                color=text_color,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(class_names)
    ax.set(xlabel="Predicted", ylabel="Observed")
    return ax


def plot_prediction_scores(
    y_true, y_score, threshold=0.5, ax=None, figsize=(8, 4), title="Sample probabilities"
):
    y, p = probabilities(y_true, y_score)
    order = np.argsort(p)
    ax = _axis(ax, figsize, title)
    for cls in (0, 1):
        where = np.flatnonzero(y[order] == cls)
        ax.bar(
            where,
            p[order][where],
            label=f"Class {cls}",
            color=COLORS["positive" if cls else "negative"],
        )
    ax.axhline(threshold, linestyle="--", color=COLORS["neutral"], linewidth=1)
    ax.set(xlabel="Samples sorted by probability", ylabel="Positive probability")
    ax.legend(frameon=False)
    return ax


def plot_correlation(
    correlation,
    cluster=False,
    ax=None,
    figsize=(8, 6),
    cmap=DIVERGING,
    annot=False,
    title="Feature correlation",
):
    import seaborn as sns

    if cluster:
        if ax is not None:
            raise ValueError("Clustered heatmaps own their figure; do not supply ax.")
        grid = sns.clustermap(correlation, cmap=cmap, vmin=-1, vmax=1, figsize=figsize, annot=annot)
        style_axes(grid.ax_heatmap).grid(False)
        grid.fig.suptitle(title, color=COLORS["ink"], fontweight="semibold")
        return grid
    ax = _axis(ax, figsize, title)
    ax.grid(False)
    sns.heatmap(correlation, vmin=-1, vmax=1, cmap=cmap, annot=annot, ax=ax)
    return ax


def plot_lasso_path(selector, ax=None, figsize=(7, 5), title="LASSO coefficient path"):
    if selector.lasso_path_ is None:
        raise ValueError("Selector has no fitted LASSO path.")
    ax = _axis(ax, figsize, title)
    path = selector.lasso_path_
    for i, coefficients in enumerate(np.atleast_2d(path["coefficients"])):
        ax.semilogx(path["alphas"], coefficients, color=CATEGORICAL[i % len(CATEGORICAL)])
    alpha = selector.alpha_ if hasattr(selector, "alpha_") else selector.lasso_model_.alpha
    ax.axvline(alpha, color=COLORS["neutral"], linestyle="--")
    ax.set(xlabel="Alpha", ylabel="Coefficient")
    return ax


def plot_lasso_cv(selector, ax=None, figsize=(7, 5), title="LASSO CV error"):
    table = selector.lasso_cv_results_
    if table.empty:
        raise ValueError('Fit selector with alpha="cv" first.')
    ax = _axis(ax, figsize, title)
    ax.errorbar(
        table.alpha,
        table.mean_mse,
        yerr=table.std_mse,
        fmt="o-",
        color=COLORS["primary"],
        capsize=3,
    )
    ax.set(xscale="log", xlabel="Alpha", ylabel="MSE (mean +/- fold SD)")
    return ax


def plot_feature_weights(weights, ax=None, figsize=(7, 5), title="Feature weights"):
    weights = pd.Series(weights).sort_values()
    ax = _axis(ax, figsize, title)
    if (weights < 0).any():
        colors = [COLORS["negative"] if w < 0 else COLORS["positive"] for w in weights]
    else:
        colors = COLORS["primary"]
    ax.barh(weights.index.astype(str), weights.values, color=colors)
    ax.set_xlabel("Weight / importance")
    return ax


def plot_cv_results(results, ax=None, figsize=(8, 5), title=None, metric=None):
    """Plot supplied fold scores, without fitting or changing patient partitions.

    Native CV tables contain auc, macro_ovr_auc or rmse alongside score. Legacy
    auc tables remain valid; generic score tables need an explicit metric.
    """
    frame = pd.DataFrame(results)
    if frame.empty or "model" not in frame or frame["model"].isna().any():
        raise ValueError("CV results require nonempty identified model rows.")
    candidates = [name for name in ("auc", "macro_ovr_auc", "rmse", "mae", "r2") if name in frame]
    if metric is None:
        if len(candidates) != 1:
            raise ValueError(
                "Declare metric explicitly when the CV table is ambiguous or contains only score."
            )
        metric = candidates[0]
    elif metric not in frame and candidates:
        raise ValueError("Requested metric does not match the recorded CV metric columns.")
    column = metric if metric in frame else "score"
    if column not in frame:
        raise ValueError("The requested CV metric or score column is absent.")
    labels = {
        "auc": "AUC",
        "macro_ovr_auc": "Macro OvR AUC",
        "rmse": "RMSE",
        "mae": "MAE",
        "r2": "R²",
    }
    label = labels.get(metric, str(metric))
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("CV scores must be finite; missing folds cannot be silently dropped.")
    if metric in ("auc", "macro_ovr_auc") and ((values < 0) | (values > 1)).any():
        raise ValueError("AUC fold scores must lie in [0, 1].")
    names = list(pd.unique(frame["model"]))
    groups = [values[(frame["model"] == name).to_numpy()] for name in names]
    ax = _axis(ax, figsize, title or "Cross-validation " + label)
    positions = np.arange(len(names))
    boxes = ax.boxplot(
        groups,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        boxprops={"edgecolor": COLORS["neutral"]},
        medianprops={"color": COLORS["ink"]},
        whiskerprops={"color": COLORS["neutral"]},
        capprops={"color": COLORS["neutral"]},
    )
    for position, group in zip(positions, groups):
        color = CATEGORICAL[position % len(CATEGORICAL)]
        boxes["boxes"][position].set_facecolor(color)
        boxes["boxes"][position].set_alpha(0.32)
        offset = np.linspace(-0.08, 0.08, len(group)) if len(group) > 1 else np.zeros(1)
        ax.scatter(position + offset, group, color=color, s=18, zorder=3)
    ax.set_xticks(positions, labels=[str(name) for name in names])
    ax.set(xlabel="Model", ylabel=label)
    if metric in ("auc", "macro_ovr_auc"):
        ax.set_ylim(0, 1)
    return ax


def plot_metrics(metrics, metric="auc", kind="bar", ax=None, figsize=(8, 5), title=None):
    import seaborn as sns

    ax = _axis(ax, figsize, title or metric)
    if kind not in ("bar", "line"):
        raise ValueError("kind must be bar or line.")
    function = sns.barplot if kind == "bar" else sns.lineplot
    if "group" in metrics:
        group = pd.Series(metrics["group"])
        groups = (
            group.cat.categories
            if isinstance(group.dtype, pd.CategoricalDtype)
            else pd.unique(group.dropna())
        )
        palette = {name: CATEGORICAL[i % len(CATEGORICAL)] for i, name in enumerate(groups)}
        function(data=metrics, x="model", y=metric, hue="group", palette=palette, ax=ax)
    else:
        function(data=metrics, x="model", y=metric, color=COLORS["primary"], ax=ax)
    return ax


def plot_feature_summary(
    features, kind="bar", ax=None, figsize=(7, 5), title="Radiomics feature families"
):
    columns = list(features.columns) if isinstance(features, pd.DataFrame) else list(features)
    counts = pd.Series(
        [
            c.split("_")[-2]
            for c in columns
            if len(c.split("_")) >= 3 and not c.startswith("diagnostics_")
        ]
    ).value_counts()
    ax = _axis(ax, figsize, title)
    if kind == "pie":
        ax.grid(False)
        ax.pie(counts, labels=counts.index, autopct="%.1f%%", colors=CATEGORICAL)
    elif kind == "bar":
        ax.bar(counts.index, counts.values, color=CATEGORICAL)
        ax.set_ylabel("Feature count")
    else:
        raise ValueError("kind must be bar or pie.")
    return ax


def plot_feature_pvalues(table, ax=None, figsize=(9, 5), title="Univariate feature p-values"):
    import seaborn as sns

    frame = table.copy()
    frame["family"] = frame.feature.map(
        lambda name: name.split("_")[-2] if len(name.split("_")) >= 3 else "other"
    )
    ax = _axis(ax, figsize, title)
    sns.violinplot(data=frame, x="family", y="p_value", cut=0, color=COLORS["primary"], ax=ax)
    sns.stripplot(data=frame, x="family", y="p_value", color=COLORS["ink"], ax=ax)
    return ax


def plot_embedding(X, y=None, method="pca", random_state=0, ax=None, figsize=(6, 5), **params):
    """Exploratory embedding only; never a model validation statistic."""
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.manifold import MDS, TSNE, Isomap, LocallyLinearEmbedding, SpectralEmbedding
    from sklearn.random_projection import GaussianRandomProjection

    factories = {
        "pca": PCA,
        "svd": TruncatedSVD,
        "tsne": TSNE,
        "isomap": Isomap,
        "mds": MDS,
        "lle": LocallyLinearEmbedding,
        "spectral": SpectralEmbedding,
        "random_projection": GaussianRandomProjection,
    }
    if method not in factories:
        raise ValueError(f"Unknown embedding; choose from {list(factories)}.")
    estimator = factories[method](n_components=2, **params)
    if "random_state" in estimator.get_params():
        estimator.set_params(random_state=random_state)
    coordinates = estimator.fit_transform(X)
    ax = _axis(ax, figsize, method.upper() + " (exploratory)")
    if y is None:
        ax.scatter(coordinates[:, 0], coordinates[:, 1], color=COLORS["primary"])
    else:
        codes, levels = pd.factorize(pd.Series(y), sort=True)
        if len(codes) != len(coordinates):
            raise ValueError("Embedding labels must match the number of samples.")
        group_colors = [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(levels))]
        cmap = ListedColormap([COLORS["neutral"], *group_colors])
        norm = BoundaryNorm(np.arange(-1.5, len(levels) + 0.5), cmap.N)
        ax.scatter(coordinates[:, 0], coordinates[:, 1], c=codes, cmap=cmap, norm=norm)
        legend = list(zip(levels, group_colors))
        if (codes == -1).any():
            legend.append(("Missing", COLORS["neutral"]))
        ax.legend(
            handles=[
                Line2D([], [], marker="o", linestyle="none", color=color, label=str(label))
                for label, color in legend
            ],
            frameon=False,
        )
    ax.set(xlabel="Component 1", ylabel="Component 2")
    return ax


def plot_learning_curve(
    estimator,
    X,
    y,
    cv=5,
    train_sizes=None,
    scoring="roc_auc",
    random_state=0,
    ax=None,
    figsize=(7, 5),
):
    """Use training data and an unfitted full pipeline, including feature selection."""
    from sklearn.model_selection import StratifiedKFold, learning_curve

    sizes, train, valid = learning_curve(
        estimator,
        X,
        y,
        cv=StratifiedKFold(cv, shuffle=True, random_state=random_state),
        train_sizes=np.linspace(0.4, 1, 4) if train_sizes is None else train_sizes,
        scoring=scoring,
        error_score="raise",
        shuffle=True,
        random_state=random_state,
    )
    ax = _axis(ax, figsize, "Learning curve")
    for name, values, color in [
        ("Train", train, COLORS["primary"]),
        ("Validation", valid, COLORS["secondary"]),
    ]:
        ax.errorbar(
            sizes, values.mean(axis=1), yerr=values.std(axis=1), label=name, color=color, capsize=3
        )
    ax.set(xlabel="Training samples", ylabel=scoring)
    ax.legend(frameon=False)
    return ax


def plot_nomogram(fusion, risk_ticks=None, figsize=(10, 6), dpi=100):
    """Additive points for binary Logistic probability fusion, native or legacy.

    Accept a native FusionResult, a loaded fusion ModelBundle, or the legacy
    Python result. Weighted/multiclass fusion and feature pipelines are outside
    this binary probability-axis definition. No fitting occurs here.
    """
    from ._types import ModelBundle

    model = fusion if isinstance(fusion, ModelBundle) else fusion.model
    if isinstance(model, ModelBundle):
        payload = model.to_dict()
        manifest, fitted = payload["manifest"], payload["fitted"]
        meta = fitted.get("meta_model")
        if (
            manifest["task"] != "binary"
            or manifest["training_configuration"].get("model_kind") != "fusion"
            or not isinstance(meta, dict)
            or meta.get("state", {}).get("kind") != "logistic"
        ):
            raise ValueError(
                "Nomogram requires binary Logistic probability fusion; weighted/multiclass fusion"
                " and feature pipelines are unsupported."
            )
        state = meta["state"]
        coefficients = np.asarray(state["coefficients"]["values"], dtype=float)
        intercepts = state["intercepts"]
        if len(intercepts) != 1 or state["coefficients"]["rows"] != 1:
            raise ValueError("Expected one binary fusion logit.")
        intercept = float(intercepts[0])
        score_columns = fitted["meta_feature_names"]
    else:
        coefficients = np.asarray(model.coef_).reshape(-1)
        intercept = float(model.intercept_[0])
        score_columns = fusion.score_columns
    if (
        len(coefficients) != len(score_columns)
        or not np.any(coefficients)
        or not np.isfinite(coefficients).all()
        or not np.isfinite(intercept)
    ):
        raise ValueError("Expected a nonconstant binary logistic fusion model.")
    unit = max(abs(coefficients)) / 100
    baseline = float(intercept + np.minimum(coefficients, 0).sum())
    maximum = float(abs(coefficients).sum() / unit)
    if risk_ticks is None:
        risk_ticks = expit(np.linspace(baseline, baseline + maximum * unit, 5))
    risk_ticks = np.asarray(risk_ticks, dtype=float)
    if not np.isfinite(risk_ticks).all() or ((risk_ticks <= 0) | (risk_ticks >= 1)).any():
        raise ValueError("Risk ticks must lie strictly between 0 and 1.")
    fig, axes = plt.subplots(
        len(coefficients) + 3, 1, figsize=figsize, dpi=dpi, constrained_layout=True
    )
    axes[0].plot([0, 100], [0, 0], color=COLORS["ink"])
    axes[0].set_xticks(np.linspace(0, 100, 6))
    axes[0].set(xlim=(0, maximum), yticks=[], ylabel="Points")
    for ax, name, beta in zip(axes[1:-2], score_columns, coefficients):
        values = np.linspace(0, 1, 6)
        points = (beta * values - min(beta, 0)) / unit
        ax.plot([points.min(), points.max()], [0, 0], color=COLORS["primary"])
        ax.set_xticks(points)
        ax.set_xticklabels([f"{v:.1f}" for v in values])
        ax.set(xlim=(0, maximum), yticks=[], ylabel=name)
    axes[-2].plot([0, maximum], [0, 0], color=COLORS["ink"])
    axes[-2].set(xlim=(0, maximum), yticks=[], ylabel="Total points")
    positions = (logit(risk_ticks) - baseline) / unit
    inside = (positions >= 0) & (positions <= maximum)
    axes[-1].plot([0, maximum], [0, 0], color=COLORS["secondary"])
    axes[-1].set_xticks(positions[inside])
    axes[-1].set_xticklabels([f"{p:.2f}" for p in risk_ticks[inside]])
    axes[-1].set(xlim=(0, maximum), yticks=[], ylabel="Risk")
    for ax in axes:
        style_axes(ax).grid(False)
        ax.spines["bottom"].set_position(("data", 0))
        ax.set_ylim(-1, 1)
        for spine in ("left", "right", "top"):
            ax.spines[spine].set_visible(False)
    # Expose the exact conversion for validation and downstream use.
    fig.nomogram_mapping = {
        "baseline_logit": baseline,
        "logit_per_point": unit,
        "max_points": maximum,
    }
    return fig
