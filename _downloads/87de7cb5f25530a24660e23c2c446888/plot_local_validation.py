"""Plot paired model predictions on the recorded same-source validation split."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from ov_radiomics import binary_metrics, plot_roc


def load_predictions(predictions, labels):
    scores = pd.read_csv(predictions, dtype={"ID": str})
    outcomes = pd.read_csv(labels, dtype={"ID": str})
    if outcomes.ID.isna().any() or outcomes.ID.duplicated().any():
        raise ValueError("Expected one outcome per source record.")
    held = outcomes.loc[outcomes.group.eq("val"), ["ID", "label"]]
    if set(held.label) != {0, 1}:
        raise ValueError("The validation split must contain both 0 and 1.")
    if scores.view.isna().any() or scores.view.nunique() == 0 or set(scores.group) != {"val"}:
        raise ValueError("Expected named model views with validation predictions only.")
    for view, rows in scores.groupby("view"):
        if set(rows.ID) != set(held.ID) or rows.ID.duplicated().any():
            raise ValueError(f"Record identities differ from the locked holdout for {view}.")
    if not (np.isfinite(scores.probability) & scores.probability.between(0, 1)).all():
        raise ValueError("Expected finite probabilities in [0, 1].")
    return scores[["ID", "view", "probability"]].merge(held, on="ID", validate="many_to_one")


def make_figure(frame):
    aliases = {
        "native55": "原生 55 项",
        "provided107": "既有 107 项",
        "image": "影像",
        "clinical": "临床",
        "fusion": "联合模型",
    }
    views = sorted(
        frame.view.unique(), key=lambda v: list(aliases).index(v) if v in aliases else len(aliases)
    )
    if len(views) > 4:
        raise ValueError("Use at most four model views per comparison figure.")
    known = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [
        f
        for f in (
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "SimHei",
            "PingFang SC",
        )
        if f in known
    ]
    if not fonts:
        raise ValueError("A Chinese font is required for this Chinese-language figure.")
    with mpl.rc_context(
        {
            "font.family": [fonts[0], "DejaVu Sans"],
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
            "font.size": 10,
            "svg.fonttype": "path",
        }
    ):
        from matplotlib.lines import Line2D
        from matplotlib.ticker import PercentFormatter

        ink, muted, rule, paper = "#24332F", "#576961", "#CFD7CF", "#FCFBF7"
        colors = ("#176854", "#B85736", "#465C94", "#855780")
        strokes = ("-", "--", (0, (3, 2)), ":")
        symbols = ("o", "s", "^", "D")
        fig = plt.figure(figsize=(10.8, 8.6), facecolor=paper)
        left, right = 0.085, 0.94

        def hairline(y, color=rule, width=0.8):
            fig.add_artist(
                Line2D(
                    [left, right], [y, y], transform=fig.transFigure, color=color, linewidth=width
                )
            )

        truth = frame.drop_duplicates("ID").set_index("ID").label
        npos, nneg = int(truth.sum()), int((truth == 0).sum())
        paired = frame.pivot(index="ID", columns="view", values="probability")
        names = {v: aliases.get(v, v) for v in views}
        title = (
            "影像与临床模型比较"
            if set(views) == {"image", "clinical", "fusion"}
            else "影像特征模型比较"
            if set(views) == {"native55", "provided107"}
            else "留出队列的模型比较"
        )
        serif = next(
            (
                font
                for font in ("Source Han Serif SC", "Noto Serif CJK SC", "SimSun")
                if font in known
            ),
            fonts[0],
        )
        hairline(0.951, ink, 1.2)
        fig.text(left, 0.879, title, color=ink, fontsize=31, fontfamily=serif, weight="bold")
        fig.text(left, 0.831, "同来源模拟外部验证", color=muted, fontsize=12)
        fig.text(
            right,
            0.831,
            f"{len(truth)} 条留出记录    /    {npos} 阳性    /    {nneg} 阴性",
            ha="right",
            color=muted,
            fontsize=11,
        )
        hairline(0.803)
        roc, calibration = [fig.add_axes([x, 0.440, 0.322, 0.257]) for x in (0.164, 0.602)]
        plot_roc(
            truth.loc[paired.index],
            {names[v]: paired[v] for v in views},
            palette={names[v]: colors[i] for i, v in enumerate(views)},
            ax=roc,
            backend="rust",
            title="",
        )
        roc.get_legend().remove()
        curves = [line for line in roc.lines if not line.get_label().startswith("_")]
        for i, line in enumerate(curves):
            line.set_linestyle(strokes[i])
            line.set_linewidth(2.7 if i == 0 else 1.7)
        calibration.plot([0, 1], [0, 1], ls=":", color=muted, lw=1)
        headings = ("区分能力", "概率校准")
        stats = []
        for ax, title_, x in zip((roc, calibration), headings, (left, 0.545)):
            fig.text(x, 0.747, title_, fontsize=18, color=ink, fontfamily=serif, weight="bold")
            ax.set_facecolor(paper)
            ax.set(xlim=(-0.015, 1.015), ylim=(-0.025, 1.025))
            ticks = [0, 0.25, 0.5, 0.75, 1.0]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(False)
            ax.grid(axis="y", lw=0.55, color=rule)
            ax.tick_params(length=0, labelsize=8.5, colors=muted, pad=4)
            for side, spine in ax.spines.items():
                spine.set_visible(side in ("left", "bottom"))
                spine.set_color(rule)
            ax.set_axisbelow(True)
        roc.set(xlabel="假阳性率", ylabel="真阳性率")
        calibration.set(xlabel="平均预测概率", ylabel="实际阳性率")
        for ax in (roc, calibration):
            ax.xaxis.label.set(size=10, color=muted)
            ax.yaxis.label.set(size=10, color=muted)
        for i, v in enumerate(views):
            rows = frame.loc[frame.view.eq(v)]
            bins = pd.cut(rows.probability, np.linspace(0, 1, 5), include_lowest=True)
            g = rows.groupby(bins, observed=True).agg(
                x=("probability", "mean"), y=("label", "mean"), n=("ID", "size")
            )
            calibration.plot(g.x, g.y, linestyle=strokes[i], lw=1.4, color=colors[i])
            calibration.scatter(
                g.x,
                g.y,
                s=20 + g.n * 1.9,
                marker=symbols[i],
                color=colors[i],
                edgecolors=paper,
                linewidths=0.75,
                zorder=5 + i,
            )
            tp = int(((rows.label == 1) & (rows.probability >= 0.5)).sum())
            tn = int(((rows.label == 0) & (rows.probability < 0.5)).sum())
            auc = binary_metrics(rows.label, rows.probability, backend="rust").auc
            stats.append(
                (
                    f"{auc:.3f}",
                    f"{tp} / {npos}",
                    f"{tn} / {nneg}",
                    f"{((rows.probability - rows.label) ** 2).mean():.3f}",
                )
            )
        fig.text(left, 0.342, "模型读数", fontsize=18, fontfamily=serif, weight="bold", color=ink)
        fig.text(right, 0.344, "分类阈值  0.50", fontsize=10, ha="right", color=muted)
        xs = (left, 0.44, 0.60, 0.77, right)
        for x, heading in zip(xs, ("模型", "AUC", "检出阳性", "识别阴性", "Brier 分数")):
            fig.text(x, 0.293, heading, ha="left" if x == left else "right", size=10, color=muted)
        hairline(0.275, ink)
        pitch = min(0.052, 0.178 / len(views))
        for i, (v, row) in enumerate(zip(views, stats)):
            y = 0.275 - pitch * (i + 0.53)
            fig.add_artist(
                Line2D(
                    [left, left + 0.034],
                    [y, y],
                    transform=fig.transFigure,
                    color=colors[i],
                    ls=strokes[i],
                    linewidth=2.4,
                )
            )
            fig.add_artist(
                Line2D(
                    [left + 0.017],
                    [y],
                    transform=fig.transFigure,
                    marker=symbols[i],
                    color=colors[i],
                    markersize=5,
                    linestyle="none",
                )
            )
            fig.text(left + 0.047, y, names[v], va="center", fontsize=12, color=ink)
            for x, val in zip(xs[1:], row):
                fig.text(
                    x,
                    y,
                    val,
                    ha="right",
                    va="center",
                    fontsize=13,
                    fontfamily="DejaVu Sans",
                    color=ink,
                )
            hairline(0.275 - pitch * (i + 1))
        fig.text(
            left,
            0.055,
            "校准点按四个等宽概率区间汇总，点面积随记录数增加。",
            fontsize=9,
            color=muted,
        )
        fig.text(right, 0.055, "Brier 分数越低越好。", fontsize=9, ha="right", color=muted)
        return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("predictions", "labels", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    fig = make_figure(load_predictions(args.predictions, args.labels))
    args.output.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "path"}):
        for suffix in ("png", "svg", "pdf"):
            fig.savefig(
                args.output / ("validation." + suffix), dpi=240, facecolor=fig.get_facecolor()
            )
    plt.close(fig)
