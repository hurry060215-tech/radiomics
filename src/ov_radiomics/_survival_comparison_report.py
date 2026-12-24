"""Static comparisons on the common survival holdout with training-only diagnostic plots."""

from html import escape

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure

from ._style import CATEGORICAL, COLORS, style_axes
from ._survival_path import _key
from ._survival_report import _image, _save

_TITLES = {
    "cox": "Cox",
    "lasso": "LASSO-Cox",
    "elastic_net": "Elastic net",
    "rsf": "Survival forest",
    "boosting": "Gradient boosting",
}
_FILES = {
    "metrics": "模型表现",
    "predictions": "逐例预测",
    "exclusions": "排除病例与原因",
    "horizon_metrics": "分时点评价与不可估计原因",
    "calibration": "校准分组",
    "dca": "决策曲线",
    "roc": "ROC 坐标",
    "km": "分层 KM",
    "coefficients": "模型系数",
    "diagnostics": "比例风险检验",
    "schoenfeld": "Schoenfeld 残差",
    "scaled_schoenfeld": "缩放残差",
    "univariate": "单因素 Cox",
    "path": "惩罚路径",
    "cv": "交叉验证",
    "screening": "训练集初筛",
    "folds": "分折编号",
}


def _view(frame, name, method=None, split=None):
    if frame.empty:
        return frame
    keep = frame.feature_set.eq(name)
    if method is not None:
        keep &= frame.model.eq(method)
    if split is not None:
        keep &= frame.split.eq(split)
    return frame.loc[keep]


def _table(frame, limit=20):
    shown = frame.head(limit).to_html(
        index=False, border=0, escape=True, na_rep="—", float_format=lambda x: f"{x:.4g}"
    )
    footer = f"<p>显示前 {limit} 行，完整结果见数据表。</p>" if len(frame) > limit else ""
    return '<div class="scroll">' + shown + "</div>" + footer


def _curves(result, name, horizons, stage, stem):
    info = result.summary
    methods = info["methods"]
    subset = {
        key: _view(result.tables[key], name, split=info["validation_label"])
        for key in ("roc", "dca", "calibration")
    }
    unit = info["unit"].replace("$", r"\$")
    fig = Figure(figsize=(4.2 * len(horizons) + 0.65, 10.8))
    grid = fig.subplots(3, len(horizons), squeeze=False)
    for col, h in enumerate(horizons):
        for row, kind in enumerate(("roc", "calibration", "dca")):
            ax = style_axes(grid[row, col])
            table = subset[kind]
            if not table.empty:
                table = table.loc[table.horizon == h]
            if row == 0:
                ax.set_title(f"{h:g} {unit}")
            if table.empty:
                ax.text(0.5, 0.5, "Not estimable", transform=ax.transAxes, ha="center")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            if kind == "roc":
                ax.plot([0, 1], [0, 1], "--", lw=1, color=COLORS["neutral"])
                ax.set(
                    xlabel="False positive rate",
                    ylabel="True positive rate",
                    xlim=(-0.02, 1.02),
                    ylim=(-0.02, 1.02),
                )
            elif kind == "calibration":
                ax.plot([0, 1], [0, 1], "--", lw=1, color=COLORS["neutral"])
                ax.set(
                    xlabel="Predicted failure risk",
                    ylabel="Observed KM failure risk",
                    xlim=(-0.02, 1.02),
                    ylim=(-0.02, 1.02),
                )
            else:
                baseline = table[table.model == table.model.iloc[0]]
                ax.plot(
                    baseline.threshold,
                    baseline.treat_all,
                    "--",
                    color=COLORS["neutral"],
                    label="Treat all",
                    lw=1,
                )
                ax.axhline(0, color=COLORS["ink"], label="Treat none", lw=1)
                upper = max(0.05, 1.05 * max(table.net_benefit.max(), table.treat_all.max()))
                ax.set(
                    xlabel="Decision threshold",
                    ylabel="Net benefit",
                    xlim=(0, 1),
                    ylim=(-0.1, upper),
                )
            for i, method in enumerate(methods):
                series = table[table.model == method]
                if series.empty:
                    continue
                style = dict(color=CATEGORICAL[i], label=_TITLES[method], lw=1.6)
                if kind == "roc":
                    ax.plot(series.fpr, series.tpr, **style)
                elif kind == "calibration":
                    ax.plot(series.predicted, series.observed, "o-", ms=3.5, **style)
                else:
                    ax.plot(series.threshold, series.net_benefit, **style)
    handles = [grid[0, 0].plot([], [], color=CATEGORICAL[i], lw=2)[0] for i in range(len(methods))]
    fig.legend(
        handles,
        [_TITLES[m] for m in methods],
        loc="upper center",
        frameon=False,
        fontsize=9,
        ncol=min(len(methods), len(horizons) + 1),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91 if len(horizons) == 1 else 0.94))
    _save(fig, stage, stem)
    fig.clear()


def _km(result, name, stage, stem):
    val = result.summary["validation_label"]
    methods = result.summary["methods"]
    unit = result.summary["unit"].replace("$", r"\$")
    ncols = min(len(methods), 3)
    nrows = (len(methods) + ncols - 1) // ncols
    fig = Figure(figsize=(4.3 * ncols, 3.4 * nrows), constrained_layout=True)
    for i, method in enumerate(methods):
        ax = style_axes(fig.add_subplot(nrows, ncols, i + 1))
        km = _view(result.tables["km"], name, method, val)
        for j, (label, group) in enumerate(km.groupby("group", sort=True)):
            ax.step(
                np.r_[0, group.time],
                np.r_[1, group.survival],
                where="post",
                color=CATEGORICAL[j],
                label=str(label).replace("$", r"\$"),
                lw=1.7,
            )
            marks = group[group.censored > 0]
            ax.plot(marks.time, marks.survival, "+", color=CATEGORICAL[j], ms=5)
        ax.set(
            ylim=(-0.03, 1.03), xlabel=f"Time ({unit})", ylabel="Survival", title=_TITLES[method]
        )
        ax.legend(loc="best", frameon=False, fontsize=8)
    _save(fig, stage, stem)
    fig.clear()


def _path(model, stage, stem):
    cv = model.cv
    fig = Figure(figsize=(9, 3.6), constrained_layout=True)
    ax = style_axes(fig.add_subplot(121))
    ax.errorbar(
        cv.alpha, cv.mean_loss, yerr=cv.se_loss, fmt="o-", color=COLORS["primary"], capsize=2, ms=4
    )
    ax.set(
        xscale="log",
        xlabel="Full training penalty",
        ylabel="Validation loss per event",
        title="Patient folds",
    )
    ax.axvline(model.alpha, ls="--", color=COLORS["secondary"])
    ax = style_axes(fig.add_subplot(122))
    values = model.path.to_numpy() * model.screening.scale.to_numpy()[None, :]
    magnitude = np.abs(values).max(axis=0)
    order = np.argsort(-magnitude, kind="stable")[:20]
    for rank, i in reversed(list(enumerate(order))):
        if magnitude[i] == 0:
            continue
        label = model.path.columns[i].replace("$", r"\$")
        if len(label) > 34:
            label = label[:15] + "…" + label[-17:]
        ax.plot(
            cv.alpha,
            values[:, i],
            lw=1.4 if rank < 4 else 0.8,
            color=CATEGORICAL[rank] if rank < 4 else COLORS["grid"],
            label=label if rank < 4 else None,
        )
    if magnitude.max() > 0:
        ax.legend(frameon=False, fontsize=8)
    ax.set(
        xscale="log",
        xlabel="Full training penalty",
        ylabel="Standardized coefficient",
        title="Coefficient paths",
    )
    ax.axvline(model.alpha, ls="--", color=COLORS["secondary"])
    _save(fig, stage, stem)
    fig.clear()


def _ph(residuals, stage, stem):
    names = [x for x in residuals.columns if x.startswith("term::") and residuals[x].notna().any()]
    for page, start in enumerate(range(0, len(names), 6)):
        selected = names[start : start + 6]
        ncols = min(2, len(selected))
        nrows = (len(selected) + ncols - 1) // ncols
        fig = Figure(figsize=(5.5 * ncols, 2.8 * nrows), constrained_layout=True)
        for j, key in enumerate(selected):
            ax = style_axes(fig.add_subplot(nrows, ncols, j + 1))
            pairs = residuals[["event_time", key]].dropna()
            ax.scatter(
                pairs.event_time, pairs[key], s=10, alpha=0.45, color=COLORS["primary"], linewidth=0
            )
            if pairs.event_time.nunique() > 1:
                q = pd.qcut(pairs.event_time, min(6, pairs.event_time.nunique()), duplicates="drop")
                means = pairs.groupby(q, observed=True).mean()
                ax.plot(means.event_time, means[key], "o-", color=COLORS["secondary"], ms=4)
            label = key.removeprefix("term::").replace("$", r"\$")
            ax.set(
                title=label if len(label) <= 40 else label[:17] + "…" + label[-20:],
                xlabel="Event time",
                ylabel="Scaled residual",
            )
        name = f"{stem}-{page + 1}"
        _save(fig, stage, name)
        fig.clear()
        yield _image(name, "缩放 Schoenfeld 残差")


_CSS = """
body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#203342;
margin:auto;max-width:72rem;padding:2rem 4vw 5rem}h1,h2,h3{line-height:1.3}
h2{margin-top:2.5rem;border-bottom:2px solid #176b75;padding-bottom:.45rem}
p{color:#405563}a{color:#125f69;text-underline-offset:3px}
img{max-width:100%;display:block;margin:1rem auto}
nav{display:flex;flex-wrap:wrap;gap:.5rem 1.5rem}
table{font-size:.9rem;border-collapse:collapse;min-width:100%}
td,th{padding:.45rem .65rem;border-bottom:1px solid #d8e1e5;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#edf5f4}.scroll{overflow:auto}
"""


def write_comparison(result, stage):
    info = result.summary
    label = info["validation_label"]
    metrics = result.metrics[result.metrics.role == "validation"]
    headers = [
        "feature_set",
        "model",
        "n",
        "events",
        "harrell_c",
        "uno_c",
        "ibs",
        *["auc_" + _key(h) for h in info["horizons"]],
    ]
    prefix = "模拟数据 · " if info["synthetic"] else ""
    title = prefix + escape(info["endpoint"]) + " 生存模型比较"
    intro = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{title}</title><style>{_CSS}</style><main><h1>{title}</h1>",
        f"<p>纳入 {info['n_included']} / {info['n_input']} 人。"
        f"训练 {info['n_train']} 人，验证 {info['n_validation']} 人。"
        f"随访单位为 {escape(info['unit'])}。"
        f'<a href="exclusions.csv">排除 {info["n_excluded"]} 人及原因</a></p>',
        "<h2>同一验证队列的模型表现</h2>",
        f"<p>验证组为 {escape(label)}。Uno C 的截断时间为 {info['uno_tau']:g}，"
        "IBS 在指定时点之间按梯形法积分。横线表示当前数据无法估计，详见分时点评价及状态列。</p>",
        _table(metrics[headers], len(metrics)),
        "<p>删失分布在训练组估计。事件采用 G(T−)，无事件对照采用 G(h)，相同评分记并列。"
        "校准点采用验证组内的 Kaplan–Meier 失败概率。"
        "决策曲线显示净获益大于 −0.1 的区间，虚线为全部干预，水平线为全部不干预。"
        "验证结果用于报告，不参与惩罚强度选择。点击图形可打开 SVG 矢量图。</p>",
    ]
    if info["columns"]["group"] is None:
        intro.append("<p>每个模型按训练组风险评分中位数分层。验证组沿用相应阈值。</p>")
    else:
        intro.append(f"<p>KM 分层依据预先声明的 {escape(info['columns']['group'])} 列。</p>")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chinese = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC") if f in fonts]
    with rc_context({"font.family": [*chinese, "DejaVu Sans"], "text.usetex": False}):
        for i, (name, fits) in enumerate(result.models.items(), 1):
            intro.append(f"<h2>{escape(name)} · 验证表现</h2>")
            for pos in range(0, len(info["horizons"]), 3):
                stem = f"curves-{i}-{1 + pos // 3}"
                _curves(result, name, info["horizons"][pos : pos + 3], stage, stem)
                intro.append(_image(stem, "时间依赖 ROC、校准与决策曲线"))
            stem = f"km-{i}"
            _km(result, name, stage, stem)
            intro.append(_image(stem, "验证组生存曲线"))
            for method, model in fits.items():
                if method in ("lasso", "elastic_net"):
                    stem = f"path-{i}-{method}"
                    intro.append(f"<h3>{_TITLES[method]} · 训练过程</h3>")
                    criterion = (
                        "完整开发组与折内训练组的负偏对数似然差"
                        if info["options"]["cv_loss"] == "grouped"
                        else "仅折内验证组风险集的负偏对数似然"
                    )
                    intro.append(
                        f"<p>每折按验证事件数平均{criterion}。选定惩罚强度 {model.alpha:.5g}，"
                        f"保留 {int(model.coefficients.selected.sum())} 项变量。"
                        "右图展示标准化系数绝对值最大的前 20 条路径。误差线表示折间标准误。</p>"
                    )
                    _path(model, stage, stem)
                    intro.append(_image(stem, "训练集交叉验证与系数路径"))
            diagnostic = _view(result.diagnostics, name)
            if not diagnostic.empty:
                intro.append("<h3>训练组比例风险假设检验</h3>")
                intro.append(_table(diagnostic))
                residuals = _view(result.tables["scaled_schoenfeld"], name)
                if not residuals.empty:
                    intro.extend(_ph(residuals, stage, f"ph-{i}"))
    intro.extend(
        [
            "<h2>训练集单因素 Cox 结果</h2>",
            "<p>按可估计变量的 P 值执行 BH 校正。请结合分折选择记录判断稳定性。</p>",
            _table(result.tables["univariate"]),
            "<h2>运行记录及数据表</h2><nav>",
        ]
    )
    for filename, caption in (
        ("models.json", "模型参数"),
        ("summary.json", "研究设置"),
        ("synthetic.csv", "模拟输入"),
    ):
        if (stage / filename).is_file():
            intro.append(f'<a href="{filename}">{caption}</a>')
    for key, caption in _FILES.items():
        if (stage / f"{key}.csv").is_file():
            intro.append(f'<a href="{key}.csv">{caption}</a>')
    intro.append("</nav></main></html>")
    (stage / "index.html").write_text("".join(intro), encoding="utf-8")
