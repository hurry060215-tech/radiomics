"""Local, static survival report built only from an already fitted study."""

from html import escape

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ._style import CATEGORICAL, COLORS, style_axes
from ._survival_stats import _step, _survival

_REASONS = {
    "one_group": "仅一组",
    "no_comparable_pairs": "没有可比较的患者对",
    "no_informative_events": "缺少有效事件比较",
    "outside_training_followup": "超过训练集随访范围",
    "no_censoring_support": "训练集删失权重不可用",
    "no_cases": "该时点前没有事件",
    "no_controls": "该时点后没有可用对照",
}


def _number(value):
    return "—" if value is None else f"{value:.3g}"


def _save(fig, directory, name):
    for extension in ("png", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=180, bbox_inches="tight")


def _km_figure(result, directory):
    fig = Figure(figsize=(10, 5.1), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(4, 1))
    overall = result.predictions.duration.max()
    span = max(float(overall), 1.0)
    ticks: np.ndarray = MaxNLocator(nbins=5).tick_values(0, span)
    ticks = ticks[(ticks >= 0) & (ticks <= span)]
    groups = sorted(
        result.km.group.unique(), reverse=result.summary["km_grouping"] == "training_median"
    )
    for col, role in enumerate(("training", "validation")):
        metric = result.summary[role]
        ax = style_axes(fig.add_subplot(grid[0, col]))
        risk = fig.add_subplot(grid[1, col], sharex=ax)
        rows = result.predictions[result.predictions.split == metric["label"]]
        table = result.km[result.km.split == metric["label"]]
        for j, group in enumerate(groups):
            color = CATEGORICAL[j]
            km = table[table.group == group]
            if km.empty:
                continue
            times = np.r_[0, km.time]
            label = str(group).replace("$", r"\$")
            ax.step(times, np.r_[1, km.survival], where="post", color=color, lw=2, label=label)
            ax.fill_between(
                times,
                np.r_[1, km.lower_95],
                np.r_[1, km.upper_95],
                step="post",
                alpha=0.12,
                color=color,
            )
            marks = km[km.censored > 0]
            ax.plot(marks.time, marks.survival, "+", color=color, markersize=5)
            risk.text(
                -0.02,
                j,
                label,
                transform=risk.get_yaxis_transform(),
                color=color,
                ha="right",
                va="center",
                fontsize=9,
            )
            time = np.sort(rows.duration[rows.km_group == group])
            counts = len(time) - np.asarray(np.searchsorted(time, ticks))
            for tick, count in zip(ticks, counts):
                risk.text(tick, j, str(count), ha="center", va="center", fontsize=9)
        ax.set(
            title=role.title(),
            ylim=(-0.02, 1.03),
            xlim=(-0.025 * span, span * 1.025),
            xlabel=f"Follow-up ({result.summary['unit']})",
            ylabel="Survival probability",
        )
        ax.set_xticks(ticks)
        ax.legend(frameon=False, loc="lower left", fontsize=9)
        risk.set_ylim(1.5, -0.5)
        risk.set_axis_off()
        risk.set_title("Patients at risk", loc="left", fontsize=10, color=COLORS["ink"])
    if directory is None:
        return fig
    _save(fig, directory, "kaplan_meier")


def _roc_figure(result, directory):
    if result.roc.empty:
        return
    fig = Figure(figsize=(10, 4.7), constrained_layout=True)
    for i, role in enumerate(("training", "validation")):
        metric = result.summary[role]
        ax = style_axes(fig.add_subplot(1, 2, i + 1))
        curves = result.roc[result.roc.split == metric["label"]]
        if curves.empty:
            ax.text(0.5, 0.5, "No estimable horizons", ha="center", va="center")
        else:
            ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"], lw=1)
            for j, info in enumerate(metric["roc"]):
                if info["auc"] is None:
                    continue
                points = curves[curves.horizon == info["horizon"]]
                label = f"{info['horizon']:g} {result.summary['unit']}   AUC {info['auc']:.3f}"
                ax.plot(
                    points.fpr,
                    points.tpr,
                    lw=1.8,
                    color=CATEGORICAL[j % len(CATEGORICAL)],
                    label=label,
                )
            ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.set(
            xlim=(-0.01, 1.01),
            ylim=(-0.01, 1.01),
            title=role.title(),
            xlabel="False positive rate",
            ylabel="True positive rate",
        )
    _save(fig, directory, "roc")


def _nomogram(result, directory):
    model = result.model
    effects = model.effects
    first = (effects.minimum - effects.center) * effects.coefficient
    last = (effects.maximum - effects.center) * effects.coefficient
    span = (last - first).abs()
    if span.max() <= 1e-12:
        return False
    scale = 100 / span.max()
    offset = np.minimum(first, last).sum()
    points = effects[["feature", "minimum", "maximum"]].copy()
    points["points_per_unit"] = scale * effects.coefficient
    points["zero_at"] = np.where(first <= last, effects.minimum, effects.maximum)
    points["max_points"] = scale * span
    if directory is not None:
        points.to_csv(directory / "nomogram.csv", index=False)
    horizons = [h for h in result.summary["horizons"] if h <= model.max_followup]
    total = points.max_points.sum()
    totals = np.linspace(0, total, 6)
    risk = offset + totals / scale
    fig = Figure(figsize=(10, 2.8 + 0.54 * (len(points) + len(horizons))), constrained_layout=True)
    ax = fig.add_subplot()
    ax.set_xlim(-3, 103)
    ax.set_ylim(len(points) + len(horizons) + 3, -0.6)
    ax.set_axis_off()

    def rule(y, name, length, values, colour):
        ax.text(-4, y, name.replace("$", r"\$"), ha="right", va="center", color=colour)
        ax.hlines(y, 0, length, color=colour, linewidth=1)
        for x, value in zip(np.linspace(0, length, len(values)), values):
            ax.vlines(x, y - 0.08, y + 0.08, color=colour)
            ax.text(x, y + 0.17, value, va="top", ha="center", fontsize=9, color=colour)

    rule(0, "Points", 100, range(0, 101, 10), COLORS["ink"])
    for i, row in enumerate(points.itertuples(), 1):
        n_ticks = max(1, min(6, int(row.max_points / 12) + 1))
        end = row.maximum if row.points_per_unit > 0 else row.minimum
        values = [f"{v:.3g}" for v in np.linspace(row.zero_at, end, n_ticks)]
        rule(i, row.feature, row.max_points, values, COLORS["primary"])
    row_index = len(points) + 1.7
    rule(row_index, "Total points", 100, [f"{v:.2f}" for v in totals], COLORS["ink"])
    for j, h in enumerate(horizons, 1):
        hazard = _step(model.baseline.time, model.baseline.cumulative_hazard, h, 0.0)
        values = [f"{v:.1%}" for v in _survival(hazard, risk)]
        rule(row_index + j, f"S({h:g})", 100, values, COLORS["secondary"])
    if directory is None:
        return ax
    _save(fig, directory, "nomogram")
    return True


def _cell(metric, name):
    return _number(metric[name]) if metric["status"] == "ok" else _REASONS[metric["status"]]


def _table(header, rows):
    headings = "".join(f"<th>{escape(h)}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(item))}</td>" for item in row) + "</tr>" for row in rows
    )
    return f"<div><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"


def _image(stem, alt):
    return f'<a href="{stem}.svg"><img src="{stem}.png" alt="{alt}"></a>'


def write_report(result, directory):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC") if f in installed]
    with rc_context({"font.family": [*fonts, "DejaVu Sans"], "text.usetex": False}):
        _km_figure(result, directory)
        _roc_figure(result, directory)
        nomogram = _nomogram(result, directory)
    summary = result.summary
    cohorts = (("训练", summary["training"]), ("验证", summary["validation"]))
    performance = _table(
        ["队列", "纳入", "事件", "删失", "Harrell C", "可比患者对", "Log-rank P"],
        [
            (
                label,
                m["n"],
                m["events"],
                m["censored"],
                _cell(m["concordance"], "c_index"),
                m["concordance"]["comparable_pairs"],
                _cell(m["logrank"], "p_value"),
            )
            for label, m in cohorts
        ],
    )
    roc_table = _table(
        ["队列", "时点", "累计事件", "仍在随访且无事件", "此前已删失", "IPCW AUC"],
        [
            (
                label,
                f"{r['horizon']:g}",
                r["cases"],
                r["controls"],
                r["censored_by_horizon"],
                _cell(r, "auc"),
            )
            for label, m in cohorts
            for r in m["roc"]
        ],
    )
    effects = _table(
        ["变量", "系数", "HR", "95% CI", "Wald P"],
        [
            (
                row.feature,
                _number(row.coefficient),
                _number(row.hazard_ratio),
                f"{_number(row.lower_95)} – {_number(row.upper_95)}",
                _number(row.p_value),
            )
            for row in result.model.effects.itertuples()
        ],
    )
    groups = _table(
        ["队列", "分组", "纳入", "事件", "中位生存时间"],
        [
            (
                label,
                name,
                group["n"],
                group["events"],
                "尚未达到" if group["median_time"] is None else _number(group["median_time"]),
            )
            for label, metric in cohorts
            for name, group in metric["groups"].items()
        ],
    )
    prefix = "模拟数据 · " if summary["synthetic"] else ""
    title = prefix + escape(summary["endpoint"]) + " 生存分析"
    grouping = (
        f"按预先指定的 {escape(summary['columns']['group'])} 分组。"
        if summary["km_grouping"] == "prespecified"
        else f"训练集风险评分中位数为 {summary['risk_cutoff']:.5g}，达到或超过此值划入高风险组。"
        "训练集按拟合分数分组后的检验仅用于描述。"
    )
    nomogram_html = ""
    if nomogram:
        nomogram_html = (
            "<h2>生存列线图</h2><p>按各变量取值向上读取分数，求和后在总分轴下读取各时点的预测生存概率。"
            "每行范围采用训练集观测值，逐人预测使用未取整的参数。</p>"
            + _image("nomogram", "Cox 生存列线图")
            + '<p><a href="nomogram.csv">逐变量计分规则</a></p>'
        )
    roc_image = "" if result.roc.empty else _image("roc", "时间依赖 ROC")
    intro = {
        "synthetic_demo": '<a href="synthetic.csv">模拟输入</a> · ',
        "dataframe": "数据来源为内存中的 DataFrame · ",
        "csv": "数据来源为本地 CSV · ",
    }[summary["input_source"]]
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{margin:2rem auto;padding:0 1rem;max-width:960px;color:#203342;font:16px/1.7 system-ui}}
h1,h2{{line-height:1.3}}h2{{margin-top:2.3rem}}a{{color:#176b75}}
img,table{{width:100%}}div{{overflow-x:auto}}table{{border-collapse:collapse}}
th,td{{text-align:left;padding:.55rem;border-bottom:1px solid #d8e1e5;white-space:nowrap}}
th{{color:#176b75}}img{{margin:.8rem 0}}</style>
<main><h1>{title}</h1>
<p>时间单位为 {escape(summary["unit"])}。输入 {summary["n_input"]} 人，
纳入 {summary["n_included"]} 人，因所选列缺失排除 {summary["n_excluded"]} 人。
事件编码为 1，右删失为 0。</p>
<p>{intro}<a href="exclusions.csv">排除原因</a> · <a href="predictions.csv">逐人预测</a> ·
<a href="summary.json">参数与评价数据</a></p>
{performance}
<h2>Kaplan–Meier 生存曲线</h2>
<p>{grouping} 阴影表示 95% 置信区间，加号表示删失。点击图形可打开矢量图。</p>
{_image("kaplan_meier", "生存曲线和在险人数")}{groups}
<a href="kaplan_meier.csv">各时点在险人数与生存率</a>
<h2>时间依赖 ROC</h2>
<p>以训练集估计删失分布。病例按事件前的 1/G(T−) 加权。
对照为该时点后仍在随访且无事件者。相同评分记并列。</p>
{roc_table}{roc_image}
<p><a href="roc.csv">ROC 坐标</a></p>
<h2>Cox 比例风险模型</h2>
<p>仅用训练集拟合，Breslow 法处理并列事件。HR 表示其他变量相同时该变量每增加一个单位的风险比。</p>
{effects}
<p><a href="hazard_ratios.csv">回归结果</a> · <a href="cox_model.json">Cox 参数</a> ·
<a href="baseline_hazard.csv">训练均值处的累积基线风险</a></p>
{nomogram_html}</main></html>"""
    (directory / "index.html").write_text(page, encoding="utf-8")
