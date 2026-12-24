"""Render a local bilingual-variable study report and publication figures."""

from html import escape

import numpy as np
from matplotlib.figure import Figure

from ._study_evaluation import MODELS
from .plot_style import CATEGORICAL, COLORS, style_axes
from .plotting import expit, plot_confusion_matrix, plot_dca, plot_prediction_scores, plot_roc


def _save(ax, folder, name):
    for ext in ("png", "pdf"):
        ax.figure.savefig(folder / f"{name}.{ext}", dpi=180, bbox_inches="tight", facecolor="white")


def _label(index, term):
    name = term["name"]
    key = f"F{index + 1:02d}"
    # The full Unicode names are preserved in HTML and CSV. Plot keys are portable.
    if len(name) <= 25 and name.isascii() and "$" not in name:
        return key + "  " + name
    return key


def _nomogram(folder, model, anchors):
    """Use one linear points scale for every predictor, derived from the trained equation."""
    terms = model["terms"]
    baseline = anchors.zero_points_logit.iloc[0]
    factor = anchors.points_per_logit.iloc[0]
    groups = anchors.groupby("feature", sort=False)
    total = groups.points.max().sum()
    pages = []
    for start in range(0, len(terms), 14):
        page = terms[start : start + 14]
        n = len(page)
        ax = Figure(figsize=(10, 0.55 * n + 2.8)).subplots()
        ax.set(xlim=(-2, 102), ylim=(-1.1, n + 3.0))
        ax.set_axis_off()

        def scale(y, label, ticks, labels, color):
            ax.text(-4, y, label, ha="right", va="center", color=COLORS["ink"], fontsize=9)
            ax.hlines(y, 0, ticks[-1], lw=1.5, color=color)
            for pos, value in zip(ticks, labels):
                ax.vlines(pos, y - 0.09, y + 0.09, color=color)
                ax.text(
                    pos, y - 0.17, value, ha="center", va="top", fontsize=8, color=COLORS["ink"]
                )

        scale(n + 2, "Points", np.arange(0, 101, 10), range(0, 101, 10), COLORS["secondary"])
        for local, term in enumerate(page):
            i = start + local
            anchors_i = groups.get_group(term["name"])
            points = anchors_i.points.to_numpy()
            span = points[-1]
            labels = [f"{value:.3g}" for value in anchors_i.value]
            if span < 9:
                labels = [f"{labels[0]} to {labels[-1]}  ({span:.2g} pts)"]
            scale(n + 1 - local, _label(i, term), points, labels, COLORS["primary"])
        ticks = np.linspace(0, 100, 6)
        scale(
            0.7,
            "Total points",
            ticks,
            [f"{p:.1f}" for p in ticks * total / 100],
            COLORS["secondary"],
        )
        probs = expit(baseline + (ticks * total / 100) / factor)
        scale(-0.3, "Probability", ticks, [f"{p:.2%}" for p in probs], COLORS["primary"])
        ax.set_title("Logistic model  /  Nomogram", loc="left", color=COLORS["ink"])
        name = "nomogram" if not start else f"nomogram-{start // 14 + 1}"
        if folder is None:
            pages.append(ax)
        else:
            _save(ax, folder, name)
    return pages


def _threshold_plots(folder, held, threshold):
    """Pair each native confusion matrix with probabilities in ascending order."""
    for name in MODELS:
        ax = Figure(figsize=(5.4, 4.4)).subplots()
        plot_confusion_matrix(
            held.outcome,
            held[name],
            threshold=threshold,
            ax=ax,
            title=f"{name}  /  Threshold {threshold:.4g}",
            backend="rust",
        )
        _save(ax, folder, "confusion-" + name.lower())
        ax = Figure(figsize=(6.1, 4.4)).subplots()
        plot_prediction_scores(
            held.outcome,
            held[name],
            threshold=threshold,
            ax=ax,
            title=f"{name}  /  Holdout probabilities",
        )
        ax.set_ylim(0, 1.03)
        _save(ax, folder, "scores-" + name.lower())


def _figures(folder, tables, model):
    held = tables["predictions"].query("stage == 'holdout'")
    y = held.outcome.to_numpy()
    if np.unique(y).size == 2:
        ax = Figure(figsize=(6, 5)).subplots()
        plot_roc(y, held[list(MODELS)], ax=ax, backend="rust")
        _save(ax, folder, "roc")
        _threshold_plots(folder, held, model["threshold"])
    ax = style_axes(Figure(figsize=(6, 5)).subplots())
    ax.plot([0, 1], [0, 1], "--", color=COLORS["neutral"], lw=1)
    for k, name in enumerate(MODELS):
        bins = tables["calibration"].loc[lambda t: t.model.eq(name)]
        ax.plot(bins.predicted, bins.observed, "o-", label=name, color=CATEGORICAL[k])
    ax.set(
        title="Calibration",
        xlabel="Mean predicted probability",
        ylabel="Observed proportion",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    ax.legend(frameon=False)
    _save(ax, folder, "calibration")
    ax = Figure(figsize=(6, 5)).subplots()
    # Show the clinically informative net-benefit range; preserve all thresholds in CSV.
    plot_dca(tables["dca"], ax=ax, ylim=(-0.1, max(0.1, float(y.mean()) + 0.05)))
    _save(ax, folder, "dca")
    ax = style_axes(Figure(figsize=(6, 5)).subplots())
    for k, name in enumerate(MODELS):
        rows = tables["clinical_impact"].loc[lambda t: t.model.eq(name)]
        ax.plot(
            rows.threshold,
            rows.predicted_per_1000,
            "-",
            color=CATEGORICAL[k],
            label=f"{name} · high risk",
        )
        ax.plot(
            rows.threshold,
            rows.true_per_1000,
            "--",
            color=CATEGORICAL[k],
            label=f"{name} · true positive",
        )
    ax.set(
        title="Clinical impact",
        xlabel="Threshold probability",
        ylabel="Patients per 1,000",
        xlim=(0, 1),
        ylim=(0, 1020),
    )
    ax.legend(frameon=False, fontsize=8)
    _save(ax, folder, "clinical_impact")

    importance = tables["shap"].filter(regex="^shap::").abs().mean().to_numpy()
    order = np.argsort(importance, kind="stable")[-20:]
    ax = style_axes(Figure(figsize=(7, max(3.3, 1.5 + 0.40 * len(order)))).subplots())
    ax.grid(False)
    ax.barh(
        [_label(i, model["terms"][i]) for i in order],
        importance[order],
        color=COLORS["primary"],
        height=0.65,
    )
    ax.set(title="Logistic model  /  Holdout", xlabel="Mean absolute SHAP value (log odds)")
    _save(ax, folder, "shap")
    _nomogram(folder, model, tables["nomogram"])


def _show(frame, limit=12):
    body = frame.head(limit).to_html(
        index=False, border=0, escape=True, na_rep="—", float_format=lambda x: f"{x:.4g}"
    )
    more = f"<p>显示前 {limit} 行，共 {len(frame)} 行。</p>" if len(frame) > limit else ""
    return f'<div class="scroll">{body}</div>{more}'


def _plot(name, description):
    return (
        f'<figure><a href="figures/{name}.png"><img src="figures/{name}.png" '
        f'alt="{description}"></a><figcaption>{description} · '
        f'<a href="figures/{name}.pdf">PDF</a></figcaption></figure>'
    )


_LABELS = {
    "table1": "基线表",
    "univariate": "单因素分析",
    "odds_ratios": "多因素回归",
    "selection": "逐折特征筛选",
    "folds": "训练分折",
    "cv_metrics": "逐折评价",
    "metrics": "模型汇总",
    "predictions": "逐例预测",
    "delong": "配对 DeLong 检验",
    "increment": "配对增益及区间",
    "calibration": "校准分箱",
    "dca": "净获益",
    "clinical_impact": "临床影响",
    "coefficients": "Logistic 系数",
    "shap": "逐例 SHAP",
    "nomogram": "列线图分值",
    "centers": "分中心评价",
    "heterogeneity": "中心间异质性",
    "sensitivity": "逐中心排除",
}


_STYLE = """
body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#203342;
max-width:70rem;margin:auto;padding:2.5rem 4vw 5rem;background:#fff}
h1,h2{letter-spacing:.01em;line-height:1.3} h1{font-size:2.1rem;margin:0}
h2{font-size:1.45rem;margin-top:2.5rem;border-bottom:2px solid #176b75;padding-bottom:.4rem}
a{color:#125f69;text-underline-offset:3px}p,figcaption{color:#405563}
nav,.links{display:flex;gap:.6rem 1.35rem;flex-wrap:wrap;padding:1rem 0}
.scroll{overflow:auto}table{font-size:.89rem;border-collapse:collapse;min-width:100%}
td,th{padding:.45rem .65rem;border-bottom:1px solid #d8e1e5;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#edf5f4}
figure{margin:.8rem 0;break-inside:avoid}img{width:100%;max-height:40rem;object-fit:contain}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,23rem),1fr));gap:1.5rem}
strong{color:#9b481f}.flow{font-size:1.15rem;color:#176b75;margin:.8rem 0}
figcaption{text-align:center}
@media print{body{font-size:11pt;padding:0}nav,.links{display:none}.scroll{overflow:visible}
table{font-size:8pt}td,th{padding:.25rem;white-space:normal;overflow-wrap:anywhere}}
"""


def write_report(stage, summary, tables, model):
    folder = stage / "figures"
    _figures(folder, tables, model)
    cfg = summary["options"]
    metrics = tables["metrics"].rename(
        columns={
            "model": "模型",
            "stage": "阶段",
            "n": "人数",
            "auc": "AUC",
            "ci_low": "下限",
            "ci_high": "上限",
            "brier": "Brier",
            "sensitivity": "敏感度",
            "specificity": "特异度",
            "calibration_in_the_large": "整体校准截距（CITL）",
            "calibration_intercept": "联合拟合截距",
            "calibration_slope": "校准斜率",
        }
    )
    metrics["阶段"] = metrics["阶段"].map({"holdout": "留出", "oof": "训练折外"})
    outcome = escape(cfg["outcome"])
    positive = escape(cfg["positive"])
    report = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>二分类研究报告</title><style>{_STYLE}</style><body>",
        "<h1>二分类研究报告</h1>",
    ]
    if cfg["demo"]:
        report.append('<p><strong>模拟示例</strong>　<a href="demo.csv">查看模拟数据</a></p>')
    elif cfg.get("synthetic"):
        report.append("<p><strong>分析使用了内置模拟数据</strong></p>")
    report += [
        f'<p class="flow">纳入 {summary["n_included"]} / {summary["n_input"]} 人，'
        f"训练 {summary['n_train']} 人，留出验证 {summary['n_holdout']} 人。</p>",
        f"<p>结局为 {outcome}，阳性编码为 {positive}。训练组阳性 {summary['n_train_positive']} 人，"
        f"留出组阳性 {summary['n_holdout_positive']} 人。"
        f'<a href="exclusions.csv">排除 {summary["n_excluded"]} 人及原因</a></p>',
        '<nav><a href="#metrics">模型评价</a><a href="#baseline">临床统计</a>'
        '<a href="#explain">模型解释</a><a href="#files">导出结果</a></nav>',
        '<h2 id="metrics">模型评价</h2>',
        f"<p>每个模型共用 {cfg['folds']} 折训练划分。每折独立填补、编码和筛选特征。"
        f"概率达到 {cfg['threshold']:.4g} 时判为阳性。表中 AUC 的 95% 区间只针对留出组计算。</p>",
        "<p>CITL 固定校准斜率为 1，正值表示整体低估，负值表示整体高估。"
        "联合拟合截距和校准斜率则由同一个两参数模型估计。</p>",
        _show(
            metrics[
                [
                    "阶段",
                    "模型",
                    "人数",
                    "AUC",
                    "下限",
                    "上限",
                    "Brier",
                    "敏感度",
                    "特异度",
                    "整体校准截距（CITL）",
                    "联合拟合截距",
                    "校准斜率",
                ]
            ]
        ),
    ]
    test = tables["delong"].iloc[0]
    if test.status == "ok":
        report.append(
            f"<p>留出组配对 DeLong 检验，Logistic 减去 RandomForest 的 AUC 差值为 "
            f"{test.difference:.4g}，双侧 P = {test.p_value:.4g}。</p>"
        )
    else:
        report.append("<p>留出组至少一类不足两例，无法估计配对 DeLong 检验及区间。</p>")
    if "increment" in tables:
        report.extend(
            [
                "<h3>留出组配对增益</h3>",
                "<p>以下按随机森林相对 Logistic 计算。AUC 增益和 IDI 为新值减原值，"
                "Brier 降低量为原值减新值。连续 NRI 将风险变化按方向计数。"
                "同一批患者按结局分层配对重抽样 1,000 次，报告 95% 百分位区间。</p>",
                _show(tables["increment"][["metric", "estimate", "lower", "upper"]]),
            ]
        )
    if (tables["metrics"].calibration_status != "ok").any():
        report.append(
            '<p>校准回归中无法估计的结果以空值标记，详见<a href="tables/metrics.csv">'
            "模型汇总</a>的 citl_status 和 calibration_status。</p>"
        )
    report.append('<div class="grid">')
    if (folder / "roc.png").is_file():
        report.append(_plot("roc", "留出组 ROC"))
    else:
        report.append("<p>留出组仅有一种结局，ROC 和 AUC 无定义。校准图展示单个总体观测点。</p>")
    report += [
        _plot("calibration", "留出组校准曲线"),
        _plot("dca", "决策曲线，净获益低于 −0.1 的部分见数据表"),
        _plot("clinical_impact", "每千人中的预测高危人数和真阳性人数"),
        "</div>",
        f"<h3>留出组判阳阈值 {cfg['threshold']:.4g}</h3>",
        _show(
            metrics.loc[
                metrics["阶段"].eq("留出"), ["模型", "人数", "tp", "fp", "tn", "fn"]
            ].rename(columns={"tp": "真阳性", "fp": "假阳性", "tn": "真阴性", "fn": "假阴性"})
        ),
    ]
    if (folder / "roc.png").is_file():
        report.append(
            "<p>矩阵按行显示实际结局，按列显示预测类别。"
            "概率图按各模型得分从低到高排列，颜色表示实际结局，虚线为固定阈值。</p>"
        )
        report.append('<div class="grid">')
        for name in MODELS:
            report.append(_plot("confusion-" + name.lower(), f"{name} 混淆矩阵"))
            report.append(_plot("scores-" + name.lower(), f"{name} 逐例预测概率"))
        report.append("</div>")
    if "centers" in tables:
        report += [
            "<h2>留出组分中心评价</h2>",
            _show(
                tables["centers"][
                    [
                        "center",
                        "model",
                        "n",
                        "positive_n",
                        "auc",
                        "brier",
                        "seen_in_training",
                        "status",
                    ]
                ]
            ),
            "<p>seen_in_training 表示该中心也有患者参与训练。"
            "异质性检验只纳入方差可估计且大于零的中心。"
            "逐中心排除分析使用同一个已拟合模型。</p>",
            _show(tables["heterogeneity"]),
        ]
    report += [
        '<h2 id="baseline">临床统计</h2>',
        "<p>基线表按训练与留出组比较。连续变量显示中位数及四分位数，分类变量显示各水平的例数和比例。"
        "缺失值单独计数。</p>",
        _show(
            tables["table1"][
                [
                    "feature",
                    "train",
                    "holdout",
                    "train_missing",
                    "holdout_missing",
                    "test",
                    "p_value",
                ]
            ]
        ),
        "<h3>训练组单因素分析</h3>",
        "<p>连续变量的秩二列相关为正时，阳性组取值倾向于更高。分类变量使用 Cramér’s V。"
        "q_bh 为同一张表内的多重检验调整值。</p>",
        _show(
            tables["univariate"][
                [
                    "feature",
                    "negative",
                    "positive",
                    "test",
                    "effect_type",
                    "effect",
                    "p_value",
                    "q_bh",
                ]
            ]
        ),
        "<h3>训练组多因素 Logistic 回归</h3>",
    ]
    if summary["odds_scope"] == "exploratory":
        report.append(
            "<p>协变量来自训练筛选，OR 和 95% Wald 区间仅供探索，未校正变量筛选的影响。</p>"
        )
    else:
        report.append("<p>按预先指定的协变量估算 OR 和 95% Wald 区间。</p>")
    report += [
        "<p>本表用完整病例作无惩罚估计。预测模型使用折内填补和 L2 正则化，系数另列。</p>",
        _show(tables["odds_ratios"]),
        '<h2 id="explain">Logistic 预测解释</h2>',
        f"<p>经方差与相关性过滤后采用 {escape(cfg['method'])}，最终保留 "
        f"{len(summary['selected'])} 项。原始尺度截距为 {model['intercept']:.5g}。"
        "每个分类指示项在对应水平取 1，其余取 0。</p>",
        _show(
            tables["coefficients"][["key", "name", "coefficient", "standardized_coefficient"]],
            limit=len(model["terms"]),
        ),
    ]
    if summary["n_holdout_novel_category"]:
        report.append(
            f"<p><strong>留出组有 {summary['n_holdout_novel_category']} 人出现训练时未见的类别，"
            "对应指示项按训练参照水平编码。</strong></p>"
        )
    report += [
        _plot("shap", "基于训练均值的线性 SHAP，按留出组平均绝对对数优势贡献排序，最多显示 20 项"),
        "<p>列线图中，先按顶部刻度读取各项分值，再用总分查找预测概率。"
        "多页图需合并所有页的分值。</p>",
    ]
    for page in range(0, len(model["terms"]), 14):
        name = "nomogram" if not page else f"nomogram-{page // 14 + 1}"
        report.append(_plot(name, "训练模型列线图"))
    report += [
        '<h2 id="files">导出结果</h2>',
        '<div class="links"><a href="summary.json">分析参数与病例流</a>'
        '<a href="model.json">Logistic 方程</a>',
        *(f'<a href="tables/{name}.csv">{_LABELS[name]}</a>' for name in tables),
        "</div></body></html>",
    ]
    (stage / "index.html").write_text("\n".join(report), encoding="utf-8")
