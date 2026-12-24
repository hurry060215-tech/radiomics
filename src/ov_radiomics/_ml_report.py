"""Save and reopen fitted comparisons, including audit tables and local scientific plots."""

import hashlib
import json
from html import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ._ml_estimators import FittedModel, optional, registry
from ._ml_scores import METRICS
from ._native_common import clean_json
from .plot_style import CATEGORICAL, COLORS, style_axes

_SCHEMA = "ov-radiomics.comparison.v1"
_TABLES = {
    "metrics": "模型评价",
    "predictions": "留出预测",
    "oof_predictions": "折外预测",
    "cv_results": "交叉验证",
    "folds": "患者与分折",
    "inner_folds": "内层分折",
    "category_audit": "折内新分类水平",
    "selection_stability": "特征选择频率",
    "selection": "各折入选特征",
    "tuning": "内层参数搜索",
    "resources": "计算资源",
    "learning_curve": "学习曲线",
    "ovr": "各类别对其余类别",
    "exclusions": "排除记录",
}


def learning_curve(result, ax):
    """Plot validation performance against patient counts on the same outer assignments."""
    if result.learning_curve.empty:
        raise ValueError("Supply learning_sizes when fitting the comparison.")
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots(figsize=(7, 4.6))
    style_axes(ax)
    for i, (model, table) in enumerate(result.learning_curve.groupby("model", sort=False)):
        grouped = table.groupby("fraction")
        ax.errorbar(
            grouped.n_training.mean(),
            grouped.score.mean(),
            yerr=grouped.score.std().fillna(0),
            marker="o",
            color=CATEGORICAL[i % len(CATEGORICAL)],
            label=model,
            capsize=3,
        )
    ax.set(
        xlabel="Training patients (mean)",
        ylabel=METRICS[result.task],
        title="Outer-fold score by development size",
    )
    ax.legend(frameon=False)
    return ax


def _plot_report(result, folder):
    from matplotlib.figure import Figure

    def export(ax, name):
        for ext in ("png", "pdf"):
            ax.figure.savefig(
                folder / f"{name}.{ext}", bbox_inches="tight", dpi=165, facecolor="white"
            )
        ax.figure.clear()

    def axes():
        return Figure(figsize=(6.7, 4.8)).subplots()

    panels = []
    if not result.learning_curve.empty:
        export(learning_curve(result, axes()), "learning")
        panels.append(("learning", "逐折学习曲线，误差线为折间标准差"))
    source = result.predictions if not result.predictions.empty else result.pooled_oof
    for number, (group, rows) in enumerate(source.groupby("group", sort=True), 1):
        prefix = f"group-{number}"
        where = "训练折外" if result.predictions.empty else f"留出组 {group}"
        if result.task == "regression":
            known = rows.loc[rows.y_true.notna()]
            if known.empty:
                continue
            ax = style_axes(axes())
            for i, (name, frame) in enumerate(known.groupby("model", sort=True)):
                ax.scatter(
                    frame.y_true,
                    frame.prediction,
                    color=CATEGORICAL[i % len(CATEGORICAL)],
                    alpha=0.6,
                    s=18,
                    label=name,
                )
            limits = [known.y_true.min(), known.y_true.max()]
            ax.plot(limits, limits, "--", color=COLORS["neutral"])
            ax.legend(frameon=False)
            ax.set(title="Observed and predicted values", xlabel="Observed", ylabel="Predicted")
            export(ax, prefix)
            panels.append((prefix, where + " · 实测与预测值"))
            continue
        targets = result.classes if result.task == "multiclass" else result.classes[1:]
        for i, label in enumerate(targets):
            if rows.y_true.dropna().eq(result.classes.index(label)).nunique() != 2:
                continue
            suffix = " · " + label + " 对其余类别" if result.task == "multiclass" else ""
            selected = "oof" if result.predictions.empty else group
            for plot, title in (("roc", "ROC"), ("calibration", "校准曲线"), ("dca", "决策曲线")):
                name = f"{prefix}-{i}-{plot}"
                options = {"ylim": (-0.1, 1.0)} if plot == "dca" else {}
                ax = getattr(result, "plot_" + plot)(
                    group=selected, target_class=label, ax=axes(), **options
                )
                export(ax, name)
                panels.append((name, where + suffix + " · " + title))
    return panels


def _html(result, folder):
    panels = _plot_report(result, folder / "figures")
    links = "".join(
        f'<a href="tables/{key}.csv">{name}</a>'
        for key, name in _TABLES.items()
        if not getattr(result, key).empty
    )
    gallery = "".join(
        f'<figure><a href="figures/{name}.png"><img src="figures/{name}.png" '
        f'alt="{escape(label)}"></a><figcaption>{escape(label)} · '
        f'<a href="figures/{name}.pdf">PDF</a></figcaption></figure>'
        for name, label in panels
    )

    def show(frame):
        return (
            '<div class="scroll">'
            + frame.to_html(
                index=False, na_rep="—", escape=True, border=0, float_format=lambda x: f"{x:.4g}"
            )
            + "</div>"
        )

    summary = result.summary
    metadata = result.config
    metric = METRICS[result.task]
    order = result.cv_results.groupby("model", sort=False).score.agg(["mean", "std"]).reset_index()
    order = order.sort_values("mean", ascending=result.task == "regression")
    reliability = result.selection_stability.sort_values("frequency", ascending=False).head(20)
    fields = [
        name
        for name in (
            "stage",
            "group",
            "model",
            "backend",
            "n_predicted",
            "n_missing",
            "n",
            "status",
            metric,
            "ci_low",
            "ci_high",
            "accuracy",
            "sensitivity",
            "specificity",
            "macro_f1",
            "mae",
            "r2",
            "brier",
        )
        if name in result.metrics
    ]
    text = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>患者分组模型比较</title><style>",
        "body{max-width:70rem;margin:auto;padding:2rem 4vw;color:#203342;"
        "font:16px/1.7 system-ui,sans-serif}h1,h2{color:#176b75}.scroll{overflow:auto}"
        "table{border-collapse:collapse;width:100%}td,th{white-space:nowrap;text-align:right;"
        "padding:.5rem;border-bottom:1px solid #d8e1e5}a{color:#165e66;margin-right:1rem}"
        ".figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,25rem),1fr));"
        "gap:1.5rem}figure{margin:0}img{width:100%}pre{padding:1rem;background:#edf5f4;"
        "white-space:pre-wrap;overflow-wrap:anywhere}</style><body><h1>患者分组模型比较</h1>",
        "<p>内置模拟数据，供流程演示。</p>" if metadata["synthetic"] else "",
        f"<p>训练 {summary['n_train']} 人，留出预测 {summary['n_holdout']} 人。"
        f"训练时因结局缺失排除 {summary['n_excluded']} 人。"
        "多次观测按患者平均后评价，留出组结局缺失时仍保留预测。</p>",
        f"<h2>按训练折外表现选模</h2><p>各模型共用 {metadata['cv']} 折，重复 "
        f"{metadata['repeats']} 次。按各外层折 {metric} 的均值，选出 "
        f"<strong>{escape(result.best_model)}</strong>。下表为折均值和折间标准差。</p>",
        show(order),
        "<h2>患者级评价</h2>",
        "<p>oof 汇总同一患者在各次重复中的折外预测，holdout 使用完整训练组的拟合结果。"
        "类别缺失或统计量无定义时以横线表示。分组明细见下载表格。</p>",
        show(result.metrics[fields]),
    ]
    if not result.category_audit.empty:
        text.extend(
            [
                "<h2>折内新分类水平</h2>",
                "<p>内部验证中的新水平映射到该训练子集的众数（training_mode）。"
                "未参与预测的变量标为 unused。计数按观测行计算，跨折、重复和学习曲线不可直接相加。"
                "最终留出和新数据只接受模型所需变量的已知水平。</p>",
                show(result.category_audit.head(20)),
            ]
        )
    if result.classes:
        text.append(
            f"<p>类别顺序为 {escape(str(result.classes))}。二分类与逐类二分类阈值为 "
            f"{metadata['threshold']:.4g}。多分类决策使用最大概率。</p>"
        )
    if not result.ovr.empty:
        text.extend(
            [
                "<h2>各类别与其余类别</h2>",
                show(
                    result.ovr[
                        [
                            "group",
                            "model",
                            "label",
                            "positive_n",
                            "auc",
                            "sensitivity",
                            "specificity",
                        ]
                    ]
                ),
            ]
        )
    text.extend(
        [
            "<h2>外层训练折中的特征选择频率</h2>",
            show(reliability),
            "<h2>最终参数</h2><pre>"
            + escape(json.dumps(metadata["best_params"], ensure_ascii=False, indent=2))
            + "</pre>",
            '<section class="figures">' + gallery + "</section>",
            "<h2>表格和复算资料</h2><p>" + links + "</p>",
            '<p><a href="manifest.json">训练设置与文件摘要</a></p>',
            "<p>文件夹含逐例预测和分组编号，仅在获授权环境中使用。</p></body></html>",
        ]
    )
    (folder / "index.html").write_text("".join(text), encoding="utf-8")


def _digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _write(path, data):
    path.write_text(
        json.dumps(clean_json(data), allow_nan=False, ensure_ascii=False), encoding="utf8"
    )


def save(result, directory):
    """Publish the complete comparison atomically to a fresh directory."""
    destination = directory.expanduser().resolve()
    if destination.exists():
        raise FileExistsError("Choose a new model comparison directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "comparison"
        folder.mkdir()
        for name in ("tables", "models", "figures"):
            (folder / name).mkdir()
        versions = {}
        for package in (
            "ov-radiomics",
            "numpy",
            "pandas",
            "scikit-learn",
            "joblib",
            "optuna",
            "xgboost",
            "lightgbm",
            "catboost",
            "imbalanced-learn",
        ):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                pass
        for key, frame in result.tables.items():
            frame.to_csv(folder / "tables" / f"{key}.csv", index=False)
        _write(folder / "summary.json", result.summary)
        for index, model in enumerate(result.models.values()):
            spec = dict(
                name=model.name,
                backend=model.backend,
                transformer=model.transformer,
                task=model.task,
                classes=model.classes,
                protocol=model.protocol,
            )
            stem = folder / "models" / str(index)
            if model.backend == "rust":
                spec["estimator"] = model.estimator
            else:
                optional("joblib", "ml").dump(
                    model.estimator, stem.with_suffix(".joblib"), compress=3
                )
            _write(stem.with_suffix(".json"), spec)
        _html(result, folder)
        files = {
            p.relative_to(folder).as_posix(): _digest(p) for p in folder.rglob("*") if p.is_file()
        }
        _write(
            folder / "manifest.json",
            dict(
                schema=_SCHEMA,
                config=result.config,
                summary=result.summary,
                versions=versions,
                sha256=files,
            ),
        )
        if destination.exists():
            raise FileExistsError("A comparison already occupies this directory.")
        folder.rename(destination)
    return result.summary


def load_comparison(directory, trusted):
    from .ml import Comparison

    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("schema") != _SCHEMA:
        raise ValueError("Unsupported model comparison format.")
    config = manifest["config"]
    supported = registry(config["task"])
    names = config["models"]
    if not names or not set(names) <= set(supported) or len(set(names)) != len(names):
        raise ValueError("Unknown or duplicate model names in the manifest.")

    def verified(name):
        path = directory / name
        if not path.is_file() or _digest(path) != manifest["sha256"].get(name):
            raise ValueError("Missing or modified comparison file: " + name)
        return path

    summary = json.loads(verified("summary.json").read_bytes())
    threshold = config["threshold"] if config["classes"] else None
    if summary != manifest["summary"] or summary["threshold"] != threshold:
        raise ValueError("Saved model decision settings disagree with the comparison summary.")

    pipelines = {}
    for i, name in enumerate(names):
        state = json.loads(verified(f"models/{i}.json").read_bytes())
        if (
            name != state["name"]
            or state["backend"] != config["backends"][name]
            or state["task"] != config["task"]
            or state["classes"] != config["classes"]
            or state["backend"] not in ("rust", "python")
        ):
            raise ValueError("Estimator identity disagrees with the comparison manifest.")
        if state["backend"] == "python":
            if trusted is not True:
                raise ValueError("Only load Joblib from a trusted local source with trusted=True.")
            state["estimator"] = optional("joblib", "ml").load(verified(f"models/{i}.joblib"))
        pipelines[name] = FittedModel(**state)
    tables = {}
    strings = {
        "patient_id",
        "sample_id",
        "group",
        "label",
        "model",
        "feature",
        "reference",
        "params",
        "fold_scores",
    }
    if config["classes"]:
        strings.update(["prediction", "outcome"])
    for key in _TABLES:
        filename = "tables/" + key + ".csv"
        if (
            key == "category_audit"
            and "cv_unknown" not in config
            and filename not in manifest["sha256"]
        ):
            # Comparisons saved before fold-level category auditing were strict.
            tables[key] = pd.DataFrame()
            continue
        path = verified(filename)
        if path.stat().st_size <= 2:
            tables[key] = pd.DataFrame()
        else:
            tables[key] = pd.read_csv(
                path,
                dtype={col: str for col in strings},
                keep_default_na=False,
                na_values=[""],
                **(
                    {"float_precision": "round_trip"}
                    if int(pd.__version__.split(".")[0]) < 3
                    else {}
                ),
            )
    if manifest["summary"]["best_model"] not in pipelines:
        raise ValueError("Unknown chosen model.")
    return Comparison(config, pipelines, manifest["summary"]["best_model"], **tables)
