"""Local study folders and human-readable progress from outputs produced by the tools."""

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT = "radiomics-project.json"
SCHEMA = "ov-radiomics.project.v1"


def create_project(folder):
    """Create a new study in a fresh directory, never adopt an unrelated folder."""
    path = Path(folder).resolve()
    path.mkdir(exist_ok=False)
    data = {"schema": SCHEMA, "created": datetime.now(timezone.utc).isoformat()}
    (path / PROJECT).write_text(json.dumps(data, indent=2), encoding="utf8")
    return path


def open_project(folder):
    path = Path(folder).resolve()
    info = path / PROJECT
    if not info.is_file() or info.is_symlink():
        raise ValueError("请选择含 radiomics-project.json 的研究目录。")
    data = json.loads(info.read_text(encoding="utf8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("项目版本无法识别。")
    return path


def read_json(path):
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_progress(path, data):
    """A reader reopening a project sees either complete snapshot, even mid-run."""
    with NamedTemporaryFile(
        mode="w", encoding="utf8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    try:
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def runs(folder):
    """Discover local receipts only. Opening a project never imports or runs a recipe."""
    root = open_project(folder)
    entries = []
    for path in root.iterdir():
        if not path.is_dir() or path.resolve().parent != root:
            continue
        receipt = read_json(path / "receipt.json")
        if receipt.get("status") in ("success", "failed", "running", "cancelled"):
            entries.append((path, receipt))
    return sorted(entries, key=lambda pair: str(pair[1].get("started", "")), reverse=True)


def rows(path):
    if path.is_file() and path.stat().st_size:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def reasons(items, field):
    counts = Counter(record.get(field) or "原因见质量记录" for record in items)
    return "；".join(f"{name} × {n}" for name, n in counts.most_common(5))


def population(output):
    """Display observed units only. A record or lesion must not be called a patient."""
    evaluation = read_json(output / "evaluation/metrics.json").get("overall")
    if evaluation:
        missing = evaluation["missing_labels"]
        return dict(
            total=evaluation["predicted"],
            included=evaluation["scored"],
            excluded=missing,
            unit="患者",
            reason="随访结局缺失" if missing else "",
        )
    predicted = read_json(output / "predictions/patient-flow.json").get("patient_predictions")
    if predicted is not None:
        return dict(total=predicted, included=predicted, excluded=0, unit="预测患者", reason="")
    for folder in ("report", "data", "delta", "icc", "extraction"):
        path = output / folder
        summary = read_json(
            path / ("provenance.json" if folder == "extraction" else "summary.json")
        )
        if "n_input" in summary:
            details = rows(path / ("failures.csv" if folder == "extraction" else "exclusions.csv"))
            return dict(
                total=summary["n_input"],
                included=summary["n_included"],
                excluded=summary["n_excluded"],
                unit={"extraction": "影像", "report": "患者"}.get(
                    folder, summary.get("unit", "记录")
                ),
                reason=reasons(details, "error" if folder == "extraction" else "reason"),
            )
        if "n_pairs" in summary:
            n = summary["n_pairs"]
            return dict(total=n, included=n, excluded=0, unit="配对记录", reason="")
    for name, field, ok in (
        ("paired-regions/pair-qc.csv", "status", "ok"),
        ("extraction/diagnostics.csv", "ok", "true"),
    ):
        data = list(rows(output / name))
        if data:
            failed = [r for r in data if r[field].lower() != ok]
            return dict(
                total=len(data),
                included=len(data) - len(failed),
                excluded=len(failed),
                unit="影像",
                reason=reasons(failed, "error"),
            )
    for name, unit in (("inputs/cohort.csv", "配对影像"), ("dicom/cohort.csv", "转换影像")):
        count = sum(1 for _ in rows(output / name))
        if count:
            return dict(total=count, included=count, excluded=0, unit=unit, reason="")
    return {}


def describe(flow):
    if not flow:
        return "本步骤没有病例计数"
    text = f"{flow['unit']} {flow['total']} · 纳入 {flow['included']} · 排除 {flow['excluded']}"
    if flow.get("reason"):
        text += " · " + flow["reason"]
    return text


def step_name(args):
    command = Path(args[1]).name
    if command == "-m":
        return {
            "ov_radiomics.study": "二分类研究",
            "ov_radiomics.survival": "生存分析",
            "ov_radiomics.filters": "滤波特征提取",
            "ov_radiomics.dicom": "DICOM 转换",
        }.get(args[2], args[2])
    if command == "analysis_io.py" and args[2] == "dispatch":
        return {
            "study": "统计与模型比较",
            "survival": "生存分析",
            "delta": "纵向变化",
            "icc": "阅片一致性",
        }[args[args.index("--") - 1]]
    if command in ("demo.py", "cohort_io.py", "analysis_io.py", "external_validation.py"):
        return {
            "generate": "生成模拟队列",
            "report": "生成图文报告",
            "prepare": "核对影像与队列",
            "study": "连接临床资料",
            "assemble": "核对并合并表格",
            "delta": "纵向变化",
            "export": "导出推理包",
            "predict": "锁定预测",
            "evaluate": "接入结局",
            "verify": "复核归档",
            "templates": "生成外院模板",
        }.get(args[2], args[2])
    return {
        "nifti_extract.py": "影像特征提取",
        "ct_clinical_fusion.py": "比较影像、临床和联合模型",
        "train_table.py": "训练与留出评价",
        "paired_roi_ring.py": "瘤内与瘤周",
        "repeated_roi_icc.py": "重复勾画一致性",
    }.get(command, command)


def next_step(output, status):
    if status == "running":
        return "尚未记录完成状态，请核对运行日志。"
    if status == "cancelled":
        return "本次分析已取消，目录内可能包含不完整的文件。请核对日志并在新目录重新运行。"
    if status == "failed":
        return "打开运行日志和失败清单，核对输入与参数后在新目录重试。"
    if (output / "inference/model.rad-inference").is_file():
        return "在接收端导入推理包，核对无标签特征和测量协议。"
    if (output / "templates").is_dir():
        return "填写模板中的研究字段和无结局数据，再进行盲态预测。"
    activity = read_json(output / "receipt.json").get("activity", [])
    if activity and activity[-1]["name"] == "复核归档":
        return "查看归档复核记录，保存独立校验摘要。"
    if (output / "predictions").exists():
        return "另存预测锁摘要。取得随访结局后，在外院验证中进行揭盲评价。"
    if (output / "evaluation").exists():
        return "另存评价锁摘要，核对缺失随访和分中心结果，再复核归档。"
    if (output / "model/best-model.rad").exists():
        return "查看留出评价，核对阈值，再到模型验证页导出推理包。"
    if (output / "report/index.html").exists():
        return "打开分析报告，核对人群、参数和图表。"
    if (output / "dicom/cohort.csv").exists():
        return "核对轮廓叠加图和几何报告，再使用生成的 cohort.csv 提取特征。"
    if (output / "data/cohort.csv").exists():
        return "核对缺失值，再将合并表用于统计建模或生存分析。"
    if (output / "icc/icc-features.csv").exists():
        return "核对置信区间与重复输入标记，再确定稳定特征。"
    return "核对结果表，按研究编号连接临床资料后进入统计与建模。"
