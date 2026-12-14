"""Chinese tkinter form for the existing blind prediction and delayed evaluation workflow."""

import re
from tkinter import StringVar, messagebox, ttk

if __package__:
    from .validation_fields import (
        fresh_run_directory,
        input_path,
        note,
        path_field,
        script_command,
        text_field,
    )
else:
    from validation_fields import (
        fresh_run_directory,
        input_path,
        note,
        path_field,
        script_command,
        text_field,
    )

STUDY_TYPES = {
    "独立外院队列": "independent_site",
    "回顾性时间留出": "retrospective_temporal",
    "合成演示数据": "synthetic",
}
CSV = (("CSV 表格", "*.csv"),)
JSON = (("JSON 配置", "*.json"),)
MODEL = (("Radiomics 模型", "*.rad-inference *.rad"),)


def retained_sha(value, label):
    digest = value.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{label}须为独立保存的 64 位十六进制 SHA-256。")
    return digest


def locked_folder(value, label, child, lock_name):
    selected = input_path(value, label, folder=True)
    for path in (selected, selected / child):
        if (path / lock_name).is_file():
            return path
    raise ValueError(f"{label}中未找到 {lock_name}。请选择结果子目录或上次的向导任务目录。")


def external_command(action, fields, output):
    if action == "templates":
        return script_command(
            "external_validation.py", "templates", "--output", output / "templates"
        )
    if action == "predict":
        model = input_path(fields["model"], "锁定模型")
        study = input_path(fields["study"], "无结局研究 JSON")
        study_type = STUDY_TYPES.get(fields["study_type"])
        if not study_type:
            raise ValueError("请选择符合此次数据来源的研究类型。")
        args = [
            "predict",
            "--model",
            model,
            "--study",
            study,
            "--study-type",
            study_type,
            "--output",
            output / "predictions",
        ]
        dev, site = fields["development_linkage"].strip(), fields["external_linkage"].strip()
        if bool(dev) != bool(site):
            raise ValueError("共享键核查需要同时提供开发端和接收端的关联表。")
        if dev:
            args.extend(
                [
                    "--development-linkage",
                    input_path(dev, "开发端关联表"),
                    "--external-linkage",
                    input_path(site, "接收端关联表"),
                ]
            )
    elif action == "evaluate":
        run = locked_folder(fields["run"], "既有预测目录", "predictions", "prediction-lock.json")
        labels = input_path(fields["labels"], "结局 CSV")
        args = [
            "evaluate",
            "--run",
            run,
            "--labels",
            labels,
            "--expected-lock-sha256",
            retained_sha(fields["lock_sha"], "预测锁摘要"),
            "--output",
            output / "evaluation",
        ]
        if fields["labels_sha"].strip():
            args.extend(
                ["--expected-labels-sha256", retained_sha(fields["labels_sha"], "结局表摘要")]
            )
    elif action == "verify":
        run = locked_folder(fields["run"], "既有预测目录", "predictions", "prediction-lock.json")
        evaluation = locked_folder(
            fields["evaluation"], "既有评价目录", "evaluation", "evaluation-lock.json"
        )
        args = [
            "verify",
            "--run",
            run,
            "--evaluation",
            evaluation,
            "--expected-evaluation-sha256",
            retained_sha(fields["evaluation_sha"], "评价锁摘要"),
        ]
    else:
        raise ValueError("未知的验证操作。")
    return script_command("external_validation.py", *args)


class ExternalPage(ttk.Frame):
    def __init__(self, parent, run_jobs):
        super().__init__(parent, padding=(14, 10))
        self.run_jobs = run_jobs
        self.columnconfigure(1, weight=1)
        self.output_parent = path_field(self, 0, "结果保存位置")
        note(self, 1, "选择已有的父目录。每次执行都会新建一个任务目录，存放运行记录和本次结果。")
        book = ttk.Notebook(self)
        self.book = book
        book.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.fields = {}
        for key, label, build in (
            ("templates", "字段模板", self.templates),
            ("predict", "盲态预测", self.predict),
            ("evaluate", "揭盲评价", self.evaluate),
            ("verify", "复核归档", self.verify),
        ):
            panel = ttk.Frame(book, padding=(12, 10))
            panel.columnconfigure(1, weight=1)
            book.add(panel, text=label)
            self.fields[key] = build(panel)
            action = {
                "templates": "生成模板",
                "predict": "运行并锁定预测",
                "evaluate": "核对预测锁并评价",
                "verify": "复核两阶段归档",
            }[key]
            ttk.Button(panel, text=action, command=lambda k=key: self.submit(k)).grid(
                row=panel.grid_size()[1], column=0, columnspan=3, sticky="w", pady=(7, 2)
            )
        book.select(1)

    @staticmethod
    def templates(panel):
        note(
            panel,
            0,
            "生成研究 JSON、特征表、临床表、"
            "独立结局表和可选的两端关联表模板。替换示例字段后再进行盲态预测。",
        )
        return {}

    @staticmethod
    def predict(panel):
        note(
            panel,
            0,
            "仅输入模型和无结局的研究配置。预测完成后，将日志中 "
            "prediction-lock.json 对应的 SHA-256 另存，供接收结局时核对。",
        )
        model = path_field(panel, 1, "锁定模型", patterns=MODEL)
        study = path_field(panel, 2, "无结局研究 JSON", patterns=JSON)
        kind = StringVar(master=panel)
        ttk.Label(panel, text="研究类型").grid(row=3, column=0, sticky="w")
        ttk.Combobox(panel, state="readonly", values=tuple(STUDY_TYPES), textvariable=kind).grid(
            row=3, column=1, columnspan=2, sticky="ew", pady=3
        )
        dev = path_field(panel, 4, "开发端关联表（可选）", patterns=CSV)
        site = path_field(panel, 5, "接收端关联表（可选）", patterns=CSV)
        note(
            panel,
            6,
            "需要检查共享匹配键时，两端关联表成对提供。"
            "预测结果位于本次任务目录的 predictions 子目录。",
        )
        return dict(
            model=model,
            study=study,
            study_type=kind,
            development_linkage=dev,
            external_linkage=site,
        )

    @staticmethod
    def evaluate(panel):
        note(
            panel,
            0,
            "收到结局后可另日打开本页。选择先前的预测任务或 "
            "predictions 子目录，粘贴预测时独立保存的锁摘要。",
        )
        run = path_field(panel, 1, "既有预测目录")
        lock = text_field(panel, 2, "预测锁 SHA-256")
        labels = path_field(panel, 3, "结局 CSV（ID,target）", patterns=CSV)
        labels_sha = text_field(panel, 4, "结局表 SHA-256（可选）")
        note(
            panel,
            5,
            "评价结果写到新任务的 evaluation 子目录；请另存日志中 "
            "evaluation-lock.json 对应的 SHA-256。",
        )
        return dict(run=run, lock_sha=lock, labels=labels, labels_sha=labels_sha)

    @staticmethod
    def verify(panel):
        note(
            panel,
            0,
            "使用此前独立保存的评价锁 SHA-256，"
            "复核评价文件及其引用的预测锁。无需再次提供模型或结局。",
        )
        run = path_field(panel, 1, "既有预测目录")
        evaluation = path_field(panel, 2, "既有评价目录")
        digest = text_field(panel, 3, "评价锁 SHA-256")
        return dict(run=run, evaluation=evaluation, evaluation_sha=digest)

    def submit(self, action):
        try:
            output = fresh_run_directory(
                self.output_parent.get(),
                {
                    "templates": "外院模板",
                    "predict": "外院预测",
                    "evaluate": "外院评价",
                    "verify": "外院复核",
                }[action],
            )
            values = {k: v.get() for k, v in self.fields[action].items()}
            cmd = external_command(action, values, output)
        except (ValueError, OSError) as exc:
            messagebox.showerror("请核对输入", str(exc), parent=self)
            return
        self.run_jobs([cmd], output)
