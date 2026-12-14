"""Desktop entry points for DICOM input, manifest extraction, ICC and model export."""

from tkinter import messagebox, ttk

from cohort_io import extract_command
from measurement import Measurement
from study_pages import CSV, TITLES, action_row, choice, run_io, run_module
from validation_fields import (
    fresh_run_directory,
    input_path,
    note,
    path_field,
    script_command,
    text_field,
)


class ImagePage(ttk.Frame):
    def __init__(self, parent, submit, mode):
        super().__init__(parent, padding=(16, 12))
        self.mode, self.run_jobs = mode, submit
        self.columnconfigure(1, weight=1)
        self.fields = {}
        if mode == "dicom":
            note(self, 0, "选择一个单帧 CT 或 MR 序列及对应的 RTSTRUCT。请使用研究编号。")
            self.fields["series"] = path_field(self, 1, "序列文件夹")
            self.fields["rt"] = path_field(self, 2, "RTSTRUCT", patterns=(("DICOM", "*.dcm"),))
            self.fields["sample"] = text_field(self, 3, "影像编号")
            self.fields["patient"] = text_field(self, 4, "患者编号")
            self.fields["roi"] = text_field(self, 5, "ROI 序号")
            self.fields["uid"] = text_field(self, 6, "序列 UID（可选）")
        elif mode == "manifest":
            note(self, 0, "清单须含 sample_id、patient_id、image、mask。每行 roi_label 优先。")
            self.fields["cohort"] = path_field(self, 1, "影像与 ROI 清单", patterns=CSV)
            self.fields["label"] = text_field(self, 2, "默认 ROI 标签", "1")
            self.fields["bins"] = text_field(self, 3, "灰度分箱数", "32")
            self.fields["jobs"] = text_field(self, 4, "并行数", "1")
            self.measurement = Measurement(self)
            self.measurement.grid(row=5, column=0, columnspan=3, sticky="ew", pady=8)
        elif mode == "reader":
            note(
                self,
                0,
                "每个目录含 images 和 masks 两个文件夹。按文件名核对同一影像的两份勾画。"
                "相同掩膜会标为重复计算对照。",
            )
            self.fields["first"] = path_field(self, 1, "第一份勾画目录")
            self.fields["second"] = path_field(self, 2, "第二份勾画目录")
            self.fields["kind"] = choice(self, 3, "ICC 类型", ("ICC(2,1)", "ICC(3,1)"))
            for row, (key, label, initial) in enumerate(
                (
                    ("label", "ROI 标签", "1"),
                    ("bins", "灰度分箱数", "32"),
                    ("confidence", "置信水平", "0.95"),
                    ("threshold", "保留阈值", "0.75"),
                ),
                4,
            ):
                self.fields[key] = text_field(self, row, label, initial)
        elif mode == "export":
            note(
                self,
                0,
                "选择本院训练得到的 .rad 模型。向导导出单独的 .rad-inference 推理包并重新加载核对。"
                "依赖逐例训练记录的模型会被拒绝。",
            )
            self.fields["model"] = path_field(
                self, 1, "完整模型", patterns=(("审计模型", "*.rad"),)
            )
        self.output_parent = action_row(self, 9, self.submit, TITLES[mode])

    def command(self, output):
        fields = {key: value.get().strip() for key, value in self.fields.items()}
        if self.mode == "export":
            return run_io(
                "export",
                "--model",
                input_path(fields["model"], "模型"),
                "--output",
                output / "inference",
            )
        if self.mode == "dicom":
            if not fields["sample"] or not fields["patient"] or not fields["roi"]:
                raise ValueError("请指定影像编号、患者编号和 ROI 序号。")
            cmd = run_module(
                "dicom",
                "--series-dir",
                input_path(fields["series"], "序列", folder=True),
                "--rtstruct",
                input_path(fields["rt"], "RTSTRUCT"),
                "--sample-id",
                fields["sample"],
                "--patient-id",
                fields["patient"],
                "--roi-number",
                int(fields["roi"]),
                "--output",
                output / "dicom",
            )
            if fields["uid"]:
                cmd.extend(["--series-uid", fields["uid"]])
            return cmd
        if self.mode == "manifest":
            return extract_command(
                input_path(fields["cohort"], "清单"),
                output / "extraction",
                label=int(fields["label"]),
                bins=int(fields["bins"]),
                jobs=int(fields["jobs"]),
                **self.measurement.values(),
            )
        args = []
        for key in ("first", "second"):
            args.extend(["--" + key, input_path(fields[key], "勾画目录", folder=True)])
        for key in ("label", "bins", "kind", "confidence", "threshold"):
            args.extend(["--" + key, fields[key]])
        return script_command("repeated_roi_icc.py", *args, "--output", output / "icc")

    def submit(self):
        try:
            output = fresh_run_directory(self.output_parent.get(), TITLES[self.mode])
            self.run_jobs([self.command(output)], output)
        except (ValueError, OSError) as exc:
            messagebox.showerror("请核对输入", str(exc), parent=self)
