"""Chinese tkinter form for paired intralesional and peritumoral extraction."""

import math
from tkinter import BooleanVar, messagebox, ttk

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


def region_command(fields, output):
    cohort = input_path(fields["cohort"], "影像与 ROI 清单")
    try:
        inner, outer, drift = (float(fields[k]) for k in ("inner_mm", "outer_mm", "drift"))
        bins, label = (int(fields[k]) for k in ("bins", "label"))
    except ValueError as exc:
        raise ValueError("半径和容差请填写数值，灰度箱数和 ROI 标签请填写正整数。") from exc
    if not all(math.isfinite(x) for x in (inner, outer, drift)):
        raise ValueError("半径和容差必须是有限数值。")
    if not 0 <= inner < outer:
        raise ValueError("外环半径须大于内环半径，内环半径须大于或等于 0 mm。")
    if drift < 0 or bins < 1 or not 1 <= label <= 4294967295:
        raise ValueError("容差须大于或等于 0，灰度箱数须为正整数，ROI 标签范围为 1 至 4294967295。")
    args = [
        "--cohort",
        cohort,
        "--inner-mm",
        inner,
        "--outer-mm",
        outer,
        "--bin-count",
        bins,
        "--roi-label",
        label,
        "--max-header-drift-mm",
        drift,
        "--output",
        output / "paired-regions",
    ]
    if fields["full"]:
        args.append("--full")
    if fields["preview"]:
        args.append("--preview")
    return script_command("paired_roi_ring.py", *args)


class RegionsPage(ttk.Frame):
    def __init__(self, parent, run_jobs):
        super().__init__(parent, padding=(14, 10))
        self.run_jobs = run_jobs
        self.columnconfigure(1, weight=1)
        note(
            self,
            0,
            "对同一影像中的病灶 ROI 与物理外环成对提取。"
            "每个成功样本在结果表占一行，两个区域使用不同列前缀。",
        )
        cohort = path_field(self, 1, "影像与 ROI 清单", patterns=(("CSV 清单", "*.csv"),))
        note(
            self,
            2,
            "必需列：sample_id、patient_id、image、mask。"
            "图像和掩膜路径相对于清单；organ_mask 可限制外环，roi_label 可逐行指定标签。",
        )
        params = ttk.LabelFrame(self, text="测量参数", padding=(10, 7))
        params.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(2, 6))
        params.columnconfigure(1, weight=1, pad=10)
        params.columnconfigure(3, weight=1)
        self.fields = dict(
            cohort=cohort,
            inner_mm=text_field(params, 0, "内环半径（mm）", "0", span=1),
            outer_mm=text_field(params, 0, "外环半径（mm）", "3", column=2, span=1),
            bins=text_field(params, 1, "灰度箱数", "32", span=1),
            label=text_field(params, 1, "默认 ROI 标签", "1", column=2, span=1),
            drift=text_field(params, 2, "最大头文件偏差（mm）", "0", span=1),
        )
        note(
            params,
            3,
            "外环包含距离大于内半径、且小于或等于外半径的体素中心。"
            "正的头文件容差仅用于已确认的微小同网格偏差，允许对掩膜做最近邻校正。",
            span=4,
        )
        for row, key, label_text, initial in (
            (4, "full", "加入纹理特征（每区 66 项；默认每区 27 项）", False),
            (5, "preview", "保存首个成功样本的 ROI 与外环叠加图", True),
        ):
            var = BooleanVar(master=self, value=initial)
            self.fields[key] = var
            ttk.Checkbutton(self, text=label_text, variable=var).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=2
            )
        self.output_parent = path_field(self, 6, "结果保存位置")
        note(
            self,
            7,
            "每次新建一个任务目录。paired-regions/paired-features.csv "
            "保存特征，pair-qc.csv 记录空环、失败样本以及触及影像边缘的外环。",
        )
        ttk.Button(self, text="开始成对提取", command=self.submit).grid(
            row=8, column=0, columnspan=3, sticky="w", pady=(5, 0)
        )

    def submit(self):
        try:
            output = fresh_run_directory(self.output_parent.get(), "瘤内与瘤周")
            cmd = region_command({k: v.get() for k, v in self.fields.items()}, output)
        except (ValueError, OSError) as exc:
            messagebox.showerror("请核对输入", str(exc), parent=self)
            return
        self.run_jobs([cmd], output)
