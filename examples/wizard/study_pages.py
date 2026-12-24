"""Table-based research workflows, including explicit column roles and local examples."""

import csv
import sys
from pathlib import Path
from tkinter import END, MULTIPLE, Listbox, StringVar, messagebox, ttk

from analysis_io import column_digest, encode_selection
from cohort_io import read_table, sheet_names
from measurement import numbers
from validation_fields import (
    fresh_run_directory,
    input_path,
    note,
    path_field,
    text_field,
)

SCRIPT = Path(__file__).with_name("analysis_io.py").resolve()
CSV = (("UTF-8 CSV", "*.csv"),)
TABLE = (("CSV / Excel", "*.csv *.xlsx"),)
TITLES = {
    "assemble": "数据核对",
    "study": "二分类研究",
    "survival": "生存分析",
    "icc": "特征一致性",
    "delta": "纵向变化",
    "reader": "重复勾画",
    "dicom": "DICOM 转换",
    "manifest": "清单提取",
    "export": "导出推理包",
}
ROLE_NAMES = {
    "id": ("记录编号", ("sample_id", "ID", "patient_id", "编号")),
    "patient": ("患者编号", ("patient_id", "患者编号", "ID")),
    "outcome": ("二分类结局", ("outcome", "target", "label", "结局")),
    "split": ("数据划分", ("split", "group", "cohort", "分组")),
    "center": ("中心（可选）", ("center", "site", "中心")),
    "duration": ("观察时间", ("duration", "time", "随访时间")),
    "event": ("事件（1 出现，0 删失）", ("event", "事件")),
    "group": ("KM 分层（可选）", ("stratum", "km_group")),
    "time": ("时间点", ("timepoint", "visit")),
    "lesion": ("病灶编号", ("lesion_id",)),
    "modality": ("成像模态", ("modality",)),
    "region": ("区域", ("region", "roi")),
}
ROLES = {
    "assemble": ("id",),
    "icc": ("id",),
    "study": ("patient", "outcome", "split", "center"),
    "survival": ("patient", "duration", "event", "split", "group"),
    "delta": ("id", "patient", "time", "lesion", "modality", "region"),
}
HINTS = {
    "assemble": "按编号一一匹配主表、临床和随访表。输出 UTF-8 CSV 与缺失统计。",
    "icc": "使用独立的重复测量或训练子集。两张表按编号配对，列顺序可不同。重复输入仅供复算对照。",
    "study": "每位患者一行。选择预测时可获得的变量。筛选和训练只使用训练组，留出组用于最后评价。",
    "survival": "每位患者一行。填写共同起点下的观察时间及事件指示。选择事先确定的数值协变量。",
    "delta": "一行代表一次扫描。为每个患者、病灶、模态和区域提供两个时间点，并使用一致的测量单位。",
}


def action_row(parent, row, callback, text):
    field = path_field(parent, row, "结果保存位置")
    ttk.Button(parent, text=text, command=callback, style="Primary.TButton").grid(
        row=row + 1, column=0, columnspan=3, sticky="w", pady=(12, 6)
    )
    return field


def run_module(module, *args):
    return [sys.executable, "-m", "ov_radiomics." + module, *map(str, args)]


def run_io(*args):
    return [sys.executable, str(SCRIPT), *map(str, args)]


def choice(parent, row, name, choices):
    var = StringVar(parent, value=choices[0])
    ttk.Label(parent, text=name).grid(row=row, column=0, sticky="w")
    ttk.Combobox(parent, values=choices, textvariable=var, state="readonly").grid(
        row=row, column=1, columnspan=2, sticky="ew", pady=3
    )
    return var


def table_command(mode, fields, columns, numeric, categorical, output):
    table = input_path(fields["table"], "输入表")
    selected = {name: fields[name] for name in ROLES[mode] if fields[name]}
    required = set(ROLES[mode]) - {"center", "group"}
    if not required.issubset(selected) or not set(selected.values()).issubset(columns):
        raise ValueError("请核对必填字段，先读取表头再指定各列。")
    if len(set(selected.values())) != len(selected):
        raise ValueError("不同字段角色必须分别指定。")
    if mode == "assemble":
        args = ["assemble", "--input", table, "--id=" + fields["id"], "--output", output / "data"]
        if fields["sheet"]:
            args.append("--sheet=" + fields["sheet"])
        for key in ("clinical", "followup"):
            if fields[key]:
                if not fields[key + "_key"].strip():
                    raise ValueError("请指定补充表中的编号列。")
                args.extend(
                    [
                        "--add-table",
                        input_path(fields[key], "补充表"),
                        "--add-key=" + fields[key + "_key"],
                    ]
                )
        return run_io(*args)
    if not numeric or set(numeric).intersection(categorical):
        raise ValueError("至少选择一个数值变量，并将数值和类别列分开。")
    if set(selected.values()).intersection(numeric + categorical):
        raise ValueError("身份、分组与结局列不能作为预测变量。")
    args = [
        "dispatch",
        "--table",
        table,
        "--header",
        column_digest(columns),
        "--features",
        encode_selection(columns, numeric),
    ]
    if categorical:
        args.extend(["--categorical", encode_selection(columns, categorical)])
    if mode == "icc":
        args.extend(["--reader", input_path(fields["reader"], "第二份特征表")])
    args.extend([mode, "--"])
    for key, name in selected.items():
        flag = {"patient": "id", "duration": "time"}.get(key, key) if mode == "survival" else key
        args.append(f"--{flag}={name}")
    if mode in ("study", "survival"):
        if not fields["train"] or not fields["test"] or fields["train"] == fields["test"]:
            raise ValueError("请指定两个不同的训练和留出组原值。")
        args.extend(["--train-label=" + fields["train"], "--validation-label=" + fields["test"]])
    if mode == "study":
        for key in ("positive", "method", "top-k", "folds", "threshold", "variance", "correlation"):
            args.append(f"--{key}={fields[key]}")
        if fields["method"] == "lasso":
            args.append("--alpha=" + fields["alpha"])
    elif mode == "survival":
        values = numbers(fields["horizons"], "评价时间点")
        if min(values) <= 0 or not fields["endpoint"] or not fields["unit"]:
            raise ValueError("请指定终点、时间单位和正数评价时点。")
        args.extend(
            ["--endpoint=" + fields["endpoint"], "--unit=" + fields["unit"], "--horizons", *values]
        )
    elif mode == "delta":
        for key in ("baseline", "followup", "zero"):
            args.append(f"--{key}={fields[key]}")
    else:
        for key in ("kind", "confidence", "threshold", "criterion"):
            args.append(f"--{key}={fields[key]}")
    destination = mode if mode in ("icc", "delta") else "report"
    return run_io(*args, "--output", output / destination)


class TablePage(ttk.Frame):
    def __init__(self, parent, submit, mode):
        super().__init__(parent, padding=(16, 12))
        self.mode, self.run_jobs = mode, submit
        self.columnconfigure(1, weight=1)
        self.fields, self.combos, self.lists = {}, {}, {}
        self.columns, self.rows, self.loaded = [], [], None
        note(self, 0, HINTS[mode])
        self.fields["table"] = path_field(
            self,
            1,
            "主表" if mode == "assemble" else "数据表",
            patterns=TABLE if mode == "assemble" else CSV,
        )
        tools = ttk.Frame(self)
        tools.grid(row=2, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Button(tools, text="读取表格", command=self.load).pack(side="left")
        self.fields["sheet"] = StringVar(self)
        if mode == "assemble":
            self.sheet = ttk.Combobox(
                tools, textvariable=self.fields["sheet"], state="readonly", width=14
            )
            self.sheet.pack(side="left", padx=6)
            self.sheet.bind("<<ComboboxSelected>>", lambda _: self.load())
        self.info = StringVar(self)
        ttk.Label(tools, textvariable=self.info, style="Hint.TLabel").pack(side="left", padx=8)
        self.roles = ttk.LabelFrame(self, text="字段映射", padding=10)
        self.roles.grid(row=3, column=0, columnspan=3, sticky="ew", pady=6)
        for col in (1, 3):
            self.roles.columnconfigure(col, weight=1)
        for i, key in enumerate(ROLES[mode]):
            row, col = i // 2, 2 * (i % 2)
            ttk.Label(self.roles, text=ROLE_NAMES[key][0]).grid(
                row=row, column=col, sticky="w", padx=(9 if col else 0, 8)
            )
            self.fields[key] = StringVar(self)
            self.combos[key] = ttk.Combobox(
                self.roles, state="readonly", textvariable=self.fields[key], width=17
            )
            self.combos[key].grid(row=row, column=col + 1, sticky="ew", pady=3)
            self.combos[key].bind("<<ComboboxSelected>>", lambda _: self.refresh())
        if mode == "assemble":
            self.preview = ttk.Treeview(self, show="headings", height=5)
            self.preview.grid(row=4, column=0, columnspan=3, sticky="ew")
            bar = ttk.Scrollbar(self, orient="horizontal", command=self.preview.xview)
            bar.grid(row=5, column=0, columnspan=3, sticky="ew")
            self.preview.configure(xscrollcommand=bar.set)
        else:
            self.build_selection()
        params = ttk.LabelFrame(
            self, text="分析参数" if mode != "assemble" else "选填补充表", padding=10
        )
        params.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 10))
        params.columnconfigure(1, weight=1)
        self.build_options(params)
        self.output_parent = action_row(self, 7, self.submit, "开始" + TITLES[mode])

    def build_selection(self):
        panel = ttk.Frame(self)
        panel.grid(row=4, column=0, columnspan=3, sticky="ew")
        for i, (key, label) in enumerate((("features", "数值变量"), ("categorical", "类别变量"))):
            if key == "categorical" and self.mode != "study":
                continue
            panel.columnconfigure(i, weight=1)
            box = ttk.LabelFrame(panel, text=label + " · 点击多选", padding=5)
            box.grid(row=0, column=i, sticky="ew", padx=(0, 6))
            box.columnconfigure(0, weight=1)
            listing = self.lists[key] = Listbox(
                box,
                selectmode=MULTIPLE,
                exportselection=False,
                height=6,
                width=26,
                highlightthickness=0,
                borderwidth=0,
                selectbackground="#176c61",
            )
            listing.grid(row=0, column=0, sticky="ew")
            scroll = ttk.Scrollbar(box, command=listing.yview)
            scroll.grid(row=0, column=1, sticky="ns")
            across = ttk.Scrollbar(box, command=listing.xview, orient="horizontal")
            across.grid(row=1, column=0, sticky="ew")
            listing.configure(yscrollcommand=scroll.set, xscrollcommand=across.set)
            buttons = ttk.Frame(box)
            buttons.grid(row=2, column=0, sticky="w")
            if key == "features":
                ttk.Button(buttons, text="选中影像特征", command=self.select_image).pack(
                    side="left"
                )
            ttk.Button(
                buttons, text="清空", command=lambda view=listing: view.selection_clear(0, END)
            ).pack(side="left")

    def select_image(self):
        listing = self.lists["features"]
        for i, name in enumerate(listing.get(0, END)):
            if any(
                "_" + family + "_" in name
                for family in ("firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm")
            ):
                listing.selection_set(i)

    def build_options(self, panel):
        fields = self.fields
        if self.mode == "assemble":
            for i, (key, name) in enumerate(
                (("clinical", "临床或特征表"), ("followup", "随访或分组表"))
            ):
                fields[key] = path_field(panel, 2 * i, name, patterns=TABLE)
                fields[key + "_key"] = text_field(panel, 2 * i + 1, "补充表编号列", "ID")
            note(panel, 4, "Excel 补充表使用首个工作表。需要其他工作表时先单独核对并导出。")
            return
        if self.mode == "icc":
            fields["reader"] = path_field(panel, 0, "第二份特征表", patterns=CSV)
            fields["kind"] = choice(panel, 1, "一致性类型", ("ICC(2,1)", "ICC(3,1)"))
            fields["criterion"] = choice(panel, 2, "按点估计或区间下限筛选", ("estimate", "ci_low"))
            fields["confidence"] = text_field(panel, 3, "置信水平", "0.95")
            fields["threshold"] = text_field(panel, 4, "保留阈值", "0.75")
            return
        if self.mode == "delta":
            fields["baseline"] = text_field(panel, 0, "基线标记", "T0")
            fields["followup"] = text_field(panel, 1, "随访标记", "T1")
            fields["zero"] = choice(panel, 2, "基线为零时", ("error", "missing"))
            note(panel, 3, "error 停止分析；missing 保留差值，并将比值和相对变化记为缺失。")
            return
        fields["train"] = text_field(panel, 0, "训练组原值", "train")
        fields["test"] = text_field(panel, 1, "留出组原值", "val")
        if self.mode == "study":
            fields["positive"] = text_field(panel, 2, "阳性类别", "1")
            fields["method"] = choice(panel, 3, "特征筛选", ("mrmr", "lasso", "rfe", "filter"))
            for i, (key, title, default) in enumerate(
                (
                    ("top-k", "最多保留特征数", "8"),
                    ("folds", "交叉验证折数", "5"),
                    ("threshold", "判阳阈值", "0.5"),
                    ("variance", "方差阈值", "0"),
                    ("correlation", "相关系数阈值", "0.90"),
                    ("alpha", "LASSO 正则化强度", "0.01"),
                ),
                4,
            ):
                fields[key] = text_field(panel, i, title, default)
        else:
            fields["endpoint"] = text_field(panel, 2, "终点名称", "OS")
            fields["unit"] = text_field(panel, 3, "时间单位", "months")
            fields["horizons"] = text_field(panel, 4, "评价时间点", "12 24 36")
            note(panel, 5, "时间点与观察时间使用相同单位。KM 分层留空时采用训练组风险中位数。")

    def load(self):
        self.loaded = None
        try:
            path = input_path(self.fields["table"].get(), "数据表")
            if self.mode == "assemble":
                sheets = sheet_names(path)
                self.sheet.configure(values=sheets)
                if self.fields["sheet"].get() not in sheets:
                    self.fields["sheet"].set(sheets[0] if sheets else "")
            sheet = self.fields["sheet"].get()
            self.columns, self.rows = read_table(path, sheet or None)
            self.loaded = (path, sheet)
            lookup = {name.casefold(): name for name in self.columns}
            for key, box in self.combos.items():
                box.configure(values=["", *self.columns])
                choices = ROLE_NAMES[key][1]
                self.fields[key].set(
                    next((lookup[x.casefold()] for x in choices if x.casefold() in lookup), "")
                )
            for listing in self.lists.values():
                listing.delete(0, END)
            if self.mode == "assemble":
                self.preview.delete(*self.preview.get_children())
                shown = self.columns[:30]
                self.preview.configure(columns=list(range(len(shown))))
                for i, name in enumerate(shown):
                    self.preview.heading(i, text=name)
                    self.preview.column(i, width=128, stretch=False)
                for row in self.rows[:5]:
                    self.preview.insert("", END, values=[row[name] for name in shown])
            self.refresh()
        except (OSError, ValueError, KeyError, csv.Error) as exc:
            messagebox.showerror("读取表格", str(exc), parent=self)

    def refresh(self):
        excluded = {self.fields[key].get() for key in ROLES[self.mode]}
        for listing in self.lists.values():
            selected = {listing.get(i) for i in listing.curselection()}
            listing.delete(0, END)
            for name in self.columns:
                if name not in excluded:
                    listing.insert(END, name)
                    if name in selected:
                        listing.selection_set(END)
        info = f"{len(self.rows)} 行 · {len(self.columns)} 列"
        if "split" in self.fields and self.fields["split"].get():
            levels = sorted({row[self.fields["split"].get()].strip() for row in self.rows})
            info += " · 分组 " + " / ".join(levels[:5])[:60]
            if len(levels) == 2:
                training = next(
                    (x for x in levels if x.lower() in ("train", "训练", "训练组")), None
                )
                if training:
                    self.fields["train"].set(training)
                    self.fields["test"].set(next(x for x in levels if x != training))
        self.info.set(info)

    def submit(self):
        try:
            fields = {k: v.get().strip() for k, v in self.fields.items()}
            if (input_path(fields["table"], "数据表"), fields["sheet"]) != self.loaded:
                raise ValueError("请先读取当前数据表并核对字段映射。")
            output = fresh_run_directory(self.output_parent.get(), TITLES[self.mode])
            selections = {
                key: [view.get(i) for i in view.curselection()] for key, view in self.lists.items()
            }
            command = table_command(
                self.mode,
                fields,
                self.columns,
                selections.get("features", []),
                selections.get("categorical", []),
                output,
            )
            self.run_jobs([command], output)
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showerror("请核对数据与参数", str(exc), parent=self)
