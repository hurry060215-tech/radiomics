"""Chinese Tk page for a user's own NIfTI and clinical-table workflow."""

import base64
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

if __package__:
    from .cohort_io import (
        check_folds,
        map_table,
        read_table,
        roi_preview,
        scan_pairs,
        sheet_names,
        workflow_commands,
    )
    from .measurement import Measurement
else:
    from cohort_io import (
        check_folds,
        map_table,
        read_table,
        roi_preview,
        scan_pairs,
        sheet_names,
        workflow_commands,
    )
    from measurement import Measurement

TASKS = {"二分类": "binary", "多分类": "multiclass", "连续结局回归": "regression"}
ROLE_TITLES = {"sample": "影像键列", "patient": "患者键列", "outcome": "结局列", "group": "分组列"}
SUGGESTIONS = {
    "sample": ["sample_id", "image_id", "ID", "影像ID", "影像编号", "文件名"],
    "patient": ["patient_id", "patient", "患者ID", "病例编号", "患者编号"],
    "outcome": ["target", "outcome", "label", "y", "结局", "标签"],
    "group": ["group", "cohort", "split", "分组", "队列"],
}


class CohortPage(ttk.Frame):
    """Select a cohort, preview image–ROI correspondence, map roles and submit runnable steps."""

    def __init__(self, parent, run_jobs):
        super().__init__(parent, padding=(14, 10))
        self.run_jobs = run_jobs
        self.vars = {}
        self.combos = {}
        self.columns = []
        self.rows = []
        self.pairs = []
        self.table_identity = None
        self.columnconfigure(0, weight=1)
        self.modeling = tk.BooleanVar(self, value=False)
        self.pair_info = tk.StringVar(self, value="请选择影像与 ROI 文件夹。")
        self.table_info = tk.StringVar(
            self, value="联合建模时，队列表每行对应一个影像键；同一患者可有多个样本。"
        )
        self.build_images()
        self.measurement = Measurement(self)
        self.measurement.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.build_table()
        self.build_run()

    def var(self, key, default=""):
        if key not in self.vars:
            self.vars[key] = tk.StringVar(self, value=default)
        return self.vars[key]

    def group(self, title, row):
        frame = ttk.LabelFrame(self, text=title, padding=9)
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        return frame

    def path_row(self, parent, row, key, title, callback):
        ttk.Label(parent, text=title).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
        ttk.Entry(parent, textvariable=self.var(key)).grid(row=row, column=1, sticky="ew", pady=2)
        ttk.Button(parent, text="选择…", command=callback).grid(row=row, column=2, padx=(7, 0))

    def combo(self, parent, key, values=(), width=15):
        combo = ttk.Combobox(
            parent, textvariable=self.var(key), values=values, state="readonly", width=width
        )
        self.combos[key] = combo
        return combo

    def choose_folder(self, key):
        path = filedialog.askdirectory(
            parent=self, title="选择影像文件夹" if key == "images" else "选择 ROI 掩膜文件夹"
        )
        if path:
            self.var(key).set(path)
            if self.var("images").get() and self.var("masks").get():
                self.review_pairs()

    def build_images(self):
        box = self.group("影像与 ROI", 0)
        box.columnconfigure(1, weight=1)
        self.path_row(box, 0, "images", "影像文件夹", lambda: self.choose_folder("images"))
        self.path_row(box, 1, "masks", "ROI 文件夹", lambda: self.choose_folder("masks"))
        line = ttk.Frame(box)
        line.grid(row=2, column=0, columnspan=3, sticky="w", pady=4)
        for key, title, default in [
            ("suffix", "ROI 文件名后缀", ""),
            ("label", "ROI 标签值", "1"),
            ("bins", "灰度分箱数", "32"),
            ("jobs", "并行数", "1"),
        ]:
            ttk.Label(line, text=title).pack(side="left", padx=(0, 4))
            ttk.Entry(line, width=7, textvariable=self.var(key, default)).pack(
                side="left", padx=(0, 12)
            )
        actions = ttk.Frame(box)
        actions.grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Button(actions, text="核对配对", command=self.review_pairs).pack(side="left")
        ttk.Button(actions, text="查看选中 ROI 叠加", command=self.show_roi).pack(
            side="left", padx=6
        )
        ttk.Label(actions, textvariable=self.pair_info).pack(side="left", padx=4)
        wrap = ttk.Frame(box)
        wrap.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        wrap.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            wrap,
            columns=("case", "image", "mask", "state"),
            show="headings",
            height=4,
            selectmode="browse",
        )
        for name, title, width in [
            ("case", "影像键", 98),
            ("image", "影像文件", 188),
            ("mask", "ROI 文件", 188),
            ("state", "配对", 72),
        ]:
            self.tree.heading(name, text=title)
            self.tree.column(name, width=width, stretch=True)
        bar = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.grid(row=0, column=0, sticky="ew")
        bar.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<Double-1>", lambda _: self.show_roi())

    def current_pairs(self):
        images, masks = self.var("images").get().strip(), self.var("masks").get().strip()
        if not images or not masks:
            raise ValueError("请先选择影像和 ROI 文件夹。")
        return scan_pairs(images, masks, self.var("suffix").get())

    def review_pairs(self):
        self.tree.delete(*self.tree.get_children())
        self.pairs = []
        try:
            self.pairs = self.current_pairs()
        except (OSError, ValueError) as exc:
            self.pair_info.set(str(exc))
            return
        valid = 0
        for i, pair in enumerate(self.pairs):
            state = "匹配" if pair.image and pair.mask else "缺少 ROI" if pair.image else "缺少影像"
            valid += state == "匹配"
            self.tree.insert(
                "",
                tk.END,
                iid=str(i),
                values=(
                    pair.key,
                    pair.image.name if pair.image else "—",
                    pair.mask.name if pair.mask else "—",
                    state,
                ),
            )
        self.pair_info.set(f"匹配 {valid} 对 · 未匹配 {len(self.pairs) - valid} 项")
        if self.pairs:
            self.tree.selection_set("0")

    def show_roi(self):
        try:
            selected = self.tree.selection()
            if not selected:
                raise ValueError("请先核对配对，然后在表中选中一个病例。")
            pair = self.pairs[int(selected[0])]
            if not pair.image or not pair.mask:
                raise ValueError("此行缺少影像或 ROI。")
            label = int(self.var("label").get())
            drift = float(self.measurement.fields["drift"].get())
            if label <= 0:
                raise ValueError("ROI 标签值须为正整数。")
        except (ValueError, IndexError) as exc:
            messagebox.showerror("ROI 预览", str(exc), parent=self)
            return
        window = tk.Toplevel(self)
        window.title(f"ROI 叠加 · {pair.key}")
        status = ttk.Label(window, text="正在读取影像并核对物理网格…", padding=8)
        status.pack()
        canvas = ttk.Label(window)
        canvas.pack()
        events = queue.Queue()

        def worker():
            try:
                events.put(roi_preview(pair, label, max_header_drift_mm=drift))
            except Exception as exc:
                events.put((None, str(exc)))

        def refresh():
            if not window.winfo_exists():
                return
            try:
                data, caption = events.get_nowait()
            except queue.Empty:
                window.after(80, refresh)
                return
            status.configure(text=caption)
            if data:
                photo = tk.PhotoImage(master=window, data=base64.b64encode(data).decode("ascii"))
                canvas.configure(image=photo)
                canvas.image = photo

        threading.Thread(target=worker, daemon=True).start()
        window.after(40, refresh)

    def build_table(self):
        box = self.group("队列表与临床变量", 2)
        box.columnconfigure(1, weight=1)
        ttk.Checkbutton(box, text="提取后运行影像 + 临床联合模型", variable=self.modeling).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )
        self.path_row(box, 1, "table", "队列表 CSV / XLSX", self.choose_table)
        opts = ttk.Frame(box)
        opts.grid(row=2, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(opts, text="工作表").pack(side="left")
        sc = self.combo(opts, "sheet", width=18)
        sc.pack(side="left", padx=5)
        sc.bind("<<ComboboxSelected>>", lambda _: self.load_columns())
        ttk.Button(opts, text="读取表格", command=self.read_path).pack(side="left", padx=(0, 12))
        ttk.Label(opts, text="任务").pack(side="left")
        task = self.combo(opts, "task", tuple(TASKS), width=13)
        task.pack(side="left", padx=5)
        self.var("task").set("二分类")
        roles = ttk.Frame(box)
        roles.grid(row=3, column=0, columnspan=3, sticky="ew")
        for i, (key, title) in enumerate(ROLE_TITLES.items()):
            row, col = divmod(i, 2)
            ttk.Label(roles, text=title).grid(
                row=row, column=2 * col, sticky="w", padx=(0, 4), pady=1
            )
            cb = self.combo(roles, key, width=19)
            cb.grid(row=row, column=2 * col + 1, sticky="ew", padx=(0, 12))
            cb.bind("<<ComboboxSelected>>", lambda _: self.refresh_roles())
        roles.columnconfigure(1, weight=1)
        roles.columnconfigure(3, weight=1)
        group = ttk.Frame(box)
        group.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)
        for key, title in [
            ("train", "训练组原值"),
            ("test", "留出组原值"),
            ("positive", "阳性类别"),
        ]:
            ttk.Label(group, text=title).pack(side="left")
            c = self.combo(group, key, width=10)
            c.pack(side="left", padx=(3, 10))
            if key == "train":
                c.bind("<<ComboboxSelected>>", lambda _: self.refresh_classes())
        task.bind("<<ComboboxSelected>>", lambda _: self.refresh_classes())
        fields = ttk.Frame(box)
        fields.grid(row=5, column=0, columnspan=3, sticky="ew")
        self.feature_lists = {}
        for i, (key, title) in enumerate(
            [("numeric", "数值临床变量"), ("categorical", "类别临床变量")]
        ):
            panel = ttk.Frame(fields)
            panel.grid(row=0, column=i, sticky="ew", padx=(0, 7))
            fields.columnconfigure(i, weight=1)
            ttk.Label(panel, text=title + "（点选，可多选）").pack(anchor="w")
            lst = tk.Listbox(
                panel, selectmode=tk.MULTIPLE, exportselection=False, height=4, highlightthickness=1
            )
            sb = ttk.Scrollbar(panel, orient="vertical", command=lst.yview)
            sb.pack(side="right", fill="y")
            lst.configure(yscrollcommand=sb.set)
            lst.pack(side="left", fill="both", expand=True)
            self.feature_lists[key] = lst
        ttk.Label(box, textvariable=self.table_info, wraplength=770).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(5, 0)
        )

    def choose_table(self):
        path = filedialog.askopenfilename(
            parent=self,
            title="选择队列表",
            filetypes=[("CSV / Excel", "*.csv *.xlsx"), ("CSV", "*.csv"), ("Excel", "*.xlsx")],
        )
        if path:
            self.var("table").set(path)
            self.read_path()

    def read_path(self):
        try:
            path = self.var("table").get().strip()
            if not path:
                raise ValueError("请先选择队列表。")
            sheets = sheet_names(path)
            self.combos["sheet"].configure(values=sheets)
            if self.var("sheet").get() not in sheets:
                self.var("sheet").set(sheets[0] if sheets else "")
            self.load_columns()
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("队列表", str(exc), parent=self)

    def load_columns(self):
        self.table_identity = None
        try:
            path = self.var("table").get().strip()
            sheet = self.var("sheet").get()
            self.columns, self.rows = read_table(path, sheet or None)
            lookup = {c.casefold(): c for c in self.columns}
            for role, options in SUGGESTIONS.items():
                self.combos[role].configure(values=self.columns)
                self.var(role).set(
                    next((lookup[o.casefold()] for o in options if o.casefold() in lookup), "")
                )
            self.table_identity = (path, sheet)
            self.refresh_roles()
            self.table_info.set(
                f"已读取 {len(self.rows)} 行、{len(self.columns)} 列。请核对角色并选择临床变量。"
            )
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("读取队列表", str(exc), parent=self)

    def refresh_roles(self):
        values = {self.var(k).get() for k in ROLE_TITLES}
        for lst in self.feature_lists.values():
            selected = {lst.get(i) for i in lst.curselection()}
            lst.delete(0, tk.END)
            for col in self.columns:
                if col not in values:
                    lst.insert(tk.END, col)
                    if col in selected:
                        lst.selection_set(tk.END)
        group = self.var("group").get()
        levels = sorted({r[group].strip() for r in self.rows if group and r[group].strip()})
        for key, preferred in [
            ("train", ("train", "训练", "训练组")),
            ("test", ("test", "val", "validation", "验证组", "测试组")),
        ]:
            self.combos[key].configure(values=([""] if key == "test" else []) + levels)
            if self.var(key).get() not in levels:
                self.var(key).set(next((x for x in levels if x.casefold() in preferred), ""))
        self.refresh_classes()

    def refresh_classes(self):
        group = self.var("group").get()
        target = self.var("outcome").get()
        train = self.var("train").get()
        vals = sorted(
            {
                r[target].strip()
                for r in self.rows
                if target and group and r[group].strip() == train and r[target].strip()
            }
        )
        binary = TASKS.get(self.var("task").get()) == "binary"
        self.combos["positive"].configure(values=vals, state="readonly" if binary else "disabled")
        if self.var("positive").get() not in vals:
            self.var("positive").set("1" if binary and set(vals) == {"0", "1"} else "")

    def build_run(self):
        box = self.group("运行与输出", 3)
        box.columnconfigure(1, weight=1)
        self.path_row(box, 0, "output", "新结果目录", self.choose_output)
        opt = ttk.Frame(box)
        opt.grid(row=1, column=0, columnspan=3, sticky="w", pady=4)
        for key, title, val in [
            ("cv", "外层折数", "3"),
            ("inner", "内层折数", "2"),
            ("threshold", "二分类阈值", "0.5"),
        ]:
            ttk.Label(opt, text=title).pack(side="left")
            ttk.Entry(opt, width=6, textvariable=self.var(key, val)).pack(side="left", padx=(3, 12))
        ttk.Button(opt, text="开始分析", command=self.submit).pack(side="left")
        ttk.Checkbutton(
            box,
            text="在同一划分上比较多种模型（含随机森林和近邻）",
            variable=self.var("compare", "0"),
        ).grid(row=2, column=0, columnspan=3, sticky="w")

    def choose_output(self):
        base = filedialog.askdirectory(parent=self, title="选择结果存放位置，将自动填入新子目录")
        if base:
            self.var("output").set(
                str(Path(base) / datetime.now().strftime("队列分析-%Y%m%d-%H%M%S"))
            )

    def submit(self):
        try:
            pairs = self.current_pairs()
            if any(not p.image or not p.mask for p in pairs):
                raise ValueError("存在未配对的文件，请先核对配对表。")
            output = self.var("output").get().strip()
            if not output or Path(output).exists():
                raise ValueError("请指定尚不存在的新结果目录。")
            label, bins, jobs = [int(self.var(n).get()) for n in ("label", "bins", "jobs")]
            if label < 1 or bins < 2 or jobs < 1:
                raise ValueError("ROI 标签和并行数须为正整数，分箱数至少为 2。")
            options = dict(mask_suffix=self.var("suffix").get(), label=label, bins=bins, jobs=jobs)
            options.update(self.measurement.values())
            if self.modeling.get():
                path = self.var("table").get().strip()
                sheet = self.var("sheet").get()
                if self.table_identity != (path, sheet):
                    raise ValueError("请先读取所选队列表并核对字段映射。")
                roles = {k: self.var(k).get() for k in (*ROLE_TITLES, "train", "test", "positive")}
                roles["task"] = TASKS[self.var("task").get()]
                for kind, lst in self.feature_lists.items():
                    roles[kind] = [lst.get(i) for i in lst.curselection()]
                mapped, classes = map_table(pairs, self.columns, self.rows, roles)
                cv = int(self.var("cv").get())
                inner = int(self.var("inner").get())
                threshold = float(self.var("threshold").get())
                if min(cv, inner) < 2 or not 0 <= threshold <= 1:
                    raise ValueError("折数至少为 2，阈值须在 0–1 之间。")
                check_folds(mapped, roles["task"], cv, inner)
                if self.var("compare").get() == "1":
                    options["models"] = (
                        ["Ridge", "KNN", "RandomForest"]
                        if roles["task"] == "regression"
                        else ["LR", "GaussianNB", "KNN", "RandomForest"]
                    )
                options.update(
                    table=path,
                    sheet=sheet,
                    roles=roles,
                    classes=classes,
                    cv=cv,
                    inner_cv=inner,
                    threshold=threshold,
                )
            commands = workflow_commands(
                self.var("images").get().strip(), self.var("masks").get().strip(), output, **options
            )
            self.run_jobs(commands, Path(output).absolute())
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("请核对队列设置", str(exc), parent=self)
