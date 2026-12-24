"""Local project workspace with task-specific pages and resumable result browsing."""

import os
import queue
import threading
import tkinter as tk
import webbrowser
from concurrent.futures import CancelledError
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from cohort import CohortPage
from demo import demo_commands
from external import ExternalPage
from image_pages import ImagePage
from regions import RegionsPage
from runner import run
from study_pages import TablePage, run_module
from workspace import create_project, describe, next_step, open_project, read_json, runs

INK = "#163d36"
GREEN = "#11685c"
MUTED = "#516961"
LINE = "#dae5df"
WHITE = "#ffffff"
ART = Path(__file__).resolve().parents[2] / "website" / "_static" / "brand"
FONT = "Microsoft YaHei UI" if os.name == "nt" else "TkDefaultFont"
NAV = {
    "我的研究": (),
    "数据管理": (("表格与随访", "assemble"), ("DICOM 导入", "dicom")),
    "影像分析": (
        ("影像与临床", "cohort"),
        ("按清单提取", "manifest"),
        ("瘤内与瘤周", "regions"),
        ("多期与纵向", "delta"),
    ),
    "统计与建模": (
        ("二分类研究", "study"),
        ("生存分析", "survival"),
        ("特征 ICC", "icc"),
        ("重复勾画", "reader"),
    ),
    "模型验证": (("外院验证", "external"), ("导出推理包", "export")),
    "研究成果": (),
}
EXAMPLES = {
    "image": ("影像与临床联合建模", "64 组影像和 ROI，比较影像、临床与联合模型。"),
    "study": ("多中心二分类研究", "查看基线表、特征筛选、模型解释、校准和临床效用。"),
    "survival": ("随访与生存分析", "查看 KM 曲线、Cox 风险比和不同时间点的预测表现。"),
}


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background=WHITE)
    root.option_add("*Listbox.Font", (FONT, 10))
    root.option_add("*Button.Font", (FONT, 11))
    style.configure(
        ".",
        font=(FONT, 10),
        background=WHITE,
        foreground=INK,
        bordercolor=LINE,
        lightcolor=LINE,
        darkcolor=LINE,
        focuscolor=GREEN,
    )
    style.configure("TLabel", padding=0)
    style.configure("Title.TLabel", font=(FONT, 18, "bold"))
    style.configure("Sub.TLabel", font=(FONT, 12, "bold"))
    style.configure("Hint.TLabel", foreground=MUTED, font=(FONT, 9))
    style.configure("TLabelframe.Label", foreground=GREEN, font=(FONT, 10, "bold"))
    style.configure("TButton", padding=(10, 6), background="#eff6f3", borderwidth=0)
    style.map("TButton", background=[("active", "#d6ece6")], foreground=[("disabled", "#879790")])
    style.configure("Primary.TButton", background=GREEN, foreground=WHITE)
    style.map("Primary.TButton", background=[("active", INK)], foreground=[("active", WHITE)])
    style.configure("TNotebook", borderwidth=0, tabmargins=0)
    style.configure("TNotebook.Tab", padding=(12, 8), background="#f1f5f3", foreground=MUTED)
    style.map(
        "TNotebook.Tab", background=[("selected", "#d8eee7")], foreground=[("selected", GREEN)]
    )
    style.configure("TEntry", padding=5, fieldbackground=WHITE)
    style.configure("TCombobox", padding=4, arrowsize=12)
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)])
    style.configure("Treeview", rowheight=27, fieldbackground=WHITE)
    style.map("Treeview", background=[("selected", "#d8eee7")], foreground=[("selected", INK)])
    style.configure("Treeview.Heading", background="#f1f5f3", padding=4)
    style.configure("Vertical.TScrollbar", arrowsize=11, troughcolor=WHITE)
    style.configure("TProgressbar", background=GREEN, troughcolor="#e1ede8", thickness=4)


def scroll_page(book, title, build):
    pane = ttk.Frame(book)
    book.add(pane, text=title)
    canvas = tk.Canvas(pane, highlightthickness=0, background=WHITE)
    vertical = ttk.Scrollbar(pane, orient="vertical", command=canvas.yview)
    horizontal = ttk.Scrollbar(pane, orient="horizontal", command=canvas.xview)
    vertical.pack(side="right", fill="y")
    canvas.pack(side="top", fill="both", expand=True)
    canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    content = build(canvas)
    item = canvas.create_window((0, 0), window=content, anchor="nw")

    def layout(_):
        width = max(content.winfo_reqwidth(), canvas.winfo_width())
        canvas.itemconfigure(item, width=width)
        canvas.configure(scrollregion=canvas.bbox("all"))
        if width > canvas.winfo_width():
            horizontal.pack(side="bottom", fill="x")
        else:
            horizontal.pack_forget()

    canvas.bind("<Configure>", layout)
    content.bind("<Configure>", layout)
    return content


class Wizard:
    def __init__(self, root):
        self.root = root
        self.running = False
        self.closing = False
        self.cancel_event = threading.Event()
        self.events = queue.Queue()
        self.result = self.project = None
        self.pages, self.buttons, self.panels, self.tabs = {}, {}, {}, {}
        self.history = {}
        self.title = tk.StringVar(root)
        self.project_name = tk.StringVar(root, value="单次分析")
        self.status = tk.StringVar(root, value="就绪")
        theme(root)
        root.title("Radiomics · 影像组学研究")
        width = min(1170, root.winfo_screenwidth() - 48)
        height = min(870, root.winfo_screenheight() - 95)
        root.geometry(f"{width}x{height}")
        root.minsize(840, 580)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)
        self.sidebar()
        header = ttk.Frame(root, padding=(23, 16, 22, 13))
        header.grid(row=0, column=1, sticky="ew")
        ttk.Label(header, textvariable=self.title, style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="打开项目", command=self.open).pack(side="right")
        ttk.Button(header, text="新建项目", command=self.new, style="Primary.TButton").pack(
            side="right", padx=8
        )
        self.body = ttk.Frame(root)
        self.body.grid(row=1, column=1, sticky="nsew", padx=22)
        self.body.rowconfigure(0, weight=1)
        self.body.columnconfigure(0, weight=1)
        self.footer()
        self.show("我的研究")
        root.bind_all("<MouseWheel>", self.wheel, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_id = root.after(80, self.poll)

    def sidebar(self):
        rail = tk.Frame(self.root, bg=INK, width=177)
        rail.grid(row=0, column=0, rowspan=3, sticky="nsew")
        rail.grid_propagate(False)
        rail.columnconfigure(0, weight=1)
        rail.rowconfigure(8, weight=1)
        if (ART / "mark.png").is_file():
            self.icon = tk.PhotoImage(file=str(ART / "mark.png")).subsample(8)
            self.root.iconphoto(True, self.icon)
        tk.Label(rail, text="radiomics", font=("Georgia", 20, "bold"), bg=INK, fg="#fcf8ee").grid(
            row=0, column=0, pady=(24, 20)
        )
        for i, title in enumerate(NAV, 1):
            button = tk.Button(
                rail,
                text=title,
                command=lambda name=title: self.show(name),
                bg=INK,
                fg="#dfede8",
                activebackground="#205049",
                activeforeground=WHITE,
                padx=21,
                pady=11,
                anchor="w",
                bd=0,
                highlightthickness=0,
                relief="flat",
                cursor="hand2",
            )
            button.grid(row=i, column=0, sticky="ew", pady=2, padx=9)
            self.buttons[title] = button
        tk.Label(rail, text="当前项目", fg="#a8cdc2", bg=INK, font=(FONT, 9)).grid(
            row=9, column=0, sticky="w", padx=23
        )
        tk.Label(
            rail,
            textvariable=self.project_name,
            bg=INK,
            fg=WHITE,
            anchor="w",
            justify="left",
            wraplength=131,
        ).grid(row=10, column=0, sticky="ew", padx=23, pady=(6, 24))

    def footer(self):
        frame = ttk.Frame(self.root, padding=(22, 8, 22, 12))
        frame.grid(row=2, column=1, sticky="ew")
        frame.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(frame, mode="determinate", length=135)
        self.progress.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 8))
        ttk.Label(frame, textvariable=self.status, wraplength=455, style="Hint.TLabel").grid(
            row=1, column=0, sticky="w"
        )
        ttk.Button(frame, text="运行日志", command=self.toggle_log).grid(row=1, column=1, padx=7)
        self.open_button = ttk.Button(
            frame, text="查看本次结果", command=self.open_results, state="disabled"
        )
        self.open_button.grid(row=1, column=2)
        self.stop_button = ttk.Button(frame, text="取消任务", command=self.cancel, state="disabled")
        self.stop_button.grid(row=1, column=3, padx=(7, 0))
        self.log = ScrolledText(
            frame,
            height=6,
            wrap="word",
            state="disabled",
            bd=0,
            bg="#f3f7f5",
            fg=INK,
            font=("Consolas", 9),
        )

    def toggle_log(self):
        if self.log.winfo_ismapped():
            self.log.grid_remove()
        else:
            self.log.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(6, 0))

    def wheel(self, event):
        widget = event.widget
        while isinstance(widget, tk.Misc):
            if isinstance(widget, (tk.Listbox, ttk.Treeview, tk.Text)):
                return
            if isinstance(widget, tk.Canvas):
                if widget.yview() != (0.0, 1.0):
                    widget.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return
            widget = widget.master

    def build(self, parent, key):
        if key in ("cohort", "external", "regions"):
            cls = {"cohort": CohortPage, "external": ExternalPage, "regions": RegionsPage}[key]
            return cls(parent, self.submit)
        cls = TablePage if key in ("study", "survival", "delta", "icc", "assemble") else ImagePage
        return cls(parent, self.submit, key)

    def show(self, title, key=None):
        if title not in self.panels:
            if NAV[title]:
                panel = ttk.Notebook(self.body)
                for i, (name, mode) in enumerate(NAV[title]):
                    page = scroll_page(panel, name, lambda parent, k=mode: self.build(parent, k))
                    self.tabs[mode] = (title, i)
                    self.pages[mode] = page
                    self.set_output(page)
            else:
                panel = ttk.Frame(self.body)
                if title == "我的研究":
                    self.home(panel)
                else:
                    self.results(panel)
            panel.grid(row=0, column=0, sticky="nsew")
            self.panels[title] = panel
        self.title.set(title)
        for name, button in self.buttons.items():
            button.configure(
                bg="#276359" if name == title else INK, fg=WHITE if name == title else "#c8ded7"
            )
        self.panels[title].tkraise()
        if key:
            self.panels[title].select(self.tabs[key][1])
        if title == "研究成果":
            self.refresh_history()

    def home(self, parent):
        heading = tk.Frame(parent, bg="#edf5f0", padx=20, pady=21)
        heading.pack(fill="x", pady=(2, 18))
        heading.columnconfigure(0, weight=1)
        tk.Label(
            heading, text="从自己的队列开始", font=(FONT, 15, "bold"), fg=INK, bg="#edf5f0"
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            heading,
            text="新建项目可集中保存每次分析的表格、图形和复现代码。",
            fg=MUTED,
            bg="#edf5f0",
            wraplength=385,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=6)
        actions = ttk.Frame(heading)
        actions.grid(row=2, column=0, sticky="w", pady=(5, 0))
        ttk.Button(
            actions,
            text="选择影像与 ROI",
            style="Primary.TButton",
            command=lambda: self.show("影像分析", "cohort"),
        ).pack(side="left")
        ttk.Button(
            actions, text="导入已有表格", command=lambda: self.show("数据管理", "assemble")
        ).pack(side="left")
        if (ART / "readme-cover.png").is_file():
            cover = tk.PhotoImage(file=str(ART / "readme-cover.png"))
            self.artwork = tk.PhotoImage()
            self.artwork.tk.call(
                str(self.artwork),
                "copy",
                str(cover),
                "-from",
                904,
                82,
                1519,
                409,
                "-subsample",
                3,
                3,
            )
            tk.Label(heading, image=self.artwork, bg="#edf5f0").grid(
                row=0, column=1, rowspan=3, padx=(6, 0)
            )
        ttk.Label(parent, text="运行示例", style="Sub.TLabel").pack(anchor="w")
        ttk.Label(parent, text="使用模拟数据，结果保存在本机。", style="Hint.TLabel").pack(
            anchor="w", pady=(3, 8)
        )
        for mode, (name, desc) in EXAMPLES.items():
            tk.Frame(parent, bg=LINE, height=1).pack(fill="x")
            line = ttk.Frame(parent, padding=(0, 14))
            line.pack(fill="x")
            ttk.Button(line, text="运行示例", command=lambda k=mode: self.start_demo(k)).pack(
                side="right", padx=(12, 0)
            )
            ttk.Label(line, text=name, font=(FONT, 11, "bold")).pack(anchor="w")
            ttk.Label(line, text=desc, style="Hint.TLabel", wraplength=470).pack(
                anchor="w", pady=(3, 0)
            )

    def new(self):
        if self.running:
            return messagebox.showinfo("正在运行", "请等待当前分析完成后再切换项目。")
        folder = filedialog.askdirectory(title="选择项目保存位置")
        if not folder:
            return
        name = simpledialog.askstring("新建项目", "研究名称", parent=self.root)
        if not name:
            return
        try:
            name = name.strip()
            if (
                not name
                or name in (".", "..")
                or Path(name).name != name
                or "/" in name
                or "\\" in name
            ):
                raise ValueError("请填写单个目录名称。")
            self.use_project(create_project(Path(folder) / name))
        except (OSError, ValueError) as exc:
            messagebox.showerror("创建项目失败", str(exc))

    def open(self):
        if self.running:
            return messagebox.showinfo("正在运行", "请等待当前分析完成后再切换项目。")
        folder = filedialog.askdirectory(title="选择已有研究目录")
        if folder:
            try:
                self.use_project(open_project(folder))
            except (OSError, ValueError) as exc:
                messagebox.showerror("打开项目失败", str(exc))

    def use_project(self, folder):
        self.project = folder
        self.project_name.set(folder.name)
        self.root.title(f"Radiomics · {folder}")
        self.fill(self.log, "")
        self.log.grid_remove()
        self.result = None
        self.open_button.configure(state="disabled")
        # Discard every prior data selection, including mappings and retained digests.
        for title in list(self.panels):
            if NAV[title]:
                self.panels.pop(title).destroy()
        self.pages.clear()
        self.tabs.clear()
        self.status.set(f"已打开项目 · {folder.name}")
        self.show("研究成果" if runs(folder) else "我的研究")

    def set_output(self, page):
        if self.project:
            if isinstance(page, CohortPage):
                page.var("output").set(
                    str(self.project / datetime.now().strftime("影像分析-%Y%m%d-%H%M%S-%f"))
                )
            else:
                page.output_parent.set(str(self.project))

    def results(self, parent):
        actions = ttk.Frame(parent)
        actions.pack(fill="x", pady=(0, 8))
        ttk.Button(actions, text="打开单次分析", command=self.load_run).pack(side="left")
        ttk.Button(actions, text="查看结果目录", command=self.open_folder).pack(side="right")
        self.listing = ttk.Treeview(
            parent,
            show="headings",
            columns=("name", "state", "count"),
            height=6,
            selectmode="browse",
        )
        for name, label, width in (
            ("name", "分析任务", 265),
            ("state", "状态", 80),
            ("count", "病例流", 290),
        ):
            self.listing.column(name, width=width)
            self.listing.heading(name, text=label)
        bar = ttk.Scrollbar(parent, command=self.listing.yview)
        self.listing.configure(yscrollcommand=bar.set)
        table = ttk.Frame(parent)
        table.pack(fill="x")
        self.listing.pack(in_=table, side="left", fill="both", expand=True)
        bar.pack(in_=table, side="right", fill="y")
        self.listing.bind("<<TreeviewSelect>>", self.select_run)
        self.listing.bind("<Double-1>", lambda _: self.open_results())
        self.guidance = tk.StringVar(parent)
        ttk.Label(parent, textvariable=self.guidance, wraplength=660).pack(anchor="w", pady=10)
        self.continue_bar = ttk.Frame(parent)
        self.continue_bar.pack(fill="x", pady=(0, 8))
        self.detail_tabs = ttk.Notebook(parent)
        self.detail_tabs.pack(fill="both", expand=True)
        self.details = {}
        for name in ("分析步骤", "参数与输入", "Python 复现代码", "运行记录"):
            view = ScrolledText(
                self.detail_tabs,
                wrap="word",
                height=7,
                bd=0,
                padx=10,
                pady=10,
                fg=INK,
                bg="#f4f8f6",
                font=(FONT, 10),
            )
            self.detail_tabs.add(view.frame, text=name)
            self.details[name] = view

    def refresh_history(self):
        for button in self.continue_bar.winfo_children():
            button.destroy()
        self.listing.delete(*self.listing.get_children())
        self.history = {}
        data = runs(self.project) if self.project else []
        if self.result and not any(path == self.result for path, _ in data):
            data.insert(0, (self.result, read_json(self.result / "receipt.json")))
        for i, (folder, receipt) in enumerate(data):
            key = str(i)
            self.history[key] = (folder, receipt)
            state = {
                "success": "已完成",
                "failed": "失败",
                "running": "尚未完成",
                "cancelled": "已取消",
            }.get(receipt.get("status"), "未核实")
            activity = receipt.get("activity", [])
            flow = activity[-1].get("population", {}) if activity else {}
            self.listing.insert("", tk.END, iid=key, values=(folder.name, state, describe(flow)))
        if self.history:
            selected = next(
                (k for k, (path, _) in self.history.items() if path == self.result), "0"
            )
            self.listing.selection_set(selected)
            self.listing.see(selected)
            self.select_run()
        else:
            self.guidance.set("完成一次分析后，在此查看病例流、参数、结果和复现代码。")
            for view in self.details.values():
                self.fill(view, "")

    def select_run(self, *_):
        selected = self.listing.selection()
        if not selected or selected[0] not in self.history:
            return
        path, receipt = self.history[selected[0]]
        self.result = path
        self.open_button.configure(
            state="normal" if (path / "results.html").is_file() else "disabled"
        )
        self.guidance.set(next_step(path, receipt.get("status")))
        self.connect_results(path, receipt.get("status"))
        lines = [str(path)]
        for i, step in enumerate(receipt.get("activity", []), 1):
            lines.extend(["", f"{i}. {step['name']}", describe(step["population"])])
        if receipt.get("error"):
            lines.append(receipt["error"])
        self.fill(self.details["分析步骤"], "\n".join(lines))
        for label, name in (
            ("参数与输入", "workflow.json"),
            ("Python 复现代码", "replay.py"),
            ("运行记录", "run.log"),
        ):
            file = path / name
            data = ""
            if file.is_file() and file.resolve().parent == path:
                with file.open(encoding="utf8", errors="replace") as stream:
                    data = stream.read(200000)
                    if stream.read(1):
                        data += "\n…完整记录见结果目录。"
            self.fill(self.details[label], data)

    def connect_results(self, path, status):
        for button in self.continue_bar.winfo_children():
            button.destroy()
        if status != "success":
            return
        targets = [
            ("dicom/cohort.csv", "提取这份影像", "影像分析", "manifest", "cohort"),
            ("extraction/features.csv", "连接临床与结局", "数据管理", "assemble", "table"),
            (
                "paired-regions/paired-features.csv",
                "连接临床与结局",
                "数据管理",
                "assemble",
                "table",
            ),
            ("data/cohort.csv", "二分类建模", "统计与建模", "study", "table"),
            ("data/cohort.csv", "生存分析", "统计与建模", "survival", "table"),
            ("data/cohort.csv", "纵向变化", "影像分析", "delta", "table"),
            ("model/best-model.rad", "导出推理包", "模型验证", "export", "model"),
            ("models/fusion.rad", "导出联合模型", "模型验证", "export", "model"),
            ("inference/model.rad-inference", "导入推理包", "模型验证", "external", "predict"),
            (
                "predictions/prediction-lock.json",
                "接入随访结局",
                "模型验证",
                "external",
                "evaluate",
            ),
            ("evaluation/evaluation-lock.json", "复核归档", "模型验证", "external", "verify"),
        ]
        for relative, text, title, key, field in targets:
            source = path / relative
            if source.is_file() and source.resolve().is_relative_to(path):
                ttk.Button(
                    self.continue_bar,
                    text=text,
                    style="Primary.TButton",
                    command=lambda t=title, k=key, f=field, s=source: self.transfer(t, k, f, s),
                ).pack(side="left", padx=(0, 8))

    def transfer(self, title, key, field, source):
        self.show(title, key)
        page = self.pages[key]
        if key == "external":
            page.book.select(list(page.fields).index(field))
            target = {"predict": "model", "evaluate": "run", "verify": "evaluation"}[field]
            page.fields[field][target].set(str(source if field == "predict" else source.parent))
        else:
            page.fields[field].set(str(source))
            if field == "table":
                page.load()

    def load_run(self):
        folder = filedialog.askdirectory(title="选择包含 receipt.json 的分析目录")
        if folder:
            path = Path(folder).resolve()
            if read_json(path / "receipt.json").get("status") not in (
                "success",
                "failed",
                "running",
                "cancelled",
            ):
                return messagebox.showerror("无法打开", "请选择含有效分析记录的目录。")
            self.result = path
            self.refresh_history()

    @staticmethod
    def fill(view, text):
        view.configure(state="normal")
        view.delete("1.0", tk.END)
        view.insert(tk.END, text)
        view.configure(state="disabled")

    def open_folder(self):
        path = self.result or self.project
        if path:
            if os.name == "nt":
                os.startfile(path)
            else:
                webbrowser.open(path.as_uri())

    def start_demo(self, mode="image"):
        folder = self.project or filedialog.askdirectory(title="选择示例的保存位置")
        if folder:
            output = Path(folder) / datetime.now().strftime(EXAMPLES[mode][0] + "-%Y%m%d-%H%M%S-%f")
            commands = (
                demo_commands(output)
                if mode == "image"
                else [run_module(mode, "--demo", "--output", output / "report")]
            )
            self.submit(commands, output)

    def submit(self, commands, output_root):
        if self.running:
            messagebox.showinfo("正在运行", "请等待当前分析完成。")
            return
        output = Path(output_root).resolve()
        if output.exists():
            messagebox.showerror("输出目录已存在", "请选择新的结果目录，以保留已有分析。")
            return
        if self.project and output.parent != self.project:
            messagebox.showerror("项目保存位置", "请在当前项目下创建分析，或先切换项目。")
            return
        self.result = None
        self.open_button.configure(state="disabled")
        self.fill(self.log, "")
        self.running = True
        self.cancel_event = threading.Event()
        self.stop_button.configure(state="normal")
        self.progress.configure(mode="indeterminate")
        self.progress.start(15)
        self.status.set("正在准备数据…")

        def worker():
            try:
                run(
                    commands,
                    output,
                    lambda line: self.events.put(("log", line)),
                    cancel=self.cancel_event,
                )
                self.events.put(("done", ("已完成", output)))
            except CancelledError:
                self.events.put(("done", ("已取消", output)))
            except Exception as exc:
                self.events.put(("done", (f"运行失败：{exc}", output)))

        threading.Thread(target=worker, daemon=False).start()

    def poll(self):
        for _ in range(100):
            try:
                kind, item = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.log.configure(state="normal")
                self.log.insert(tk.END, item + "\n")
                self.log.see(tk.END)
                self.log.configure(state="disabled")
                if item.startswith("步骤 ") or " · 纳入 " in item:
                    self.status.set(item[:100])
            else:
                status, output = item
                self.running = False
                self.stop_button.configure(state="disabled")
                self.progress.stop()
                if self.closing:
                    self.root.destroy()
                    return
                self.progress.configure(mode="determinate", value=0)
                self.status.set(status)
                if (output / "results.html").is_file():
                    self.result = output
                    self.open_button.configure(state="normal")
                    self.show("研究成果")
                if status.startswith("运行失败") and not self.log.winfo_ismapped():
                    self.toggle_log()
                if "cohort" in self.pages:
                    self.set_output(self.pages["cohort"])
        self._poll_id = self.root.after(80, self.poll)

    def open_results(self):
        if self.result and (self.result / "results.html").is_file():
            webbrowser.open((self.result / "results.html").as_uri())

    def cancel(self):
        if self.running:
            self.cancel_event.set()
            self.stop_button.configure(state="disabled")
            self.status.set("正在停止任务并保存日志…")

    def close(self):
        if self.running:
            if not self.closing and messagebox.askyesno(
                "分析进行中", "是否取消本次分析并关闭窗口？已产生的文件和日志会保留。"
            ):
                self.closing = True
                self.cancel()
        else:
            self.root.after_cancel(self._poll_id)
            self.root.destroy()
