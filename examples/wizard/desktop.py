"""Launch the local Radiomics research wizard from a source checkout or unpacked sdist."""

import queue
import threading
import webbrowser
from pathlib import Path
from tkinter import END, Canvas, PhotoImage, StringVar, filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from cohort import CohortPage
from demo import demo_commands
from external import ExternalPage
from regions import RegionsPage
from runner import run


class Wizard:
    def __init__(self, root):
        self.root = root
        self.running = False
        self.events = queue.Queue()
        self.result = None
        root.title("Radiomics · 本地影像研究")
        root.geometry("1040x820")
        root.minsize(760, 580)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        style = ttk.Style()
        style.configure("TNotebook.Tab", padding=(12, 6))
        style.configure("TButton", padding=(6, 3))
        style.configure("Brand.TLabel", foreground="#174f46", font=("Georgia", 24, "bold"))
        header = ttk.Frame(root, padding=(22, 12))
        header.grid(row=0, column=0, sticky="ew")
        artwork = Path(__file__).resolve().parents[2] / "website" / "_static" / "brand"
        if (artwork / "mark.png").is_file():
            self.icon = PhotoImage(file=str(artwork / "mark.png")).subsample(8)
            root.iconphoto(True, self.icon)
            ttk.Label(header, image=self.icon, padding=(0, 0, 7, 0)).pack(side="left")
        ttk.Label(header, text="Radiomics", style="Brand.TLabel").pack(side="left")
        ttk.Label(header, text="本地影像研究", padding=(16, 0)).pack(side="left")
        tabs = ttk.Notebook(root)
        tabs.grid(row=1, column=0, sticky="nsew", padx=18)
        demo = ttk.Frame(tabs, padding=24)
        tabs.add(demo, text="运行示例")
        cohort_tabs = ttk.Notebook(tabs)
        tabs.add(cohort_tabs, text="分析自己的队列")
        for notebook, title, page in (
            (cohort_tabs, "影像与临床", CohortPage),
            (cohort_tabs, "瘤内与瘤周", RegionsPage),
            (tabs, "验证外院模型", ExternalPage),
        ):
            pane = ttk.Frame(notebook)
            notebook.add(pane, text=title)
            canvas = Canvas(pane, highlightthickness=0, borderwidth=0)
            bar = ttk.Scrollbar(pane, orient="vertical", command=canvas.yview)
            canvas.configure(yscrollcommand=bar.set)
            bar.pack(side="right", fill="y")
            canvas.pack(side="left", fill="both", expand=True)
            content = page(canvas, self.submit)
            item = canvas.create_window((0, 0), window=content, anchor="nw")
            content.bind("<Configure>", lambda _, c=canvas: c.configure(scrollregion=c.bbox("all")))
            canvas.bind(
                "<Configure>", lambda event, c=canvas, i=item: c.itemconfigure(i, width=event.width)
            )
        if (artwork / "readme-cover.png").is_file():
            self.cover = PhotoImage(file=str(artwork / "readme-cover.png")).subsample(3)
            ttk.Label(demo, image=self.cover).pack(anchor="w", pady=(0, 15))
        ttk.Label(demo, text="第一次运行", font=("Microsoft YaHei", 17, "bold")).pack(anchor="w")
        ttk.Label(
            demo,
            text="用合成影像和 ROI 提取 107 项特征，再比较影像、临床与联合模型。",
            wraplength=580,
            padding=(0, 12),
        ).pack(anchor="w")
        ttk.Button(demo, text="选择保存位置并运行示例", command=self.start_demo).pack(anchor="w")
        footer = ttk.Frame(root, padding=(18, 8))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.status = StringVar(value="就绪")
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.open_button = ttk.Button(
            footer, text="查看本次结果", command=self.open_results, state="disabled"
        )
        self.open_button.grid(row=0, column=1)
        self.log = ScrolledText(footer, height=5, wrap="word", state="disabled")
        self.log.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def start_demo(self):
        folder = filedialog.askdirectory(title="选择保存示例的父目录")
        if folder:
            from datetime import datetime

            output = Path(folder) / datetime.now().strftime("radiomics-demo-%Y%m%d-%H%M%S")
            self.submit(demo_commands(output), output)

    def submit(self, commands, output_root):
        if self.running:
            messagebox.showinfo("正在运行", "请等待当前分析完成。")
            return
        output = Path(output_root).resolve()
        if output.exists():
            messagebox.showerror("输出目录已存在", "请选择新的结果目录，以保留已有分析。")
            return
        self.result = None
        self.open_button.configure(state="disabled")
        self.log.configure(state="normal")
        self.log.delete("1.0", END)
        self.log.configure(state="disabled")
        self.running = True
        self.status.set("运行中")

        def worker():
            try:
                run(commands, output, lambda line: self.events.put(("log", line)))
                self.events.put(("done", ("已完成", output)))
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
                self.log.insert(END, item + "\n")
                self.log.see(END)
                self.log.configure(state="disabled")
            else:
                status, output = item
                self.running = False
                self.status.set(status)
                if (output / "results.html").is_file():
                    self.result = output
                    self.open_button.configure(state="normal")
        self.root.after(100, self.poll)

    def open_results(self):
        if self.result:
            webbrowser.open((self.result / "results.html").as_uri())

    def close(self):
        if self.running:
            messagebox.showinfo("分析进行中", "请在任务完成后关闭窗口。")
        else:
            self.root.destroy()
