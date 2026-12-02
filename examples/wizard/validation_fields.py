"""Local tkinter fields used by the external validation and paired-region pages."""

import sys
from datetime import datetime
from pathlib import Path
from tkinter import StringVar, filedialog, ttk

REAL_EXAMPLES = Path(__file__).resolve().parents[1] / "real"


def script_command(name, *arguments):
    return [sys.executable, str(REAL_EXAMPLES / name), *map(str, arguments)]


def input_path(value, label, *, folder=False):
    if not value.strip():
        raise ValueError(f"请选择{label}。")
    path = Path(value.strip()).expanduser()
    if not (path.is_dir() if folder else path.is_file()):
        raise ValueError(f"{label}不存在：{path}")
    return path.resolve()


def fresh_run_directory(parent, prefix):
    base = input_path(parent, "结果保存位置", folder=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return base / f"{prefix}-{stamp}"


def note(parent, row, text, *, span=3):
    ttk.Label(parent, text=text, wraplength=620, justify="left", foreground="#44584f").grid(
        row=row, column=0, columnspan=span, sticky="w", pady=(3, 8)
    )


def text_field(parent, row, label, default="", *, column=0, span=2):
    value = StringVar(master=parent, value=default)
    entry = ttk.Entry(parent, textvariable=value)
    ttk.Label(parent, text=label).grid(
        row=row, column=column, sticky="w", padx=(12 if column else 0, 10), pady=3
    )
    entry.grid(row=row, column=column + 1, columnspan=span, sticky="ew", pady=3)
    return value


def path_field(parent, row, label, *, patterns=None):
    """Choose a folder when patterns is None; paths can also be pasted directly."""
    value = StringVar(master=parent)
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
    ttk.Entry(parent, textvariable=value).grid(row=row, column=1, sticky="ew", pady=3)

    def browse():
        if patterns is None:
            selected = filedialog.askdirectory(parent=parent, title=label, mustexist=True)
        else:
            selected = filedialog.askopenfilename(
                parent=parent, title=label, filetypes=(*patterns, ("所有文件", "*"))
            )
        if selected:
            value.set(selected)

    ttk.Button(parent, text="选择…", command=browse, width=8).grid(
        row=row, column=2, sticky="e", padx=(6, 0), pady=3
    )
    return value
