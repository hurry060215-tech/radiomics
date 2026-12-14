"""Image measurement controls shared by NIfTI folder and manifest workflows."""

import math
from tkinter import StringVar, ttk

PROFILES = {
    "Original · 107 项": "original",
    "Original + Wavelet + LoG · 默认 1,130 项": "standard",
    "Original + Wavelet": "wavelet",
    "Original + LoG": "log",
    "Original + 四种强度变换": "pointwise",
    "Original + 强度变换与梯度": "transforms",
    "Original + LBP 2D / 3D": "lbp",
    "全部滤波器": "all",
}
NORMALIZATIONS = {"保留原始强度": None, "ROI Z-score": "z_score", "ROI Min-Max": "min_max"}


def numbers(text, label, length=None):
    try:
        values = [float(v) for v in text.replace(",", " ").replace("，", " ").split()]
    except ValueError as exc:
        raise ValueError(f"{label}请使用空格分隔的数值。") from exc
    if not values or not all(map(math.isfinite, values)) or (length and len(values) != length):
        raise ValueError(f"{label}需要{length or '一组'}个有限数值。")
    return values


def options(fields):
    profile = PROFILES[fields["profile"]]
    result = dict(profile=profile, preparation=[])
    drift = numbers(fields.get("drift", "0"), "头文件容差", 1)[0]
    if drift < 0:
        raise ValueError("头文件容差不能为负。")
    result["max_header_drift_mm"] = drift
    if fields["width"].strip():
        width = numbers(fields["width"], "固定箱宽", 1)[0]
        if width <= 0:
            raise ValueError("固定箱宽必须为正。")
        result["bin_width"] = width
    if fields["spacing"].strip():
        xyz = numbers(fields["spacing"], "体素间距", 3)
        if min(xyz) <= 0:
            raise ValueError("三个轴的间距均须为正。")
        result["preparation"].append(
            dict(
                operation="resample_spacing",
                spacing_mm=xyz,
                interpolation="linear",
                outside=0.0,
            )
        )
    if fields["clip"].strip():
        low, high = numbers(fields["clip"], "截断范围", 2)
        if low >= high:
            raise ValueError("强度下限必须小于上限。")
        result["preparation"].append(dict(operation="clip_range", lower=low, upper=high))
    method = NORMALIZATIONS[fields["normalization"]]
    if method:
        result["preparation"].append(dict(operation="normalize", method=method, statistics="roi"))
    if profile in ("standard", "all", "log"):
        sigmas = numbers(fields["sigmas"], "LoG σ")
        if min(sigmas) <= 0 or len(set(sigmas)) != len(sigmas):
            raise ValueError("LoG 尺度须为互不重复的正数。")
        result["sigmas"] = sigmas
    if profile in ("standard", "all", "wavelet"):
        levels = int(fields["levels"])
        if levels < 1 or not fields["wavelet"].strip():
            raise ValueError("请指定小波名称和正整数层数。")
        result.update(wavelet=fields["wavelet"].strip(), levels=levels)
    return result


class Measurement(ttk.LabelFrame):
    def __init__(self, parent):
        super().__init__(parent, text="特征与预处理", padding=10)
        self.columnconfigure(1, weight=1)
        self.columnconfigure(3, weight=1)
        self.fields = {}
        self.widgets = {}
        self.add(0, 0, "profile", "特征方案", next(iter(PROFILES)), tuple(PROFILES), span=3)
        self.add(1, 0, "spacing", "间距 x y z（mm）", "")
        self.add(1, 2, "clip", "截断下限 上限", "")
        self.add(
            2, 0, "normalization", "强度标准化", next(iter(NORMALIZATIONS)), tuple(NORMALIZATIONS)
        )
        self.add(2, 2, "width", "固定箱宽", "")
        self.add(3, 0, "sigmas", "LoG σ（mm）", "1 2 3")
        self.add(3, 2, "wavelet", "小波", "coif1")
        self.add(4, 0, "drift", "头文件容差（mm）", "0")
        self.add(4, 2, "levels", "小波层数", "1")
        ttk.Label(
            self,
            text="留空沿用原网格和强度范围。固定箱宽优先于分箱数。"
            "仅在确认偏差来自头文件舍入时设置正容差。",
            wraplength=510,
            style="Hint.TLabel",
        ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.fields["profile"].trace_add("write", self.refresh)
        self.refresh()

    def add(self, row, col, key, label, default, choices=(), span=1):
        ttk.Label(self, text=label).grid(row=row, column=col, sticky="w", padx=(8 if col else 0, 8))
        var = self.fields[key] = StringVar(self, value=default)
        widget = (
            ttk.Combobox(self, values=choices, textvariable=var, state="readonly", width=15)
            if choices
            else ttk.Entry(self, textvariable=var, width=12)
        )
        widget.grid(row=row, column=col + 1, columnspan=span, sticky="ew", pady=3)
        self.widgets[key] = widget

    def refresh(self, *_):
        profile = PROFILES[self.fields["profile"].get()]
        for key, enabled in (
            ("sigmas", profile in ("standard", "all", "log")),
            ("levels", profile in ("standard", "all", "wavelet")),
            ("wavelet", profile in ("standard", "all", "wavelet")),
        ):
            self.widgets[key].configure(state="normal" if enabled else "disabled")

    def values(self):
        return options({key: value.get() for key, value in self.fields.items()})
