"""Prepare a NIfTI cohort and clinical study from user-declared roles."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Pair:
    key: str
    image: Optional[Path]
    mask: Optional[Path]


def nifti_stem(name):
    suffix = next((s for s in (".nii.gz", ".nii") if name.lower().endswith(s)), "")
    return name[: -len(suffix)] if suffix else name


def scan_pairs(images, masks, mask_suffix=""):
    def collect(directory, suffix):
        root = Path(directory)
        if not root.is_dir():
            raise ValueError(f"文件夹不存在：{root}")
        out = {}
        for path in sorted(root.iterdir()):
            if not path.is_file() or not path.name.lower().endswith((".nii.gz", ".nii")):
                continue
            key = nifti_stem(path.name)
            if suffix:
                if not key.endswith(suffix):
                    raise ValueError(f"ROI 文件名不含所选后缀 {suffix!r}：{path.name}")
                key = key[: -len(suffix)]
            if not key or key in out:
                raise ValueError(f"文件夹内有空键或重复影像键：{key!r}")
            out[key] = path.resolve()
        if not out:
            raise ValueError(f"文件夹内没有 .nii 或 .nii.gz 文件：{root}")
        return out

    a, b = collect(images, ""), collect(masks, mask_suffix)
    return [Pair(k, a.get(k), b.get(k)) for k in sorted(a.keys() | b.keys())]


def excel_book(path):
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError(
            "读取 XLSX 需要 openpyxl；请在向导环境安装 openpyxl，或将工作表另存为 UTF-8 CSV。"
        ) from exc
    return openpyxl.load_workbook(path, read_only=True, data_only=True)


def sheet_names(path):
    if Path(path).suffix.lower() != ".xlsx":
        return []
    book = excel_book(path)
    try:
        return list(book.sheetnames)
    finally:
        book.close()


def read_table(path, sheet=None):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = path.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            content = raw.decode("utf-16")
        else:
            try:
                content = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                content = raw.decode("gb18030")
        rows = list(csv.reader(io.StringIO(content, newline="")))
    elif path.suffix.lower() == ".xlsx":
        book = excel_book(path)
        try:
            tab = book[sheet or book.sheetnames[0]]

            def value(cell):
                v = cell.value
                if v is None:
                    return ""
                # Preserve the displayed identity of zero-padded numeric patient keys.
                fmt = cell.number_format or ""
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and fmt
                    and set(fmt) == {"0"}
                    and int(v) == v
                ):
                    return str(int(v)).zfill(len(fmt))
                return str(v)

            rows = [[value(c) for c in row] for row in tab.iter_rows()]
        finally:
            book.close()
    else:
        raise ValueError("请选择 CSV 或 XLSX 文件。")
    if not rows:
        raise ValueError("队列表为空。")
    headers = [str(v).strip() for v in rows[0]]
    while headers and not headers[-1]:
        headers.pop()
    if not headers or any(not x for x in headers) or len(headers) != len(set(headers)):
        raise ValueError("表头必须非空且不重复。")
    result = []
    for i, row in enumerate(rows[1:], 2):
        if not any(str(x).strip() for x in row):
            continue
        if any(str(x).strip() for x in row[len(headers) :]):
            raise ValueError(f"第 {i} 行含没有表头的数据。")
        values = list(row[: len(headers)]) + [""] * max(0, len(headers) - len(row))
        result.append(dict(zip(headers, values)))
    if not result:
        raise ValueError("队列表只有表头。")
    return headers, result


def map_table(pairs, headers, rows, roles):
    keys = {p.key for p in pairs}
    roleset = {roles[n] for n in ("sample", "patient", "outcome", "group")}
    if not roleset <= set(headers) or "" in roleset:
        raise ValueError("请指定存在于表内的影像键、患者键、结局和分组列。")
    if {roles["outcome"], roles["group"]} & {roles["patient"], roles["sample"]} or roles[
        "outcome"
    ] == roles["group"]:
        raise ValueError("结局和分组须与影像键、患者键以及彼此区分。")
    numeric, categorical = roles["numeric"], roles["categorical"]
    features = numeric + categorical
    if (
        not features
        or len(set(features)) != len(features)
        or set(features) & roleset
        or not set(features) <= set(headers)
    ):
        raise ValueError("联合建模至少选择一个临床变量；数值、类别、身份、分组和结局角色不能重叠。")
    train = roles["train"]
    test = roles.get("test", "")
    source_groups = {r[roles["group"]].strip() for r in rows}
    if (
        "" in source_groups
        or train not in source_groups
        or (test and (test == train or test not in source_groups))
    ):
        raise ValueError("请在分组实际值中指定训练组；留出组须与训练组不同。")
    if (source_groups - {train, test}) & {"train", "test"}:
        raise ValueError("未映射的分组使用了 train/test 保留名称，请显式核对训练与留出组。")
    mapped = {}
    patients = {}
    for row in rows:
        sample = nifti_stem(row[roles["sample"]].strip())
        patient = row[roles["patient"]].strip()
        target = row[roles["outcome"]].strip()
        source_group = row[roles["group"]].strip()
        group = (
            "train" if source_group == train else "test" if source_group == test else source_group
        )
        if not patient or not sample or sample in mapped:
            raise ValueError(f"患者键、影像键不能为空，同一影像键只能有一行：{sample!r}")
        if group == "train" and not target:
            raise ValueError(f"训练病例缺少真实结局：{sample}")
        membership = (group, target)
        if patient in patients and patients[patient] != membership:
            raise ValueError(f"同一患者出现不同分组或结局：{patient}")
        patients[patient] = membership
        dest = dict(sample_id=sample, patient_id=patient, cohort=group, target=target)
        for name in features:
            val = row[name].strip()
            if name in numeric and val:
                try:
                    if not math.isfinite(float(val)):
                        raise ValueError
                except ValueError as exc:
                    raise ValueError(f"数值临床列 {name!r} 含非数值或无穷值：{sample}") from exc
            dest["clinical::" + name] = val
        if roles["task"] == "regression" and target:
            try:
                if not math.isfinite(float(target)):
                    raise ValueError
            except ValueError as exc:
                raise ValueError("回归结局必须是有限数值。") from exc
        mapped[sample] = dest
    if keys != mapped.keys():
        missing = sorted(keys - mapped.keys())
        extra = sorted(mapped.keys() - keys)
        raise ValueError(
            f"影像和表格键不完全匹配：缺表格 {len(missing)} 个 {missing[:3]}，"
            f"多表格 {len(extra)} 个 {extra[:3]}。"
        )
    classes = sorted({v["target"] for v in mapped.values() if v["cohort"] == "train"})
    if roles["task"] == "binary":
        positive = roles["positive"]
        if len(classes) != 2 or positive not in classes:
            raise ValueError("训练组必须有两个类别，并明确指定阳性类别。")
        classes = [next(c for c in classes if c != positive), positive]
    elif roles["task"] == "multiclass" and len(classes) < 3:
        raise ValueError("多分类训练组至少需要三个类别。")
    if roles["task"] != "regression" and any(
        v["target"] and v["target"] not in classes for v in mapped.values()
    ):
        raise ValueError("有结局未出现在训练组的类别定义中。")
    return mapped, [] if roles["task"] == "regression" else classes


def write_csv(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def check_folds(mapped, task, outer, inner):
    if min(outer, inner) < 2:
        raise ValueError("内、外层折数都须至少为 2。")
    # Match the grouped native splitter: repeated lesions do not increase independent n.
    patients = {r["patient_id"]: r["target"] for r in mapped.values() if r["cohort"] == "train"}
    counts = Counter(patients.values()) if task != "regression" else {"全部": len(patients)}
    for name, n in counts.items():
        if n < outer or n - math.ceil(n / outer) < inner:
            raise ValueError(
                f"训练组 {name!r} 仅有 {n} 个不同患者，"
                f"不能进行 {outer} 外层 / {inner} 内层患者分组交叉验证。"
            )


def prepare(args):
    pairs = scan_pairs(args.images, args.masks, args.mask_suffix)
    incomplete = [p for p in pairs if not p.image or not p.mask]
    if incomplete:
        raise ValueError(
            f"影像和 ROI 未完整配对：{len(incomplete)} 个，例如 {incomplete[0].key!r}。"
        )
    mapped = {}
    classes = []
    if args.table:
        headers, rows = read_table(args.table, args.sheet)
        roles = dict(
            sample=args.sample,
            patient=args.patient,
            outcome=args.outcome,
            group=args.group,
            numeric=args.numeric,
            categorical=args.categorical,
            train=args.train,
            test=args.test,
            task=args.task,
            positive=args.positive,
        )
        mapped, classes = map_table(pairs, headers, rows, roles)
        check_folds(mapped, args.task, args.cv, args.inner_cv)
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    # The NIfTI reader requires both ID fields. In extraction-only mode this is a record
    # key. Modeling always supplies the explicitly mapped patient identity from the table.
    manifest = [
        dict(
            sample_id=p.key,
            image=str(p.image),
            mask=str(p.mask),
            patient_id=mapped[p.key]["patient_id"] if mapped else p.key,
        )
        for p in pairs
    ]
    write_csv(output / "cohort.csv", list(manifest[0]), manifest)
    if mapped:
        records = [mapped[p.key] for p in pairs]
        write_csv(output / "clinical.csv", list(records[0]), records)
        metadata = dict(
            roles=roles,
            classes=classes,
            clinical_source_sha256=hashlib.sha256(args.table.read_bytes()).hexdigest(),
            source_rows=len(records),
            patient_groups=dict(Counter({r["patient_id"]: r["cohort"] for r in records}.values())),
        )
        (output / "roles.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"已准备 {len(pairs)} 对影像和 ROI。", flush=True)


def make_study(args):
    roles = json.loads((args.inputs / "roles.json").read_text(encoding="utf8"))["roles"]
    features = args.extraction / "features.csv"
    with features.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames
        ids = [r["sample_id"] for r in reader]
    with (args.inputs / "cohort.csv").open(encoding="utf8", newline="") as file:
        expected = [r["sample_id"] for r in csv.DictReader(file)]
    sidecar = features.with_suffix(".csv.manifest.json")
    manifest = json.loads(sidecar.read_text(encoding="utf8"))
    expected_columns = [f["name"] for f in manifest["features"]]
    workflow = manifest["effective_parameters"]["workflow"]
    profile = workflow["extraction"]["profile"]
    known = set(expected_columns)
    names = [c for c in header if c in known]
    filtered = workflow.get("filters", {})
    channels = filtered.get("channel_names", [])
    if args.profile == "original":
        valid = profile == "python_original_v1" and len(names) == 107
    else:
        valid = (
            profile == "filtered_v1"
            and filtered.get("profile") == args.profile
            and len(channels) > 1
            and len(names) == 107 + 93 * (len(channels) - 1)
        )
    if (
        not valid
        or len(set(names)) != len(names)
        or names != expected_columns
        or len(ids) != len(set(ids))
        or set(ids) != set(expected)
    ):
        raise ValueError("特征协议或配对病例导出不完整，请核查提取报告及失败清单。")

    def relative(path):
        import os

        return Path(os.path.relpath(path, args.output.parent)).as_posix()

    spec = dict(
        schema_version=1,
        table=relative(features),
        feature_manifest=relative(features.with_suffix(".csv.manifest.json")),
        clinical=relative(args.inputs / "clinical.csv"),
        clinical_key="sample",
        clinical_id_column="sample_id",
        id_column="sample_id",
        patient_column="patient_id",
        cohort_column="cohort",
        outcome_column="target",
        numeric_features=names + ["clinical::" + c for c in roles["numeric"]],
        categorical_features=["clinical::" + c for c in roles["categorical"]],
        join_policy="exact",
    )
    with args.output.open("x", encoding="utf8") as file:
        json.dump(spec, file, ensure_ascii=False, indent=2)


HERE = Path(__file__).resolve().parent
REAL = HERE.parent / "real"


def extract_command(
    cohort,
    extraction,
    *,
    label=1,
    bins=32,
    jobs=1,
    profile="original",
    preparation=(),
    sigmas=(1, 2, 3),
    wavelet="coif1",
    levels=1,
    bin_width=None,
    max_header_drift_mm=0,
):
    if profile == "original" and max_header_drift_mm == 0:
        command = [sys.executable, str(REAL / "nifti_extract.py"), "--features", "original107"]
    else:
        command = [sys.executable, "-m", "ov_radiomics.filters", "--profile", profile]
        command.extend(["--max-header-drift-mm", str(max_header_drift_mm)])
        if profile in ("log", "standard", "all"):
            command.extend(["--sigmas", *map(str, sigmas)])
        if profile in ("wavelet", "standard", "all"):
            command.extend(["--wavelet", wavelet, "--levels", str(levels)])
    command.extend(
        [
            "--cohort",
            str(cohort),
            "--labels",
            str(label),
            "--n-jobs",
            str(jobs),
            "--preview-samples",
            "1",
            "--output",
            str(extraction),
        ]
    )
    if preparation:
        command.extend(["--preparation", json.dumps(preparation, allow_nan=False)])
    if bin_width is not None:
        command.extend(["--bin-width", str(bin_width)])
    else:
        command.extend(["--bin-count", str(bins)])
    return command


def workflow_commands(
    images,
    masks,
    output,
    *,
    mask_suffix="",
    label=1,
    bins=32,
    jobs=1,
    table=None,
    sheet="",
    roles=None,
    classes=(),
    cv=3,
    inner_cv=2,
    threshold=0.5,
    profile="original",
    preparation=(),
    sigmas=(1, 2, 3),
    wavelet="coif1",
    levels=1,
    bin_width=None,
    max_header_drift_mm=0,
    models=None,
):
    """Build ordinary executable argv for the shared runner and its editable replay file."""
    root = Path(output).absolute()
    inputs = root / "inputs"
    extraction = root / "extraction"
    prepare = [
        sys.executable,
        str(HERE / "cohort_io.py"),
        "prepare",
        "--images",
        str(Path(images).absolute()),
        "--masks",
        str(Path(masks).absolute()),
        "--mask-suffix",
        mask_suffix,
        "--output",
        str(inputs),
    ]
    extract = extract_command(
        inputs / "cohort.csv",
        extraction,
        label=label,
        bins=bins,
        jobs=jobs,
        profile=profile,
        preparation=preparation,
        sigmas=sigmas,
        wavelet=wavelet,
        levels=levels,
        bin_width=bin_width,
        max_header_drift_mm=max_header_drift_mm,
    )
    if table is None:
        return [prepare, extract]
    prepare.extend(
        [
            "--table",
            str(Path(table).absolute()),
            "--task",
            roles["task"],
            "--cv",
            str(cv),
            "--inner-cv",
            str(inner_cv),
        ]
    )
    if sheet:
        prepare.extend(["--sheet", sheet])
    for name in ("sample", "patient", "outcome", "group", "train", "test", "positive"):
        prepare.append(f"--{name}={roles[name]}")
    for kind in ("numeric", "categorical"):
        prepare.extend(f"--{kind}={name}" for name in roles[kind])
    study = [
        sys.executable,
        str(HERE / "cohort_io.py"),
        "study",
        "--profile",
        profile,
        "--inputs",
        str(inputs),
        "--extraction",
        str(extraction),
        "--output",
        str(inputs / "study.json"),
    ]
    train = [
        sys.executable,
        str(REAL / "train_table.py"),
        "train",
        "--study",
        str(inputs / "study.json"),
        "--task",
        roles["task"],
        "--models",
        *(models or ["Ridge" if roles["task"] == "regression" else "LR"]),
        "--fit-unit",
        "sample",
        "--scoring-unit",
        "patient",
        "--cv",
        str(cv),
        "--inner-cv",
        str(inner_cv),
        "--threshold",
        str(threshold),
        "--n-jobs",
        str(jobs),
        "--plots",
        "--output",
        str(root / "model"),
    ]
    if classes:
        train.extend(["--classes", *classes])
    return [prepare, extract, study, train]


def roi_preview(pair, label, *, max_header_drift_mm=0):
    """Return a PNG and slice metadata; compare physical grids before overlaying raw voxels."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    import ov_radiomics as rad
    from ov_radiomics.plot_style import COLORS

    image = rad.image.read_nifti(pair.image)
    mask = rad.mask.read_nifti(pair.mask)
    if image.geometry["unit"] == "unknown" and max_header_drift_mm == 0:
        rad.ImageSample({"sample_id": "preview", "patient_id": "preview"}, image, mask)
        correction = ""
    else:
        mask, drift, resampled = rad.filters.align_mask(image, mask, max_header_drift_mm)
        correction = f" · 已校正头文件偏差 {drift:.5g} mm" if resampled else ""
    values = image.array
    roi = mask.array == label
    if not roi.any():
        raise ValueError(f"掩膜中没有 ROI 标签 {label}。")
    n = int(roi.sum())
    z = int(np.argmax(roi.sum(axis=(1, 2)))) if roi.ndim == 3 else None
    if z is not None:
        values = values[z]
        roi = roi[z]
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("当前切面没有可显示的有限影像强度。")
    vmin, vmax = np.percentile(finite, [1, 99])
    if not vmin < vmax:
        vmin, vmax = finite.min() - 0.5, finite.max() + 0.5
    fig = Figure(figsize=(7.6, 3.4), dpi=100, constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for axis, title in zip(axes, ("Image", "Image + ROI")):
        axis.imshow(
            values, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, interpolation="nearest"
        )
        axis.set_title(title, color=COLORS["ink"])
        axis.set_axis_off()
    color = np.zeros((*roi.shape, 4))
    color[roi] = [0.88, 0.30, 0.12, 0.47]
    axes[1].imshow(color, origin="lower", interpolation="nearest")
    data = io.BytesIO()
    fig.savefig(data, format="png")
    return data.getvalue(), f"ROI 标签 {label} · {n} 个体素" + correction + (
        f" · ROI 面积最大切面 z={z}（从 0 起）" if z is not None else " · 二维切面"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--mask-suffix", default="")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--table", type=Path)
    p.add_argument("--sheet")
    for role in ("sample", "patient", "outcome", "group", "train", "test", "positive"):
        p.add_argument("--" + role, default="")
    p.add_argument("--numeric", action="append", default=[])
    p.add_argument("--categorical", action="append", default=[])
    p.add_argument("--task", choices=["binary", "multiclass", "regression"], default="binary")
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--inner-cv", type=int, default=2)
    s = sub.add_parser("study")
    s.add_argument("--profile", default="original")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--extraction", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        (prepare if args.command == "prepare" else make_study)(args)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    main()
