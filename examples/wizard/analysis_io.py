"""Validate and connect local research files without guessing identifiers or outcomes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

if __package__:
    from .cohort_io import read_table, write_csv
else:
    from cohort_io import read_table, write_csv


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def keyed(rows, column):
    mapping = {}
    for i, row in enumerate(rows, 2):
        value = row[column].strip()
        if not value or value in mapping:
            raise ValueError(f"列 {column} 第 {i} 行的编号为空或重复，请先核查。")
        mapping[value] = dict(row, **{column: value})
    return mapping


def assemble(args):
    """Join explicit one-to-one keys, save missing records even on a rejected join."""
    args.output.mkdir(parents=True, exist_ok=False)
    names, rows = read_table(args.input, args.sheet)
    base = keyed(rows, args.id)
    files = [{"table": str(args.input), "key": args.id, "sha256": digest(args.input)}]
    for path, column in args.add:
        extra_names, extra_rows = read_table(path)
        other = keyed(extra_rows, column)
        missing = sorted(base.keys() - other.keys())
        unexpected = sorted(other.keys() - base.keys())
        if missing or unexpected:
            write_csv(
                args.output / "unmatched.csv",
                ["id", "reason"],
                [
                    *[{"id": key, "reason": "补充表缺少编号"} for key in missing],
                    *[{"id": key, "reason": "主表缺少编号"} for key in unexpected],
                ],
            )
            raise ValueError(
                f"{path} 配对失败：补充表缺少 {len(missing)} 个，主表缺少 {len(unexpected)} 个。"
            )
        extra_names.remove(column)
        overlap = set(names).intersection(extra_names)
        if overlap:
            raise ValueError(f"重名字段 {sorted(overlap)}，请先明确来源并改名。")
        for key, row in base.items():
            row.update({name: other[key][name] for name in extra_names})
        names.extend(extra_names)
        files.append({"table": str(path), "key": column, "sha256": digest(path)})
    write_csv(args.output / "cohort.csv", names, base.values())
    write_csv(
        args.output / "missing.csv",
        ["column", "missing", "total"],
        [
            {
                "column": name,
                "missing": sum(not row[name].strip() for row in base.values()),
                "total": len(base),
            }
            for name in names
        ],
    )
    save_json(
        args.output / "summary.json",
        dict(
            n_input=len(base),
            n_included=len(base),
            n_excluded=0,
            unit="记录",
            sources=files,
            columns=len(names),
            sheet=args.sheet,
        ),
    )
    print(f"按 {args.id} 核对完成：{len(base)} 条记录、{len(names)} 列。")


def delta(args):
    """Use the native pair validator; distinguish lesions, modalities, regions and visits."""
    import numpy as np

    import ov_radiomics as rad
    from ov_radiomics._native_common import numeric_buffer

    names, rows = read_table(args.input)
    mapping = {
        "sample_id": args.id,
        "patient_id": args.patient,
        "timepoint": args.time,
        "lesion_id": args.lesion,
        "modality": args.modality,
        "region": args.region,
    }
    if set(mapping.values()).intersection(args.features) or len(set(mapping.values())) != 6:
        raise ValueError("样本、患者、时间点、病灶、模态、区域与数值列须分开指定。")
    if not set(mapping.values()).union(args.features).issubset(names):
        raise ValueError("请核对配对键及特征列名。")
    samples, values = [], []
    for row in keyed(rows, args.id).values():
        sample = {key: row[name].strip() for key, name in mapping.items()}
        if not all(sample.values()):
            raise ValueError("每个时间点都须有完整的病灶配对键。")
        for field in ("center", "slide_id"):
            if field in names:
                sample[field] = row[field].strip() or None
        samples.append(sample)
        numbers = []
        for feature in args.features:
            text = row[feature].strip()
            if text and not np.isfinite(float(text)):
                raise ValueError("请将缺失项留空，不可填入无穷值或 NaN。")
            numbers.append(float(text) if text else np.nan)
        values.append(numbers)
    table = rad.FeatureTable(
        dict(
            samples=samples,
            features=[
                dict(name=name, definition="User-supplied paired measurement", unit="unspecified")
                for name in args.features
            ],
            data=numeric_buffer(values),
            effective_parameters={"input_sha256": digest(args.input)},
            quality=[],
        )
    )
    result = rad.research.delta(
        table, baseline=args.baseline, followup=args.followup, zero_denominator=args.zero
    )
    args.output.mkdir(parents=True, exist_ok=False)
    result.save(args.output / "delta.csv")
    save_json(args.output / "pairs.json", result.provenance)
    save_json(
        args.output / "summary.json",
        dict(
            n_input=len(rows),
            n_included=len(rows),
            n_excluded=0,
            unit="扫描记录",
            n_pairs=len(result.provenance),
            baseline=args.baseline,
            followup=args.followup,
            zero_denominator=args.zero,
            fields=mapping,
            features=args.features,
        ),
    )
    print(f"核对 {len(rows)} 条扫描记录，得到 {len(result.provenance)} 对病灶。")


def export(args):
    import ov_radiomics as rad

    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "model.rad-inference"
    rad.load_model(args.model).export_inference(output)
    rad.load_inference(output)
    save_json(
        args.output / "export.json",
        dict(
            source_sha256=digest(args.model),
            inference_sha256=digest(output),
        ),
    )
    print(f"推理包已重新加载核对：{output}")


def column_digest(names):
    return hashlib.sha256(json.dumps(list(names), ensure_ascii=False).encode("utf8")).hexdigest()


def encode_selection(names, chosen):
    """A compact set of column ranges avoids the Windows command-line size limit."""
    positions = {name: i for i, name in enumerate(names)}
    ranges = []
    for name in chosen:
        pos = positions[name]
        if ranges and pos == ranges[-1][1]:
            ranges[-1][1] += 1
        else:
            ranges.append([pos, pos + 1])
    return json.dumps(ranges, separators=(",", ":"))


def expand_selection(args):
    with args.table.open(encoding="utf-8-sig", newline="") as handle:
        names = next(csv.reader(handle))
    if column_digest(names) != args.header:
        raise ValueError("表头已更改，请重新读取并核对选列。")
    selected = {}
    for key in ("features", "categorical"):
        groups = json.loads(getattr(args, key))
        cols = []
        for start, end in groups:
            if not 0 <= start < end <= len(names):
                raise ValueError("所选列超出范围。")
            cols.extend(names[start:end])
        selected[key] = cols
    if not selected["features"]:
        raise ValueError("请至少选择一列数值变量。")
    if set(selected["features"]).intersection(selected["categorical"]):
        raise ValueError("数值与类别变量不可重叠。")
    return selected


def dispatch(args):
    from ov_radiomics import reliability, study, survival

    selected = expand_selection(args)
    options = list(args.options)
    if options[:1] == ["--"]:
        options.pop(0)
    for key, names in selected.items():
        if names:
            options += ["--" + key, *names]
    if args.mode == "delta":
        return main(["delta", "--input", str(args.table), *options])
    if args.mode == "icc":
        return reliability.main(["--readers", str(args.table), str(args.reader), *options])
    module = study if args.mode == "study" else survival
    return module.main(["--input", str(args.table), *options])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    join = actions.add_parser("assemble")
    join.add_argument("--sheet")
    join.add_argument("--add", nargs=2, action="append", default=[], metavar=("TABLE", "KEY"))
    join.add_argument("--add-table", type=Path, action="append", default=[])
    join.add_argument("--add-key", action="append", default=[])
    join.set_defaults(run=assemble)
    change = actions.add_parser("delta")
    for name in ("patient", "time", "lesion", "modality", "region", "baseline", "followup"):
        change.add_argument("--" + name, required=True)
    change.add_argument("--zero", choices=("error", "missing"), default="error")
    change.add_argument("--features", nargs="+", required=True)
    change.set_defaults(run=delta)
    for sub in (join, change):
        sub.add_argument("--id", required=True)
        sub.add_argument("--input", type=Path, required=True)
    release = actions.add_parser("export")
    release.add_argument("--model", type=Path, required=True)
    release.set_defaults(run=export)
    for sub in (join, change, release):
        sub.add_argument("--output", type=Path, required=True)
    run = actions.add_parser("dispatch")
    run.add_argument("mode", choices=["icc", "study", "survival", "delta"])
    run.add_argument("--table", type=Path, required=True)
    run.add_argument("--reader", type=Path)
    run.add_argument("--features", required=True)
    run.add_argument("--categorical", default="[]")
    run.add_argument("--header", required=True)
    run.add_argument("options", nargs=argparse.REMAINDER)
    run.set_defaults(run=dispatch)
    args = parser.parse_args(argv)
    if args.command == "assemble":
        if len(args.add_table) != len(args.add_key):
            parser.error("Pair each --add-table with exactly one --add-key.")
        args.add.extend(zip(args.add_table, args.add_key))
    return args.run(args)


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    raise SystemExit(main())
