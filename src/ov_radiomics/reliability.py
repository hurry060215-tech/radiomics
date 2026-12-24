"""Feature stability across paired readers, using the native balanced ICC model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ._validation import verified_index
from .clinical import icc

KINDS = ("ICC(2,1)", "ICC(3,1)")


def feature_icc(readers, *, kind, confidence=0.95, threshold=0.75, criterion="estimate"):
    """Compare reader DataFrames indexed by subject, aligning by exact keys.

    Supply only intended numeric feature columns. Features with incomplete ratings
    remain in the output with a diagnostic. Identical sets are repeat controls.
    """
    if kind not in KINDS or criterion not in ("estimate", "ci_low"):
        raise ValueError("Choose ICC(2,1) or ICC(3,1), and estimate or ci_low.")
    if not (0 < confidence < 1 and -1 <= threshold <= 1):
        raise ValueError("Invalid confidence or ICC threshold.")
    frames = list(readers)
    if len(frames) < 2:
        raise ValueError("At least two readers are required.")
    keys, names = frames[0].index, frames[0].columns
    if len(keys) < 2 or not len(names):
        raise ValueError("At least two subjects and one feature are required.")
    aligned = []
    for frame in frames:
        if (
            frame.index.has_duplicates
            or frame.index.hasnans
            or any(not str(key).strip() for key in frame.index)
            or frame.columns.has_duplicates
            or set(frame.columns) != set(names)
            or set(frame.index) != set(keys)
        ):
            raise ValueError("Reader tables need unique, identical subject and feature keys.")
        aligned.append(frame.loc[keys, names].apply(pd.to_numeric, errors="raise"))
    repeat = any(
        np.array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
        for i, a in enumerate(aligned)
        for b in aligned[:i]
    )
    records = []
    for feature in names:
        ratings = np.column_stack([frame[feature].to_numpy(dtype=float) for frame in aligned])
        row = dict(
            feature=feature,
            n_cases=len(keys),
            n_readers=len(aligned),
            kind=kind,
            confidence=confidence,
            estimate=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
            repeat_control=repeat,
        )
        if not np.isfinite(ratings).all():
            row["diagnostics"] = "nonfinite_rating_in_complete_pair_matrix"
        else:
            result = icc(ratings, kind=kind, confidence=confidence)
            row["estimate"] = float(result["estimate"])
            row["ci_low"], row["ci_high"] = map(float, result["confidence_interval"])
            row["diagnostics"] = ";".join(d["code"] for d in result["diagnostics"])
        row["selected"] = not repeat and bool(row[criterion] >= threshold)
        records.append(row)
    return pd.DataFrame(records)


def _reader(path, key, features):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)) or not all(c.strip() for c in header):
        raise ValueError("Each CSV needs unique non-empty column names.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if key not in frame or key in features or not set(features).issubset(frame):
        raise ValueError("Specify an ID and matching feature columns in both reader tables.")
    return verified_index(frame, key)[features].replace("", np.nan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readers", type=Path, nargs="+", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--criterion", choices=("estimate", "ci_low"), default="estimate")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    frames = [_reader(p, args.id, args.features) for p in args.readers]
    results = feature_icc(
        frames,
        kind=args.kind,
        confidence=args.confidence,
        threshold=args.threshold,
        criterion=args.criterion,
    )
    selected = results.loc[results.selected, "feature"].tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    results.to_csv(args.output / "icc-features.csv", index=False)
    frames[0][selected].to_csv(args.output / "stable-features.csv")
    summary = dict(
        n_pairs=len(frames[0]),
        readers=len(frames),
        kind=args.kind,
        confidence=args.confidence,
        threshold=args.threshold,
        criterion=args.criterion,
        repeat_control=bool(results.repeat_control.iloc[0]),
        selected=selected,
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(selected)}/{len(results)} selected. Repeat control: {summary['repeat_control']}")


if __name__ == "__main__":
    main()
