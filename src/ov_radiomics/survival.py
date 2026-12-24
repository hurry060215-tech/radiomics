"""Train a patient-level Cox model and evaluate right-censored follow-up by split."""

import argparse
import csv
import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Optional, Union

import numpy as np
import pandas as pd

from ._survival_comparison import (
    MODELS,
    SurvivalComparison,
    SurvivalModels,
    compare_survival,
    load_survival_models,
)
from ._survival_diagnostics import (
    ProportionalHazards,
    aalen_johansen,
    integrated_brier_score,
    schoenfeld,
    survival_calibration,
    survival_dca,
    univariate_cox,
    uno_c_index,
)
from ._survival_path import PenalizedCoxModel, fit_penalized_cox
from ._survival_stats import (
    CoxModel,
    concordance_index,
    fit_cox,
    kaplan_meier,
    logrank,
    time_dependent_roc,
)
from ._survival_trees import SurvivalTreeModel, fit_survival_tree

__all__ = [
    "CoxModel",
    "PenalizedCoxModel",
    "ProportionalHazards",
    "SurvivalComparison",
    "SurvivalModels",
    "SurvivalTreeModel",
    "aalen_johansen",
    "compare_survival",
    "fit_penalized_cox",
    "fit_survival_tree",
    "integrated_brier_score",
    "load_survival_models",
    "schoenfeld",
    "survival_calibration",
    "survival_dca",
    "univariate_cox",
    "uno_c_index",
    "SurvivalResult",
    "analyze_survival",
    "concordance_index",
    "demo_cohort",
    "fit_cox",
    "kaplan_meier",
    "logrank",
    "run_study",
    "time_dependent_roc",
]


@dataclass
class SurvivalResult:
    """A training fit and aligned patient, outcome and evaluation tables."""

    model: CoxModel
    summary: dict[str, Any]
    predictions: pd.DataFrame
    exclusions: pd.DataFrame
    km: pd.DataFrame
    roc: pd.DataFrame
    _demo_csv: Optional[bytes] = field(default=None, repr=False)

    def predict(
        self, data: pd.DataFrame, horizons: Optional[Iterable[float]] = None
    ) -> pd.DataFrame:
        """Score unlabeled covariates at the study horizons or new prespecified times."""
        return self.model.predict(data, self.summary["horizons"] if horizons is None else horizons)

    def save(self, output: Union[str, Path]) -> dict[str, Any]:
        """Write the fitted study's results without refitting. Return its summary."""
        return _write(self, _destination(output))


def demo_cohort() -> pd.DataFrame:
    """Generate two fixed, synthetic patient groups with right-censored follow-up."""
    rng = np.random.default_rng(20261214)
    n = 240
    age = rng.integers(38, 83, size=n)
    score = rng.normal(size=n)
    event_time = rng.exponential(42 * np.exp(-0.035 * (age - 60) - 0.6 * score))
    censoring = rng.uniform(7, 66, size=n)
    data = pd.DataFrame(
        dict(
            patient_id=[f"SIM-{i:03d}" for i in range(n)],
            split=["train"] * 160 + ["val"] * 80,
            age=age,
            score=score,
            duration=np.ceil(np.minimum(event_time, censoring)),
            event=(event_time <= censoring).astype(int),
        )
    )
    data.attrs["ov_radiomics_synthetic"] = True
    return data


def _labels(series):
    return series.astype("string").fillna("").str.strip().astype(str)


def _prepare(data, features, columns, train_label, validation_label):
    names = [columns[key] for key in ("id", "time", "event", "split")]
    if columns["group"] is not None:
        names.append(columns["group"])
    names.extend(features)
    if not features or not all(isinstance(c, str) and c.strip() for c in names):
        raise ValueError("Provide named columns including one or more numeric features.")
    if len(set(names)) != len(names) or data.columns.duplicated().any():
        raise ValueError("Use distinct columns for ID, time, event, split, group and features.")
    missing = set(names) - set(data)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    frame = data.loc[:, names].reset_index(drop=True).copy()
    id_col, split = columns["id"], columns["split"]
    ids = _labels(frame[id_col])
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Require unique nonempty patient IDs across all splits.")
    frame[id_col] = ids
    splits = _labels(frame[split])
    train_label = str(train_label).strip()
    remaining = set(splits) - {train_label}
    if validation_label is None:
        if len(remaining) != 1 or not remaining <= {"val", "test", "validation"}:
            raise ValueError(
                "Use one validation label (val, validation, test or --validation-label)."
            )
        validation_label = remaining.pop()
    validation_label = str(validation_label).strip()
    if (
        not train_label
        or not validation_label
        or train_label == validation_label
        or set(splits) != {train_label, validation_label}
    ):
        raise ValueError("Need exactly the specified training and validation splits.")
    frame[split] = splits
    reasons: list[list[str]] = [[] for _ in range(len(frame))]
    numeric = [columns["time"], columns["event"], *features]
    for name in numeric:
        series = frame[name]
        blank = series.isna() | series.astype(str).str.strip().eq("")
        try:
            values = pd.to_numeric(series.mask(blank), errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column {name} must be numeric where supplied.") from exc
        if not np.isfinite(values[~blank]).all():
            raise ValueError(f"Column {name} must be finite where supplied.")
        frame[name] = values
        for i in np.flatnonzero(blank):
            reasons[i].append(name)
    if (frame[columns["time"]] < 0).any():
        raise ValueError("Follow-up time must be nonnegative.")
    if not frame[columns["event"]].dropna().isin([0, 1]).all():
        raise ValueError("Use event=1 for observed events and 0 for right censoring.")
    group = columns["group"]
    if group is not None:
        groups = _labels(frame[group])
        if groups[groups != ""].nunique() > 2:
            raise ValueError("Specify at most two prespecified groups for the log-rank test.")
        frame[group] = groups
        for i in np.flatnonzero(groups.eq("")):
            reasons[i].append(group)
    flow = pd.DataFrame(
        dict(
            patient_id=ids,
            split=splits,
            reason=["missing: " + ", ".join(row) if row else "" for row in reasons],
        )
    )
    included = flow.reason.eq("")
    if set(splits[included]) != {train_label, validation_label}:
        raise ValueError("Need complete cases in both training and validation splits.")
    return frame.loc[included], flow.loc[~included], train_label, validation_label


def _evaluate(predictions, horizons, train_label, validation_label, backend):
    metrics, km_tables, curves = {}, [], []
    train = predictions[predictions.split == train_label]
    for role, label in (("training", train_label), ("validation", validation_label)):
        rows = predictions[predictions.split == label]
        metric = dict(
            label=label,
            n=len(rows),
            events=int(rows.event.sum()),
            censored=int((rows.event == 0).sum()),
            concordance=concordance_index(
                rows.duration, rows.event, rows.risk_score, backend=backend
            ),
            logrank=logrank(rows.duration, rows.event, rows.km_group, backend=backend),
            roc=[],
            groups={},
        )
        for name, part in rows.groupby("km_group", sort=True):
            table = kaplan_meier(part.duration, part.event, backend=backend)
            km_tables.append(table.assign(split=label, group=name))
            median = table.loc[table.survival <= 0.5, "time"]
            metric["groups"][name] = dict(
                n=len(part),
                events=int(part.event.sum()),
                median_time=None if median.empty else float(median.iloc[0]),
            )
        for horizon in horizons:
            info, curve = time_dependent_roc(
                train.duration,
                train.event,
                rows.duration,
                rows.event,
                rows.risk_score,
                horizon,
                backend=backend,
            )
            metric["roc"].append(info)
            if not curve.empty:
                curves.append(curve.assign(split=label, horizon=horizon))
        metrics[role] = metric
    roc = (
        pd.concat(curves, ignore_index=True)
        if curves
        else pd.DataFrame(columns=["threshold", "fpr", "tpr", "split", "horizon"])
    )
    return metrics, pd.concat(km_tables, ignore_index=True), roc


def analyze_survival(
    data: pd.DataFrame,
    features: Iterable[str],
    *,
    id_col: str = "patient_id",
    time: str = "duration",
    event: str = "event",
    split: str = "split",
    group: Optional[str] = None,
    train_label: str = "train",
    validation_label: Optional[str] = None,
    horizons: Iterable[float] = (12, 24, 36),
    endpoint: str = "OS",
    unit: str = "months",
    backend: str = "rust",
) -> SurvivalResult:
    """Fit once on training rows and report apparent and validation results separately.

    Supply one row per patient. Time is nonnegative, event is 1 for the event of
    interest and 0 for right censoring. Missing outcomes or selected covariates
    are reported in exclusions. All numeric predictors must be prespecified.
    """
    if features is None or isinstance(features, str):
        raise ValueError("Supply a sequence of feature names, not a single string.")
    features = list(features)
    horizons = sorted(float(value) for value in horizons)
    if (
        not horizons
        or len(set(horizons)) != len(horizons)
        or not all(np.isfinite(t) and t > 0 for t in horizons)
    ):
        raise ValueError("Specify distinct, positive, finite horizons.")
    if not endpoint.strip() or not unit.strip():
        raise ValueError("Specify the endpoint and unit of follow-up.")
    columns = dict(id=id_col, time=time, event=event, split=split, group=group)
    frame, exclusions, train_label, validation_label = _prepare(
        data, features, columns, train_label, validation_label
    )
    train = frame[frame[split] == train_label]
    model = fit_cox(train[features], train[time], train[event], backend=backend)
    predictions = frame[[id_col, split, time, event]].copy()
    predictions.columns = ["patient_id", "split", "duration", "event"]
    predictions["event"] = predictions.event.astype(int)
    predictions = predictions.join(model.predict(frame[features], horizons))
    predictions["km_group"] = frame[group] if group else predictions.risk_group
    metrics, km, roc = _evaluate(
        predictions, horizons, train_label, validation_label, model.backend
    )
    summary = dict(
        n_input=len(data),
        input_source="dataframe",
        input_sha256=None,
        synthetic=data.attrs.get("ov_radiomics_synthetic") is True,
        backend=model.backend,
        n_included=len(frame),
        n_excluded=len(exclusions),
        endpoint=endpoint,
        unit=unit,
        columns=columns,
        features=features,
        horizons=horizons,
        event_code=1,
        censor_code=0,
        ties="breslow",
        ipcw_event="G(T-)",
        ipcw_control="G(horizon)",
        risk_ties="exact",
        risk_cutoff=model.risk_cutoff,
        km_grouping="prespecified" if group else "training_median",
        max_training_followup=model.max_followup,
        **metrics,
    )
    return SurvivalResult(model, summary, predictions, exclusions, km, roc)


def _read_cohort(content):
    text = content.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, [])
    if not header or len(set(header)) != len(header) or not all(c.strip() for c in header):
        raise ValueError("Expected a CSV header with unique nonempty column names.")
    rows = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError(f"Wrong number of fields near CSV line {reader.line_num}.")
        rows.append(row)
    return pd.DataFrame(rows, columns=header)


def _destination(output):
    destination = Path(output).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError("Choose a new or empty output directory.")
    return destination


def run_study(input_path, output, features=None, **kwargs):
    """Run a UTF-8 CSV study. Passing None as input selects the labeled synthetic demo."""
    destination = _destination(output)
    demo = input_path is None
    if demo:
        content = demo_cohort().to_csv(index=False).encode("utf-8")
        if features is None:
            features = ["age", "score"]
    else:
        content = Path(input_path).read_bytes()
        if features is None:
            raise ValueError("Specify at least one numeric predictor with --features.")
    result = analyze_survival(_read_cohort(content), features, **kwargs)
    result.summary.update(
        synthetic=demo,
        input_source="synthetic_demo" if demo else "csv",
        input_sha256=hashlib.sha256(content).hexdigest(),
    )
    if demo:
        result._demo_csv = content
    _write(result, destination)
    return result


def _write(result, destination):
    from ._survival_report import write_report

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        stage = Path(folder) / "report"
        stage.mkdir()
        if result._demo_csv is not None:
            (stage / "synthetic.csv").write_bytes(result._demo_csv)
        for name, table in (
            ("predictions", result.predictions),
            ("exclusions", result.exclusions),
            ("hazard_ratios", result.model.effects),
            ("baseline_hazard", result.model.baseline),
            ("kaplan_meier", result.km),
            ("roc", result.roc),
        ):
            table.to_csv(stage / f"{name}.csv", index=False)
        (stage / "cox_model.json").write_text(
            json.dumps(result.model.to_dict(), ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        (stage / "summary.json").write_text(
            json.dumps(result.summary, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        write_report(result, stage)
        if destination.is_dir():
            destination.rmdir()
        stage.rename(destination)
    return result.summary


def _compare_cli(
    source, output, *, models, imaging=None, clinical=None, features, backend, **options
):
    if backend == "python":
        raise ValueError("Survival comparisons use Rust. Select --backend rust or auto.")
    if bool(imaging) != bool(clinical) or (features and imaging):
        raise ValueError("Use --features or both --imaging and --clinical.")
    if imaging:
        groups = {"imaging": imaging, "clinical": clinical, "combined": imaging + clinical}
    elif features:
        groups = {"study": features}
    elif source is None:
        groups = {"imaging": ["score"], "clinical": ["age"], "combined": ["score", "age"]}
    else:
        raise ValueError("Specify --features or --imaging and --clinical.")
    demo = demo_cohort() if source is None else None
    result = compare_survival(demo if source is None else source, groups, models=models, **options)
    if demo is not None:
        result._demo = demo.to_csv(index=False).encode("utf-8")
        result.summary.update(
            input_source="synthetic_demo", input_sha256=hashlib.sha256(result._demo).hexdigest()
        )
    result.save(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Patient-level UTF-8 CSV")
    source.add_argument("--demo", action="store_true", help="Use a synthetic example")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id", dest="id_col", default="patient_id")
    parser.add_argument("--time", default="duration")
    parser.add_argument("--event", default="event")
    parser.add_argument("--split", default="split")
    parser.add_argument("--train-label", default="train")
    parser.add_argument("--validation-label")
    parser.add_argument("--group", help="Optional two-group column for KM and log-rank")
    parser.add_argument("--features", nargs="+", help="Prespecified numeric Cox predictors")
    parser.add_argument("--endpoint", default="OS")
    parser.add_argument("--backend", choices=("auto", "rust", "python"), default="rust")
    parser.add_argument("--unit", default="months")
    parser.add_argument("--horizons", nargs="+", type=float, default=[12, 24, 36])
    extra = parser.add_argument_group("Model comparison with a shared validation cohort")
    extra.add_argument(
        "--models", nargs="+", choices=MODELS, help="Enable survival model comparison"
    )
    extra.add_argument("--imaging", nargs="+")
    extra.add_argument("--clinical", nargs="+")
    extra.add_argument("--folds", type=int)
    extra.add_argument("--seed", type=int)
    extra.add_argument("--screen-k", type=int)
    extra.add_argument("--l1-ratio", type=float)
    extra.add_argument("--selection", choices=["min", "one_se"])
    extra.add_argument("--cv-loss", choices=["grouped", "heldout"])
    extra.add_argument("--alphas", type=float, nargs="+")
    extra.add_argument("--fractions", type=float, nargs="+")
    extra.add_argument("--tau", type=float)
    extra.add_argument("--bins", type=int)
    extra.add_argument("--trees", type=int)
    extra.add_argument("--max-depth", type=int)
    extra.add_argument("--min-samples-leaf", type=int)
    args = vars(parser.parse_args(argv))
    source = args.pop("input")
    args.pop("demo")
    comparison = {action.dest: args.pop(action.dest) for action in extra._group_actions}
    comparison = {k: v for k, v in comparison.items() if v is not None}
    try:
        if "models" in comparison:
            result = _compare_cli(source, **args, **comparison)
        elif comparison:
            parser.error("Comparison options require --models.")
        else:
            result = run_study(source, **args)
    except (ValueError, OSError, csv.Error, ImportError) as exc:
        parser.error(str(exc))
    print(f"Included {result.summary['n_included']} of {result.summary['n_input']} patients.")
    print("Report:", args["output"] / "index.html")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
