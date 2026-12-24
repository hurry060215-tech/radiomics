"""Patient-level binary study analysis with a local report and reusable Logistic equation."""

import argparse
import csv
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np
import pandas as pd

from ._native_common import string_value
from ._validation import unique_ids, verified_index


@dataclass(eq=False)
class StudyResult:
    """In-memory tables, row dispositions and the fitted Logistic equation."""

    summary: dict
    tables: dict[str, pd.DataFrame]
    model: dict
    exclusions: pd.DataFrame
    _demo: Optional[pd.DataFrame] = None

    def __repr__(self):
        return (
            f"StudyResult(train={self.summary['n_train']}, holdout={self.summary['n_holdout']}, "
            f"excluded={len(self.exclusions)}, selected={len(self.summary['selected'])})"
        )

    @property
    def predictions(self):
        """One prediction per patient, explicitly marked OOF or holdout."""
        return self.tables["predictions"]

    @property
    def metrics(self):
        """Descriptive cross-fitted and held-out model performance."""
        return self.tables["metrics"]

    def patient_scores(self, group="holdout", target_class=None):
        """Return paired positive-class scores for a single observed study stage."""
        if target_class is not None:
            raise ValueError("Binary studies use the declared positive class.")
        selected = verified_index(
            self.predictions.loc[self.predictions.stage == group], "patient_id"
        )
        if selected.outcome.nunique() != 2 or selected.outcome.isna().any():
            raise ValueError("Select holdout or oof with two observed classes.")
        return selected.outcome, selected[["Logistic", "RandomForest"]]

    def predict(self, data, *, patient=None):
        """Score new unlabeled rows using the final Logistic equation."""
        return predict_logistic(
            data, self.model, patient=patient or self.summary["options"]["patient"]
        )

    def save(self, output):
        """Write tables, figures and HTML without refitting or modifying the result."""
        _validate_equation(self.model)
        return _write(Path(output).resolve(), self)


def demo_cohort(seed=42):
    """Return synthetic patient-level data with missing values and a site shift."""
    rng = np.random.default_rng(seed)
    site = np.repeat(["A", "B", "C", "D"], [192, 40, 40, 40])
    n = len(site)
    age = rng.normal(55, 12, n).round()
    volume = rng.lognormal(2.6, 0.6, n)
    texture = rng.normal(0, 1, n) + (site == "D") * 0.55
    stage = rng.choice(["I", "II", "III"], size=n, p=[0.3, 0.4, 0.3])
    logit = (
        -0.5
        + 0.04 * (age - 55)
        + 0.75 * (np.log(volume) - 2.6)
        + 0.85 * texture
        + 0.55 * (stage == "II")
        + 0.95 * (stage == "III")
        - 0.7 * (site == "D")
    )
    outcome = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int).astype(str)
    data = pd.DataFrame(
        dict(
            patient_id=[f"S{i:04d}" for i in range(1, n + 1)],
            split=np.where(site == "A", "train", "val"),
            center=site,
            outcome=outcome,
            age=age,
            volume=volume,
            texture=texture,
            noise=rng.normal(size=n),
            texture_copy=texture,
            constant=1,
            stage=stage,
        )
    )
    data.loc[[15, 45, 102, 200], "age"] = np.nan
    data.loc[[29, 205], "stage"] = None
    data.loc[[11, 221], "outcome"] = None
    data.attrs["ov_radiomics_synthetic"] = True
    return data


def _read(data):
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
        frame.attrs.clear()
    else:
        with Path(data).open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            columns = next(reader, [])
            rows = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(columns):
                    raise ValueError(f"Unexpected CSV width on line {reader.line_num}.")
                rows.append(row)
            frame = pd.DataFrame(rows, columns=columns)
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Supply a nonempty patient table with unique column names.")
    if any(not isinstance(col, str) or not col.strip() for col in frame):
        raise ValueError("Every column must have a nonempty string name.")
    return frame.reset_index(drop=True)


def _labels(series):
    return series.map(lambda v: (string_value(v) or "").strip() or None)


def _numeric(series):
    if pd.api.types.is_complex_dtype(series):
        raise ValueError(f"Complex values in numeric predictor {series.name}.")
    try:
        values = pd.to_numeric(
            series.mask(
                series.astype("string").str.fullmatch(r"(?i)\s*(na|nan|n/a)?\s*", na=False)
            ),
            errors="raise",
        )
        if pd.api.types.is_complex_dtype(values):
            raise ValueError("Complex feature.")
        values = values.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Check numeric values or declare {series.name} categorical.") from error
    if np.isinf(values.to_numpy()).any():
        raise ValueError(f"Nonfinite values in numeric predictor {series.name}.")
    return values


def _names(value, role):
    if isinstance(value, str):
        raise ValueError(f"Specify {role} as a sequence of column names.")
    names = list(value) if value is not None else []
    if len(names) != len(set(names)) or any(not isinstance(k, str) or not k for k in names):
        raise ValueError(f"Specify unique column names for {role}.")
    return names


def _prepare(data, options):
    patient, split, outcome, center = (
        options[k] for k in ("patient", "split", "outcome", "center")
    )
    roles = [patient, split, outcome] + ([center] if center is not None else [])
    names = options["features"] + options["categorical"]
    if not names or set(names).intersection(roles) or len(set(roles)) != len(roles):
        raise ValueError(
            "Use distinct ID, outcome, split and center roles, separate from predictors."
        )
    if not set(options["adjust"]) <= set(names):
        raise ValueError("All --adjust covariates must be declared predictors.")
    missing = [c for c in roles + names if c not in data]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    frame = data[roles + names].copy()
    for col in roles + options["categorical"]:
        frame[col] = _labels(frame[col])
    unique_ids(frame, patient)
    for col in options["features"]:
        frame[col] = _numeric(frame[col])
    groups = set(frame[split].dropna())
    a, b = options["train_label"], options["validation_label"]
    if b is None and len(groups - {a}) == 1:
        candidate = next(iter(groups - {a}))
        if candidate.lower() in ("val", "test", "validation"):
            options["validation_label"] = b = candidate
    if not a or not b or a == b or groups != {a, b}:
        raise ValueError(
            "Expected train and one holdout group. Check --train-label and --validation-label."
        )
    reasons = pd.Series("", index=frame.index)
    for col, reason in [
        (outcome, "missing_outcome"),
        (split, "missing_split"),
        (center, "missing_center"),
    ]:
        if col is not None:
            reasons.loc[frame[col].isna()] += "|" + reason
    reasons.loc[frame[names].isna().all(axis=1)] += "|all_predictors_missing"
    excluded = reasons.ne("")
    exclusions = pd.DataFrame(
        dict(patient_id=frame.loc[excluded, patient], reason=reasons[excluded].str.lstrip("|"))
    )
    frame = frame.loc[~excluded].sort_values(patient).reset_index(drop=True)
    train = frame.loc[frame[split] == a]
    holdout = frame.loc[frame[split] == b]
    if holdout.empty:
        raise ValueError("No evaluable validation patients.")
    labels = set(train[outcome])
    if len(labels) != 2 or options["positive"] not in labels:
        raise ValueError("Expected two observed training classes including --positive.")
    if not set(holdout[outcome]).issubset(labels):
        raise ValueError("An outcome in the validation data is absent from training.")
    if train[outcome].value_counts().min() < options["folds"]:
        raise ValueError("Each training class needs at least as many patients as --folds.")
    options["classes"] = [next(iter(labels - {options["positive"]})), options["positive"]]
    return frame, train, holdout, exclusions


def _validate_equation(model):
    """Reject a truncated or inconsistent equation before mapping any patient rows."""
    try:
        if model["schema"] != "ov-radiomics.study.logistic.v1":
            raise ValueError("Expected a study Logistic equation.")
        classes = _names(model["classes"], "class labels")
        if len(classes) != 2 or not 0 <= model["threshold"] <= 1:
            raise ValueError("Invalid class order or decision threshold.")
        terms = model["terms"]
        if not terms or not isinstance(terms, list):
            raise ValueError("The Logistic equation has no terms.")
        _names([t["name"] for t in terms], "model terms")
        intercept = model["standardized_intercept"]
        for term in terms:
            source, level = term["source"], term["level"]
            coefficient, scale = term["coefficient"], term["scale"]
            values = [
                term["median"],
                term["center"],
                coefficient,
                scale,
                term["standardized_coefficient"],
            ]
            if not np.isfinite(values).all() or scale <= 0:
                raise ValueError(f"Invalid feature scale or coefficient for {source}.")
            if not np.isclose(
                coefficient * scale, term["standardized_coefficient"], rtol=1e-12, atol=1e-15
            ):
                raise ValueError(f"Inconsistent Logistic coefficient for {source}.")
            expected = source if level is None else f"{source}={level}"
            if expected != term["name"]:
                raise ValueError(f"Inconsistent model term for {source}.")
            if level is not None:
                levels = _names(term["levels"], "categorical levels")
                if (
                    level not in levels
                    or term["reference"] not in levels
                    or level == term["reference"]
                ):
                    raise ValueError(f"Invalid categorical contrast for {source}.")
            intercept -= coefficient * term["center"]
        if not np.isfinite(intercept) or not np.isclose(
            intercept, model["intercept"], rtol=1e-12, atol=1e-12
        ):
            raise ValueError("Inconsistent Logistic intercept.")
    except (TypeError, KeyError, OverflowError) as error:
        raise ValueError("Incomplete or invalid study Logistic equation.") from error


def predict_logistic(data, model, *, patient="patient_id"):
    """Apply a saved study Logistic equation to a DataFrame or UTF-8 CSV without outcomes."""
    from ._study_model import explain

    if not isinstance(model, dict):
        model = json.loads(Path(model).read_text(encoding="utf-8"))
    _validate_equation(model)
    frame = _read(data)
    if patient not in frame:
        raise ValueError(f"Missing patient column {patient}.")
    frame[patient] = _labels(frame[patient])
    unique_ids(frame, patient)
    for term in model["terms"]:
        name = term["source"]
        if name not in frame or name == patient:
            raise ValueError(f"Missing or invalid required predictor: {name}")
        frame[name] = _numeric(frame[name]) if term["level"] is None else _labels(frame[name])
    p, _, novel = explain(model, frame)
    return pd.DataFrame(
        dict(
            patient_id=frame[patient],
            probability=p,
            prediction=np.asarray(model["classes"])[(p >= model["threshold"]).astype(int)],
            novel_category=novel,
        )
    )


def _analyze(data, options):
    from ._study_evaluation import MODELS, evaluate_comparison
    from ._study_model import explain, fit_comparison
    from ._study_stats import compare_groups, nomogram_points, odds_ratios

    frame, train, holdout, exclusions = _prepare(data, options)
    positive = frame[options["outcome"]].eq(options["positive"]).astype(int)
    y = positive.loc[train.index].to_numpy()
    predictions, audit, model = fit_comparison(
        train, holdout, y, options["features"], options["categorical"], options
    )
    predictions.insert(0, "patient_id", frame[options["patient"]])
    predictions.insert(1, "outcome", positive)
    if options["center"] is not None:
        predictions.insert(2, "center", frame[options["center"]])
    scores, shap, novel = explain(model, holdout)
    if not np.allclose(scores, predictions.loc[holdout.index, "Logistic"], atol=1e-12, rtol=1e-10):
        raise ArithmeticError("Saved Logistic equation does not reproduce holdout probabilities.")
    # Apply the archived equation at the threshold too, including exact ties.
    predictions.loc[holdout.index, "Logistic"] = scores
    for name in MODELS:
        high = predictions[name].ge(options["threshold"]).to_numpy(dtype=int)
        predictions["prediction::" + name] = np.asarray(options["classes"])[high]
    shap.columns = ["shap::" + col for col in shap.columns]
    shap.insert(0, "patient_id", holdout[options["patient"]])
    shap.insert(1, "base_logit", model["standardized_intercept"])
    shap.insert(2, "novel_category", novel)
    selected = list(dict.fromkeys(term["source"] for term in model["terms"]))
    odds_terms = options["adjust"] or selected
    assignment = frame.index.isin(holdout.index)
    tables = dict(
        predictions=predictions,
        selection=audit,
        shap=shap,
        folds=predictions.loc[train.index, ["patient_id", "fold"]].astype({"fold": int}),
        table1=compare_groups(frame, assignment, ("train", "holdout"), options),
        univariate=compare_groups(train, y, ("negative", "positive"), options),
        odds_ratios=odds_ratios(
            train.set_index(options["patient"]), y, odds_terms, options["categorical"]
        ),
        coefficients=pd.DataFrame(model["terms"]).drop(columns=["levels"], errors="ignore"),
        nomogram=nomogram_points(model),
        **evaluate_comparison(predictions, options["threshold"]),
    )
    tables["coefficients"].insert(0, "key", [f"F{i + 1:02d}" for i in range(len(model["terms"]))])
    summary = dict(
        n_input=len(data),
        n_included=len(frame),
        n_excluded=len(exclusions),
        n_train=len(train),
        n_holdout=len(holdout),
        n_holdout_novel_category=int(novel.sum()),
        n_train_positive=int(y.sum()),
        n_holdout_positive=int(positive.loc[holdout.index].sum()),
        options=options,
        selected=[term["name"] for term in model["terms"]],
        odds_terms=odds_terms,
        odds_scope="prespecified" if options["adjust"] else "exploratory",
        odds_status=tables["odds_ratios"].status.iloc[0],
    )
    return StudyResult(summary, tables, model, exclusions, data if options["demo"] else None)


def _write(output, result):
    from ._study_report import write_report

    summary, tables, model = result.summary, result.tables, result.model
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose a new or empty report directory: {output}")
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        if any(entry != stage for entry in output.iterdir()):
            raise FileExistsError(f"Another study is writing to {output}.")
        (stage / "tables").mkdir()
        (stage / "figures").mkdir()
        if result._demo is not None:
            result._demo.to_csv(stage / "demo.csv", index=False)
        for name, payload in (("summary", summary), ("model", model)):
            (stage / f"{name}.json").write_text(
                json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
            )
        result.exclusions.to_csv(stage / "exclusions.csv", index=False)
        write_report(stage, summary, tables, model)
        for name, table in tables.items():
            table.to_csv(stage / "tables" / f"{name}.csv", index=False)
        # Publish the HTML entry point only after all local dependencies are complete.
        with ExitStack() as rollback:
            for path in sorted(stage.iterdir(), key=lambda p: p.name == "index.html"):
                destination = path.rename(output / path.name)
                rollback.callback(destination.rename, path)
            rollback.pop_all()
    return summary


def analyze_study(
    data,
    *,
    patient="patient_id",
    outcome="outcome",
    split="split",
    features=(),
    categorical=(),
    center=None,
    positive="1",
    train_label="train",
    validation_label=None,
    method="mrmr",
    top_k=8,
    threshold=0.5,
    folds=5,
    seed=42,
    variance=0.0,
    correlation=0.9,
    alpha=0.01,
    adjust=(),
    demo=False,
) -> StudyResult:
    """Fit and evaluate a binary patient study entirely in memory.

    Supply a DataFrame or UTF-8 CSV path, one patient per row and a predefined
    holdout group. Use data=None and demo=True to run the simulated cohort.
    The optional adjust list defines original variables for complete-case Logit.
    """
    for name, value, lower in (("folds", folds, 2), ("top_k", top_k, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f"{name} must be an integer of at least {lower}.")
    if seed >= 2**32 or method not in ("mrmr", "lasso", "rfe", "filter"):
        raise ValueError("Use a uint32 seed and mrmr, lasso, rfe or filter.")
    if not (
        0 <= threshold <= 1
        and 0 <= correlation <= 1
        and 0 <= variance < np.inf
        and 0 < alpha < np.inf
    ):
        raise ValueError("Check threshold, correlation, variance and alpha ranges.")
    if demo:
        if data is not None:
            raise ValueError("Use demo=True only without a supplied patient table.")
        data = demo_cohort(seed)
        features = ["age", "volume", "texture", "noise", "texture_copy", "constant"]
        categorical, center = ["stage"], "center"
    if data is None:
        raise ValueError("Supply patient data or set demo=True.")
    features = _names(features, "features")
    categorical = _names(categorical, "categorical")
    options = dict(
        demo=demo,
        synthetic=demo
        or (isinstance(data, pd.DataFrame) and data.attrs.get("ov_radiomics_synthetic") is True),
        patient=patient,
        outcome=outcome,
        split=split,
        center=center,
        features=[c for c in features if c not in categorical],
        categorical=categorical,
        adjust=_names(adjust, "adjust"),
        positive=string_value(positive),
        train_label=string_value(train_label),
        validation_label=string_value(validation_label),
        method=method,
        folds=int(folds),
        seed=int(seed),
        top_k=int(top_k),
        threshold=float(threshold),
        correlation=float(correlation),
        variance=float(variance),
        alpha=float(alpha),
    )
    return _analyze(_read(data), options)


def run_study(data, output, **options):
    """Run analyze_study, save its report and return the JSON-compatible summary."""
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty report directory: {output}")
    return analyze_study(data, **options).save(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Patient-level binary study and report")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, metavar="CSV")
    source.add_argument("--demo", action="store_true", help="Use labeled simulated patients")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--patient", default="patient_id")
    parser.add_argument("--outcome", default="outcome")
    parser.add_argument("--positive", default="1")
    parser.add_argument("--split", default="split")
    parser.add_argument("--train-label", default="train")
    parser.add_argument("--validation-label")
    parser.add_argument("--center")
    parser.add_argument("--features", nargs="+", help="Numeric predictors")
    parser.add_argument("--categorical", nargs="+", help="Categorical predictors")
    parser.add_argument("--adjust", nargs="+", help="Prespecified complete-case Logit variables")
    parser.add_argument("--method", choices=["mrmr", "lasso", "rfe", "filter"], default="mrmr")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variance", type=float, default=0.0)
    parser.add_argument("--correlation", type=float, default=0.9)
    parser.add_argument("--alpha", type=float, default=0.01, help="L1 Logistic penalty")
    options = vars(parser.parse_args(argv))
    data = options.pop("input")
    try:
        summary = run_study(data, **options)
    except (ValueError, OSError, ImportError, csv.Error) as error:
        parser.error(str(error))
    print(f"Study complete: {summary['n_included']} patients. Open index.html.")


if __name__ == "__main__":
    main()
