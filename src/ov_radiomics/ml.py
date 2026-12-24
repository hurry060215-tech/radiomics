"""Patient-grouped model comparison and selection with an independent holdout."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._ml_estimators import (
    FittedModel,
    _InputTable,
    choose_backend,
    models,
    registry,
    selected_sources,
    train_one,
)
from ._ml_planning import (
    identifiers,
    inner_parts,
    partitions,
    prepare,
    seed_for,
    smaller_training,
    transform_partition,
)
from ._ml_scores import (
    METRICS,
    classification_view,
    objective,
    patient_predictions,
    pooled_oof,
    summarize,
)
from ._ml_search import Resources, candidates, search
from ._native_common import clean_json, measurement_protocol, string_value
from .split import SplitPlan
from .study import _labels, _names, _read

__all__ = ["compare", "models", "load", "Comparison", "FittedModel", "compare_ovr"]


_Plan = Union[SplitPlan, dict[str, Any]]
_Rows = list[dict[str, object]]


@dataclass
class Comparison:
    """Final estimators, their training and validation evidence, and reproducible settings."""

    config: dict[str, Any]
    models: dict[str, FittedModel]
    best_model: str
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    oof_predictions: pd.DataFrame
    cv_results: pd.DataFrame
    folds: pd.DataFrame
    inner_folds: pd.DataFrame
    selection_stability: pd.DataFrame
    selection: pd.DataFrame
    tuning: pd.DataFrame
    resources: pd.DataFrame
    learning_curve: pd.DataFrame
    ovr: pd.DataFrame
    exclusions: pd.DataFrame
    category_audit: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        return {k: v for k, v in vars(self).items() if isinstance(v, pd.DataFrame)}

    @property
    def classes(self) -> list[str]:
        return self.config["classes"].copy()

    @property
    def task(self) -> str:
        return self.config["task"]

    @property
    def summary(self) -> dict[str, Any]:
        train = self.oof_predictions.patient_id.nunique()
        holdout = self.predictions.patient_id.nunique()
        unobserved = self.predictions.loc[self.predictions.y_true.isna(), "patient_id"].nunique()
        return dict(
            task=self.task,
            classes=self.classes,
            threshold=self.config["threshold"] if self.classes else None,
            best_model=self.best_model,
            n_train=train,
            n_holdout=holdout,
            n_holdout_missing=unobserved,
            n_input=train + holdout + len(self.exclusions),
            n_included=train + holdout,
            n_excluded=len(self.exclusions),
            metric=METRICS[self.task],
            backends=self.config["backends"],
            best_params=self.config["best_params"],
        )

    @property
    def pooled_oof(self) -> pd.DataFrame:
        return pooled_oof(self.oof_predictions, self.config)

    def predict(self, data: _InputTable, model: Optional[str] = None) -> pd.DataFrame:
        """Predict unlabeled observations and return an aligned row per patient."""
        pipeline = self.models[model or self.best_model]
        frame = _read(data)
        identifiers(frame, self.config)
        protocol = measurement_protocol(data)
        if protocol is not None:
            frame.attrs["input_protocol"] = protocol
        scores = pipeline.predict(frame)
        results = patient_predictions(
            frame[self.config["patient"]], scores, self.config, pipeline.name
        )
        results.attrs["input_protocol_report"] = pipeline.check_input_protocol(protocol)
        return results

    def patient_scores(
        self, group: Optional[str] = None, target_class: object = None
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Return aligned, paired patient scores for a chosen class and validation group."""
        return self._view(group, target_class)

    def _view(self, group: Optional[str], target_class: object) -> tuple[pd.Series, pd.DataFrame]:
        if group == "oof" or (group is None and self.predictions.empty):
            rows = self.pooled_oof
        else:
            if group is None:
                if self.predictions.group.nunique() != 1:
                    raise ValueError("Select a single validation group for plotting.")
                group = self.predictions.group.iloc[0]
            rows = self.predictions.loc[self.predictions.group == group]
        truth, scores = classification_view(rows, self.config, target_class)
        if truth.nunique() != 2:
            raise ValueError("A binary curve requires both observed classes in this group.")
        return truth, scores

    def plot_roc(self, group=None, target_class=None, **kwargs):
        from .plotting import plot_roc

        return plot_roc(*self._view(group, target_class), **kwargs)

    def plot_calibration(self, group=None, target_class=None, **kwargs):
        from .plotting import plot_calibration

        return plot_calibration(*self._view(group, target_class), **kwargs)

    def plot_dca(self, group=None, target_class=None, **kwargs):
        from .metrics import decision_curve
        from .plotting import plot_dca

        curve = decision_curve(*self._view(group, target_class), backend="rust")
        return plot_dca(curve, **kwargs)

    def plot_learning_curve(self, ax=None):
        from ._ml_report import learning_curve

        return learning_curve(self, ax)

    def save(self, directory: Union[str, PathLike[str]]) -> dict[str, Any]:
        """Save per-model parameters, predictive objects, tables, plots and a local report."""
        from ._ml_report import save

        return save(self, Path(directory))


def load(directory: Union[str, PathLike[str]], *, trusted: bool = False) -> Comparison:
    """Load a comparison. Only opt in to Joblib loading for a trusted local directory."""
    from ._ml_report import load_comparison

    return load_comparison(Path(directory), trusted)


def _settings(data, options):
    names = _names(options["models"], "models")
    task = options["task"]
    supported = registry(task)
    if not names or not set(names) <= set(supported):
        raise ValueError(f"Choose {task} models from {list(supported)}.")
    features = _names(options["features"], "features")
    categories = _names(options["categorical"], "categorical")
    if not features or not set(categories) <= set(features):
        raise ValueError("Provide features including all categorical predictors.")
    if options["cv_unknown"] not in ("mode", "error"):
        raise ValueError("Choose cv_unknown='mode' or 'error'.")
    if options["class_weight"] not in (None, "balanced") or not isinstance(options["smote"], bool):
        raise ValueError("Use class_weight='balanced' or None and a Boolean smote setting.")
    if options["smote"] and (categories or options["class_weight"] is not None):
        raise ValueError("Plain SMOTE requires numeric predictors without class weighting.")
    if task == "regression" and (options["smote"] or options["class_weight"] is not None):
        raise ValueError("SMOTE and class weights require classification.")
    if options["selection"] not in (None, "filter", "mrmr", "rfe", "lasso"):
        raise ValueError("Choose filter, mrmr, rfe, lasso or None for selection.")
    if options["tuning"] not in (None, "grid", "random", "bayesian", "optuna"):
        raise ValueError("Choose grid, random, bayesian or optuna for tuning.")
    for key, low in (
        ("cv", 2),
        ("inner_cv", 2),
        ("repeats", 1),
        ("n_trials", 1),
        ("seed", 0),
        ("top_k", 1),
    ):
        value = options[key]
        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < low
        ):
            raise ValueError(f"{key} must be an integer of at least {low}.")
    if (
        options["seed"] + options["repeats"] > 2**32
        or not 0 <= options["threshold"] <= 1
        or not 0 <= options["variance"] < np.inf
        or not 0 < options["alpha"] < np.inf
        or options["correlation"] is not None
        and not 0 <= options["correlation"] <= 1
    ):
        raise ValueError("Invalid seed, threshold, variance, alpha or correlation.")
    backends = options["backend"]
    if not isinstance(backends, dict):
        backends = {name: backends for name in names}
    for mapping in (backends, options["param_grid"] or {}, options["model_params"] or {}):
        if not isinstance(mapping, dict) or not set(mapping) <= set(names):
            raise ValueError("Model configurations must be keyed by requested model names.")
    backend = {
        name: choose_backend(name, backends.get(name, "auto"), options["class_weight"])
        for name in names
    }
    labels = options["classes"]
    if labels is not None:
        if isinstance(labels, str):
            raise ValueError("Declare an ordered sequence of class labels.")
        labels = [string_value(v) for v in labels]
        if task == "regression" or not all(labels) or len(labels) != len(set(labels)):
            raise ValueError("Supply distinct, complete labels for classification only.")
    sizes = sorted(set(float(x) for x in options["learning_sizes"]))
    if any(not 0 < x <= 1 for x in sizes):
        raise ValueError("Learning fractions must be in (0, 1].")
    config = {
        k: v
        for k, v in options.items()
        if k not in ("data", "backend", "split_plan", "model_params", "param_grid")
    }
    config.update(
        models=names,
        features=features,
        categorical=categories,
        classes=labels,
        sample=options["sample"] or options["patient"],
        backends=backend,
        positive=string_value(options["positive"]),
        train_label=string_value(options["train_label"]),
        validation_label=string_value(options["validation_label"]),
        learning_sizes=sizes,
        synthetic=getattr(data, "attrs", {}).get("ov_radiomics_synthetic") is True,
        tuning=options["tuning"] or ("grid" if options["param_grid"] else None),
    )
    if not config["train_label"] or config["train_label"] == "oof":
        raise ValueError("Specify a nonempty training label distinct from 'oof'.")
    return clean_json(config)


def _evaluate_design(name, design, params, data, config, seed, final=False):
    scores, fit = train_one(
        name,
        config["backends"][name],
        design.x,
        design.y,
        design.evaluation,
        config,
        params,
        seed,
        final,
        design.calibration,
    )
    if not len(design.check):
        return pd.DataFrame(), fit
    check = design.check
    if not final:
        return patient_predictions(
            data.patients[check],
            scores,
            config,
            name,
            outcome=data.y[check],
            group=config["train_label"],
            stage="oof",
        ), fit
    groups = data.frame[config["split"]].to_numpy()[check]
    return pd.concat(
        [
            patient_predictions(
                data.patients[check][groups == group],
                scores[groups == group],
                config,
                name,
                outcome=data.y[check][groups == group],
                group=group,
                stage="holdout",
            )
            for group in sorted(set(groups))
        ],
        ignore_index=True,
    ), fit


def _subset(global_protocol, state):
    if global_protocol is None:
        return None
    names = set(selected_sources(state))
    return dict(
        schema_version=global_protocol["schema_version"],
        features={k: deepcopy(v) for k, v in global_protocol["features"].items() if k in names},
    )


def compare(
    data: _InputTable,
    *,
    features: Iterable[str],
    models: Iterable[str] = ("LR", "RandomForest"),
    task: str = "binary",
    outcome: str = "outcome",
    split: str = "split",
    patient: str = "patient_id",
    sample: Optional[str] = None,
    categorical: Iterable[str] = (),
    positive: object = 1,
    classes: Optional[Sequence[object]] = None,
    train_label: object = "train",
    validation_label: object = None,
    cv: int = 5,
    inner_cv: int = 3,
    cv_unknown: str = "mode",
    repeats: int = 1,
    split_plan: Optional[Union[_Plan, Sequence[_Plan]]] = None,
    selection: Optional[str] = None,
    top_k: int = 8,
    variance: float = 0.0,
    correlation: Optional[float] = None,
    alpha: float = 0.01,
    scale: Optional[str] = "standard",
    tuning: Optional[str] = None,
    param_grid: Optional[dict[str, Any]] = None,
    model_params: Optional[dict[str, Any]] = None,
    n_trials: int = 12,
    class_weight: Optional[str] = None,
    smote: bool = False,
    seed: int = 42,
    threshold: float = 0.5,
    backend: Union[str, dict[str, str]] = "auto",
    learning_sizes: Iterable[float] = (),
) -> Comparison:
    """Compare estimators with shared group folds, inner tuning and a locked evaluation.

    Supply patient-level data or specify a distinct sample key for repeated
    observations. All fitted transforms and model searches use development rows.
    Repeats are pooled per patient; model selection uses outer CV only.
    A level absent in a CV training subset maps to that subset's mode and
    is recorded in category_audit. Use cv_unknown="error" to stop instead.
    Final holdout and future predictions always require known active levels.
    """
    config = _settings(data, locals())
    dataset = prepare(data, config)
    spaces = {
        name: candidates(name, config, model_params or {}, param_grid or {})
        for name in config["models"]
    }
    tune = any(len(items) > 1 for items in spaces.values())
    repetitions, final_inner = partitions(dataset, config, split_plan, tune)
    config.update(best_params={}, search_space=clean_json(spaces))
    resources = Resources()
    scores, outer_predictions, holdouts = [], [], []
    folds: _Rows = []
    nested_folds: _Rows = []
    selection_rows: _Rows = []
    search_rows: _Rows = []
    category_rows: _Rows = []
    curves: _Rows = []
    fitted: dict[str, FittedModel] = {}

    def run(train, valid, inner, repeat, fold, fraction=1.0):
        final = fold == 0
        stage = "final" if final else "outer" if fraction == 1.0 else "learning"
        current_seed = seed_for(int(seed), repeat, fold)
        scope = dict(repeat=repeat, fold=fold, fraction=fraction)
        if tune:
            for inner_id, (_, check) in enumerate(inner, 1):
                nested_folds.extend(
                    dict(stage=stage, **scope, inner_fold=inner_id, patient_id=identifier)
                    for identifier in np.unique(dataset.patients[check])
                )
        with resources.measure(stage, "__preprocessing__", **scope):
            design = transform_partition(dataset, train, valid, config, current_seed, holdout=final)
            inner_designs = (
                [
                    transform_partition(dataset, fit, check, config, seed_for(current_seed, 0, i))
                    for i, (fit, check) in enumerate(inner)
                ]
                if tune
                else []
            )
        # One audit per fitted transformation, independent of model and trial
        # count. Index zero denotes a non-nested or non-calibration partition.
        for inner_fold, part in enumerate([design, *inner_designs]):
            for calibration_fold, subset in enumerate(
                [part, *(fold for fold, _ in part.calibration)]
            ):
                category_rows.extend(
                    dict(
                        stage=stage,
                        **scope,
                        inner_fold=inner_fold,
                        calibration_fold=calibration_fold,
                        **row,
                    )
                    for row in subset.category_audit
                )
        sources = selected_sources(design.state)
        if fraction == 1.0:
            selection_rows.extend(
                dict(stage=stage, repeat=repeat, fold=fold, feature=f) for f in sources
            )
        for name, space in spaces.items():
            with resources.measure(stage, name, **scope):

                def trial(params):
                    return [
                        objective(
                            _evaluate_design(
                                name, item, params, dataset, config, seed_for(current_seed, 0, i)
                            )[0],
                            config,
                        )
                        for i, item in enumerate(inner_designs)
                    ]

                params, history = search(space, config, current_seed, trial)
                search_rows.extend(dict(model=name, stage=stage, **scope, **row) for row in history)
                rows, model = _evaluate_design(
                    name, design, params, dataset, config, current_seed, final
                )
            if final:
                config["best_params"][name] = clean_json(params)
                fitted[name] = FittedModel(
                    name,
                    config["backends"][name],
                    task,
                    config["classes"],
                    design.state,
                    model,
                    _subset(dataset.protocol, design.state),
                )
                if len(rows):
                    holdouts.append(rows)
            else:
                value = objective(rows, config)
                record = dict(
                    model=name,
                    **scope,
                    n=len(rows),
                    n_training=len(set(dataset.patients[train])),
                    score=value,
                    metric=METRICS[task],
                )
                if config["learning_sizes"]:
                    curves.append(record)
                if fraction == 1.0:
                    scores.append(record)
                    outer_predictions.append(rows.assign(repeat=repeat, fold=fold))

    for repeat, partitions_for_repeat in enumerate(repetitions, 1):
        for fold, (train, valid, inner) in enumerate(partitions_for_repeat, 1):
            folds.extend(
                dict(
                    repeat=repeat,
                    fold=fold,
                    patient_id=dataset.patients[idx],
                    sample_id=dataset.frame[config["sample"]].iloc[idx],
                )
                for idx in valid
            )
            run(train, valid, inner, repeat, fold)
            for fraction in config["learning_sizes"]:
                if fraction == 1:
                    continue
                current_seed = seed_for(int(seed), repeat, fold)
                subset = smaller_training(dataset, train, fraction, config, current_seed)
                nested = inner_parts(dataset, subset, config, current_seed) if tune else []
                run(subset, valid, nested, repeat, fold, fraction)
    cv_results = pd.DataFrame(scores)
    averages = cv_results.groupby("model", sort=False).score.mean()
    best = averages.idxmin() if task == "regression" else averages.idxmax()
    run(dataset.train, dataset.holdout, final_inner, 0, 0)
    oof = pd.concat(outer_predictions, ignore_index=True)
    predictions = (
        pd.concat(holdouts, ignore_index=True)
        if holdouts
        else oof.iloc[:0].drop(columns=["repeat", "fold"])
    )
    metrics, ovr = summarize(oof, predictions, config)
    counts = Counter(row["feature"] for row in selection_rows if row["stage"] == "outer")
    total = len(repetitions) * config["cv"]
    stability = pd.DataFrame(
        [
            dict(
                feature=f, selected_folds=counts[f], total_folds=total, frequency=counts[f] / total
            )
            for f in config["features"]
        ]
    )
    return Comparison(
        config=config,
        models=fitted,
        best_model=best,
        metrics=metrics,
        predictions=predictions,
        oof_predictions=oof,
        cv_results=cv_results,
        folds=pd.DataFrame(folds),
        inner_folds=pd.DataFrame(nested_folds),
        selection_stability=stability,
        selection=pd.DataFrame(selection_rows),
        tuning=pd.DataFrame(search_rows),
        resources=pd.DataFrame(resources.rows),
        learning_curve=pd.DataFrame(curves),
        ovr=ovr,
        exclusions=dataset.exclusions,
        category_audit=pd.DataFrame(category_rows),
    )


def compare_ovr(
    data: _InputTable,
    *,
    outcome: str = "outcome",
    split: str = "split",
    train_label: object = "train",
    **options: Any,
) -> dict[str, Comparison]:
    """Fit a distinct binary comparison for every class, retaining the original cohorts."""
    frame = _read(data)
    labels = _labels(frame[outcome])
    classes = sorted(set(labels.loc[_labels(frame[split]) == string_value(train_label)].dropna()))
    if len(classes) < 3 or not set(labels.dropna()).issubset(classes):
        raise ValueError("Expected at least three training classes and known validation labels.")
    if any(key in options for key in ("split_plan", "positive", "classes", "task")):
        raise ValueError("One-vs-rest sets its binary classes and grouped partitions per contrast.")
    frame.attrs = getattr(data, "attrs", {}).copy()
    return {
        label: compare(
            frame.assign(**{outcome: labels.eq(label).astype(int).where(labels.notna())}),
            outcome=outcome,
            split=split,
            train_label=train_label,
            positive=1,
            **options,
        )
        for label in classes
    }


def main(argv=None):
    """Run a comparison from UTF-8 CSV or from the built-in binary example."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--demo", action="store_true", help="Use the synthetic binary cohort")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", nargs="+", help="All predictors, including categorical ones")
    parser.add_argument("--categorical", nargs="+", default=[])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--task", choices=tuple(METRICS), default="binary")
    parser.add_argument("--patient", default="patient_id")
    parser.add_argument("--sample")
    parser.add_argument("--outcome", default="outcome")
    parser.add_argument("--positive", default="1")
    parser.add_argument("--split", default="split")
    parser.add_argument("--train-label", default="train")
    parser.add_argument("--validation-label")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--inner-cv", type=int, default=3)
    parser.add_argument("--cv-unknown", choices=["mode", "error"], default="mode")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--selection", choices=["filter", "mrmr", "rfe", "lasso"])
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--variance", type=float, default=0.0)
    parser.add_argument("--correlation", type=float)
    parser.add_argument(
        "--scale", choices=["standard", "minmax", "robust", "none"], default="standard"
    )
    parser.add_argument("--backend", choices=["auto", "rust", "python"], default="auto")
    parser.add_argument("--tuning", choices=["grid", "random", "bayesian", "optuna"])
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument(
        "--model-params", type=Path, help="JSON path with fixed parameters by model"
    )
    parser.add_argument(
        "--param-grid", type=Path, help="JSON path with candidate settings by model"
    )
    parser.add_argument("--learning-sizes", nargs="+", type=float, default=[])
    balance = parser.add_mutually_exclusive_group()
    balance.add_argument("--class-weight", choices=["balanced"])
    balance.add_argument("--smote", action="store_true")
    options = vars(parser.parse_args(argv))
    output = options.pop("output")
    data = options.pop("input")
    if options.pop("demo"):
        from .datasets import binary

        if options["task"] != "binary":
            parser.error("The demo uses a binary outcome.")
        data = binary()
        if not options["features"]:
            options.update(features=["age", "volume", "texture", "stage"], categorical=["stage"])
    if not options["features"]:
        parser.error("Specify --features for a supplied CSV.")
    if not options["models"]:
        options["models"] = ["Ridge" if options["task"] == "regression" else "LR", "RandomForest"]
    try:
        for key in ("param_grid", "model_params"):
            if options[key] is not None:
                options[key] = json.loads(options[key].read_bytes())
        if output.exists():
            raise FileExistsError("Choose a fresh model comparison directory.")
        result = compare(data, **options)
        result.save(output)
    except (OSError, ValueError, ImportError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result.summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
