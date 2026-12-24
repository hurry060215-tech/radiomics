"""Identified patient data, immutable partitions and training-only transformations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._ml_estimators import design, fit_transformer, numeric_table, resample
from ._native_common import measurement_protocol, model_target
from ._validation import unique_ids
from .split import SplitPlan, training_folds
from .study import _labels, _numeric, _read


def identifiers(frame, config):
    patient, sample = config["patient"], config["sample"]
    for name in dict.fromkeys([patient, sample]):
        if name not in frame:
            raise ValueError(f"Missing identifier column: {name}")
        frame[name] = _labels(frame[name])
        if frame[name].isna().any():
            raise ValueError("Complete patient and observation IDs are required.")
    unique_ids(frame, sample)


def subset_protocol(data, names):
    protocol = measurement_protocol(data)
    if protocol is None:
        return None
    return dict(
        schema_version=protocol["schema_version"],
        features={k: v for k, v in protocol["features"].items() if k in names},
    )


@dataclass
class Dataset:
    frame: pd.DataFrame
    x: pd.DataFrame
    y: np.ndarray
    patients: np.ndarray
    train: np.ndarray
    holdout: np.ndarray
    exclusions: pd.DataFrame
    protocol: object


def prepare(data, config):
    frame = _read(data)
    patient, sample, split, outcome = (config[k] for k in ("patient", "sample", "split", "outcome"))
    if len({patient, split, outcome}) != 3 or sample in (split, outcome):
        raise ValueError("The sample, patient, split and outcome roles conflict.")
    names = config["features"]
    if set(names) & {patient, sample, split, outcome, "center", "lesion_id", "slide_id", "tile_id"}:
        raise ValueError("IDs, split membership, center and outcomes cannot be predictors.")
    if split not in frame or outcome not in frame:
        raise ValueError("The split or outcome column is missing.")
    identifiers(frame, config)
    frame[split] = _labels(frame[split])
    if frame[split].isna().any():
        raise ValueError("Each row must have a split assignment.")
    if frame.groupby(patient)[split].nunique().gt(1).any():
        raise ValueError("The same patient appears in more than one cohort.")
    valid = config["validation_label"]
    training = config["train_label"]
    groups = set(frame[split])
    if "oof" in groups:
        raise ValueError("The cohort label 'oof' is reserved for out-of-fold predictions.")
    if training not in groups:
        raise ValueError("The declared training group is absent.")
    if valid is not None and (valid == training or groups != {training, valid}):
        raise ValueError("Use distinct train and validation labels matching the observed cohorts.")
    if config["task"] == "regression":
        frame[outcome] = _numeric(frame[outcome])
    else:
        frame[outcome] = _labels(frame[outcome])
    if frame.groupby(patient)[outcome].nunique(dropna=False).gt(1).any():
        raise ValueError("Use one consistent outcome per patient, including missing labels.")
    excluded = (frame[split] == training) & frame[outcome].isna()
    exclusions = (
        frame.loc[excluded, [patient]].drop_duplicates().rename(columns={patient: "patient_id"})
    )
    exclusions["reason"] = "missing_training_outcome"
    frame = (
        frame.loc[~excluded]
        .sort_values(list(dict.fromkeys([patient, sample])))
        .reset_index(drop=True)
    )
    train = np.flatnonzero(frame[split].eq(training))
    holdout = np.flatnonzero(frame[split].ne(training))
    if not len(train):
        raise ValueError("No labeled training records remain.")
    x = numeric_table(frame, names, config["categorical"])
    if config["task"] == "regression":
        y = frame[outcome].to_numpy(dtype=float)
        config["classes"] = []
    else:
        _, classes = model_target(
            frame.loc[train, outcome],
            config["task"],
            classes=config["classes"],
            positive_label=config["positive"],
        )
        if config["task"] == "binary" and classes[1] != config["positive"]:
            raise ValueError("The second class must agree with the declared positive label.")
        if not set(frame[outcome].dropna()).issubset(classes):
            raise ValueError("An outcome is absent from the declared training classes.")
        config["classes"] = classes
        if set(frame.loc[train, outcome]) != set(classes):
            raise ValueError("Every declared class must be present among training patients.")
        y = frame[outcome].map({name: i for i, name in enumerate(classes)}).to_numpy(dtype=float)
    if config["smote"] and len(train) != frame.loc[train, patient].nunique():
        raise ValueError("Use one training row per patient before SMOTE.")
    return Dataset(
        frame,
        x,
        y,
        frame[patient].to_numpy(),
        train,
        holdout,
        exclusions,
        subset_protocol(data, names),
    )


def training_target(data, rows, config):
    return data.y[rows].astype(float if config["task"] == "regression" else int)


def _parts(data, rows, count, seed, config):
    local = training_folds(
        data.patients[rows],
        training_target(data, rows, config),
        cv=count,
        seed=seed,
        task=config["task"],
    )
    return [(rows[fit], rows[check]) for fit, check in local]


def seed_for(seed, repeat, fold):
    return int(np.random.SeedSequence([seed, repeat, fold]).generate_state(1)[0])


def _supplied_plan(plan, data, config):
    if not isinstance(plan, SplitPlan):
        plan = SplitPlan.from_dict(plan)
    raw = plan.to_dict()
    if raw["task"] != config["task"] or raw["classes"] != config["classes"]:
        raise ValueError("Supplied split plan has inconsistent task or class order.")
    frame = data.frame.copy()
    # SplitPlan uses the reserved name 'train' internally. Original holdout
    # labels are preserved so it can check the actual external identities.
    if config["train_label"] != "train":
        if frame[config["split"]].eq("train").any():
            raise ValueError("Conflicting train cohort in the supplied split plan.")
        frame.loc[data.train, config["split"]] = "train"
    keys = dict(id_col=config["sample"], patient_id=config["patient"])
    plan.validate_data(frame, config["outcome"], split=config["split"], **keys)
    parts = []
    for i, fold in enumerate(raw["outer_folds"]):
        training, check = plan.fold_indices(frame, i, **keys)
        inner = [plan.fold_indices(frame, i, inner=j, **keys) for j in range(len(fold["inner"]))]
        parts.append((np.array(training), np.array(check), inner))
    final = [
        plan.final_inner_indices(frame, i, **keys) for i in range(len(raw["final_inner_folds"]))
    ]
    return parts, final


def partitions(data, config, split_plan, tune):
    if split_plan is not None:
        supplied = split_plan if isinstance(split_plan, (list, tuple)) else [split_plan]
        if len(supplied) != config["repeats"]:
            raise ValueError("Supply one independent SplitPlan for each requested repeat.")
        prepared = [_supplied_plan(p, data, config) for p in supplied]
        if len({len(parts) for parts, _ in prepared}) != 1:
            raise ValueError("Repeat plans must have the same outer fold count.")
        config["cv"] = len(prepared[0][0])
        if tune:
            counts = {len(item[2]) for outer, _ in prepared for item in outer}
            counts.update(len(final) for _, final in prepared)
            if len(counts) != 1:
                raise ValueError("Use matching inner fold counts across all supplied plans.")
            config["inner_cv"] = counts.pop()
        return [p[0] for p in prepared], prepared[0][1]
    repeated = []
    for repeat in range(config["repeats"]):
        seed = config["seed"] + repeat
        outer = _parts(data, data.train, config["cv"], seed, config)
        current = []
        for fold, (train, check) in enumerate(outer, 1):
            inner = inner_parts(data, train, config, seed_for(seed, repeat, fold)) if tune else []
            current.append((train, check, inner))
        repeated.append(current)
    final = inner_parts(data, data.train, config, seed_for(config["seed"], 0, 0)) if tune else []
    return repeated, final


def inner_parts(data, train, config, seed):
    return _parts(data, train, config["inner_cv"], seed, config)


def smaller_training(data, train, fraction, config, seed):
    """Patient-level, stratified nested subsets for learning curves."""
    if fraction == 1:
        return train
    patients = data.patients[train]
    labels = training_target(data, train, config)
    groups = (
        [patients]
        if config["task"] == "regression"
        else [patients[labels == i] for i in range(len(config["classes"]))]
    )
    selected: list[str] = []
    rng = np.random.default_rng(seed)
    for group in groups:
        ids = np.unique(group)
        count = max(1, int(np.ceil(fraction * len(ids))))
        selected.extend(rng.permutation(ids)[:count])
    if len(selected) < 2:
        raise ValueError("Learning-curve fraction yields fewer than two training patients.")
    return train[np.isin(patients, selected)]


@dataclass
class Design:
    x: pd.DataFrame
    y: np.ndarray
    evaluation: pd.DataFrame
    check: np.ndarray
    state: dict
    calibration: list[tuple["Design", np.ndarray]]
    category_audit: list[dict[str, object]]


def transform_partition(data, train, check, config, seed, *, calibrate=True, holdout=False):
    train = np.asarray(train, dtype=int)
    check = np.asarray(check, dtype=int)
    x = data.x.iloc[train]
    y = training_target(data, train, config)
    state = fit_transformer(x, y, config)
    fitted = design(state, x)
    category_audit: list[dict[str, object]] = []
    audit = category_audit if not holdout and config["cv_unknown"] == "mode" else None
    evaluation = (
        design(state, data.x.iloc[check], fold_audit=audit) if len(check) else fitted.iloc[:1]
    )
    calibration = []
    if calibrate and "SVM" in config["models"] and config["task"] != "regression":
        # SVC's built-in probability mode uses row-wise folds. Keep every
        # measurement of a patient together, including inside calibration.
        k = min(3, min(len(np.unique(data.patients[train][y == c])) for c in np.unique(y)))
        if k < 2:
            raise ValueError("SVM calibration requires two patients per class in each fit.")
        for i, (fit, valid) in enumerate(_parts(data, train, k, seed, config)):
            fold = transform_partition(
                data, fit, valid, config, seed_for(seed, 1, i), calibrate=False
            )
            calibration.append((fold, training_target(data, valid, config)))
    if config["smote"]:
        fitted, y = resample(fitted, y, seed)
    return Design(fitted, y, evaluation, check, state, calibration, category_audit)
