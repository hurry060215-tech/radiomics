"""One patient contributes one averaged prediction to every reported metric."""

from typing import Union

import numpy as np
import pandas as pd

from ._native_common import request
from ._study_evaluation import _summary

METRICS = {"binary": "auc", "multiclass": "macro_ovr_auc", "regression": "rmse"}


def probability_columns(config):
    return ["probability::" + label for label in config["classes"]]


def patient_predictions(patients, scores, config, name, *, outcome=None, group=None, stage=None):
    """Average repeated measurements before thresholding, argmax or evaluating."""
    columns = probability_columns(config) or ["prediction"]
    frame = pd.DataFrame(scores, columns=columns)
    frame.insert(0, "patient_id", np.asarray(patients))
    if outcome is not None:
        frame["y_true"] = np.asarray(outcome)
    grouped = frame.groupby("patient_id", sort=False)
    result = grouped[columns].mean()
    result["n_samples"] = grouped.size()
    if outcome is not None:
        result["y_true"] = grouped["y_true"].first()
        result["outcome"] = (
            result["y_true"].map(dict(enumerate(config["classes"])))
            if config["classes"]
            else result["y_true"]
        )
    if config["classes"]:
        if config["task"] == "binary":
            result["probability"] = result[columns[1]]
            indices = result.probability.ge(config["threshold"]).astype(int).to_numpy()
        else:
            indices = result[columns].to_numpy().argmax(axis=1)
        result["prediction"] = np.asarray(config["classes"])[indices]
    result.insert(0, "model", name)
    if group is not None:
        result["group"] = group
    if stage is not None:
        result["stage"] = stage
    return result.reset_index()


def evaluate(rows, config):
    """Return pooled patient metrics and one-vs-rest diagnostics including missing labels."""
    known = rows.loc[rows.y_true.notna()]
    task = config["task"]
    values: dict[str, Union[str, float]] = dict(
        n_predicted=len(rows), n_missing=len(rows) - len(known), n=len(known)
    )
    if known.empty:
        return dict(**values, status="prediction_only", **{METRICS[task]: np.nan}), []
    if task == "regression":
        scores = request(
            "regression_metrics", y=known.y_true.tolist(), prediction=known.prediction.tolist()
        )
        values.update({name: float(score) for name, score in scores.items() if name != "n"})
        return dict(**values, status="ok" if np.isfinite(values["r2"]) else "constant_outcome"), []
    y = known.y_true.to_numpy(dtype=int)
    # OOF scores share training data. A fixed-model DeLong interval would
    # ignore uncertainty and dependence introduced by the overlapping fits.
    interval = "stage" in rows and rows.stage.eq("holdout").all()
    if task == "binary":
        scores = _summary(y, known.probability.to_numpy(), config["threshold"], interval)
        values.update(scores)
        return values, []
    details = []
    for code, (label, col) in enumerate(zip(config["classes"], probability_columns(config))):
        entry = _summary(
            (y == code).astype(int), known[col].to_numpy(), config["threshold"], interval
        )
        details.append(dict(label=label, **entry))
    predicted = known[probability_columns(config)].to_numpy().argmax(axis=1)
    f1 = []
    for code in range(len(details)):
        denom = (y == code).sum() + (predicted == code).sum()
        f1.append(2 * ((y == code) & (predicted == code)).sum() / denom if denom else 0.0)
    values.update(
        macro_ovr_auc=float(np.mean([entry["auc"] for entry in details])),
        accuracy=float(np.mean(y == predicted)),
        macro_f1=float(np.mean(f1)),
        status="ok" if len(set(y)) == len(details) else "missing_class",
    )
    return values, details


def objective(rows, config):
    key = METRICS[config["task"]]
    score = evaluate(rows, config)[0][key]
    if not np.isfinite(score):
        raise ValueError(f"{key} is undefined for this validation partition.")
    return float(score)


def pooled_oof(oof, config):
    """Average repeats per patient. Never count a repeated OOF score as a new participant."""
    columns = probability_columns(config) or ["prediction"]
    tables = []
    for name, rows in oof.groupby("model", sort=False):
        grouped = rows.groupby("patient_id", sort=False)
        if not grouped.size().eq(config["repeats"]).all():
            raise ValueError("Each patient must have exactly one validation score per repeat.")
        table = grouped[columns].mean()
        result = patient_predictions(
            table.index,
            table.to_numpy(),
            config,
            name,
            outcome=grouped.y_true.first(),
            group=config["train_label"],
            stage="oof",
        )
        result["n_samples"] = grouped.n_samples.first().to_numpy()
        tables.append(result)
    return pd.concat(tables, ignore_index=True)


def summarize(oof, holdout, config):
    records, ovr = [], []
    for source in (pooled_oof(oof, config), holdout):
        if source.empty:
            continue
        for (name, group, stage), rows in source.groupby(["model", "group", "stage"], sort=False):
            tags = dict(
                model=name,
                group=group,
                stage=stage,
                backend=config["backends"][name],
                task=config["task"],
            )
            scores, details = evaluate(rows, config)
            records.append({**tags, **scores})
            ovr.extend([{**tags, **row} for row in details])
    return pd.DataFrame(records), pd.DataFrame(ovr)


def classification_view(rows, config, target_class=None) -> tuple[pd.Series, pd.DataFrame]:
    """Return co-ordered patient truths and a score matrix for binary or one-vs-rest plots."""
    if config["task"] == "regression":
        raise ValueError("Choose a classification study for this figure.")
    if target_class is None:
        if config["task"] != "binary":
            raise ValueError("Select target_class for a multiclass plot.")
        target_class = config["classes"][1]
    label = str(target_class)
    if label not in config["classes"]:
        raise ValueError("Unknown target_class.")
    known = rows.loc[rows.y_true.notna()]
    column = "probability::" + label
    wide = known.pivot(index="patient_id", columns="model", values=column)
    if wide.empty or wide.isna().any().any():
        raise ValueError("No complete set of paired model scores for this group.")
    truth = known.groupby("patient_id").y_true.first().reindex(wide.index)
    return (truth == config["classes"].index(label)).astype(int), wide
