"""Read and publish checked study results, without refitting estimators."""

import json
import shutil
from pathlib import Path

import pandas as pd

from ._cohort_state import _fingerprints, table_from, table_record, verify
from ._native_common import clean_json
from ._region_io import new_directory, write_json
from ._validation import verified_index

_ARCHIVE = "research.json"


def freeze_results(root, tables, figures):
    """Store exact decimal round trips alongside the human-readable CSV preview."""
    state = {}
    for key, table in tables.items():
        if isinstance(table, pd.DataFrame):
            state[key] = table_record(table)
    write_json(root / "analysis-tables.json", clean_json(state))
    write_json(
        root / _ARCHIVE,
        dict(
            schema="ov-radiomics.results.v1",
            figures=list(figures),
            files=_fingerprints(root, _ARCHIVE),
        ),
    )


def restore(root, expected_sha256=None):
    """Open archived measurements and tables without executing third-party model code."""
    from .recipes import Run

    root = Path(root).resolve()
    meta = verify(root, _ARCHIVE, expected_sha256)
    if meta.get("schema") != "ov-radiomics.results.v1":
        raise ValueError("Unrecognized research results.")
    tables = {
        key: table_from(value)
        for key, value in json.loads((root / "analysis-tables.json").read_bytes()).items()
    }
    summary = json.loads((root / "recipe.json").read_bytes())
    if summary.get("schema") != "ov-radiomics.recipe.v1" or "metrics" not in tables:
        raise ValueError("Incomplete study results.")
    figures = {
        key: root / f"results/figures/figure-{i:02}.png" for i, key in enumerate(meta["figures"], 1)
    }
    if not all(path.is_file() for path in figures.values()):
        raise ValueError("Missing study figures.")
    return Run(root, summary, tables, figures)


def copy_run(root, output):
    """Duplicate the verified result set without overwriting an earlier run."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Choose a separate destination outside the study.")
    meta = verify(root, _ARCHIVE)
    with new_directory(output) as stage:
        shutil.copytree(root, stage, dirs_exist_ok=True)
        if verify(stage, _ARCHIVE) != meta:
            raise ValueError("The study changed while it was being saved.")
    return output


def patient_scores(run, group=None, target_class=None):
    kind = run.summary["model_type"]
    rows = run.predictions
    if kind == "survival":
        raise ValueError("Use time-dependent survival evaluation for censored outcomes.")
    if kind == "comparison":
        from ._ml_scores import classification_view

        labels = [name.split("::", 1)[1] for name in rows if name.startswith("probability::")]
        if not labels:
            raise ValueError("Use regression diagnostics for a continuous endpoint.")
        choices = rows.group.unique()
        if group is None and len(choices) != 1:
            raise ValueError("Choose a validation group.")
        selected = rows.loc[rows.group == (choices[0] if group is None else group)]
        return classification_view(selected, dict(task="multiclass", classes=labels), target_class)
    if target_class is not None:
        raise ValueError("Binary studies use the declared positive class.")
    if kind == "binary":
        chosen = "holdout" if group is None else group
        selected = verified_index(rows.loc[rows.stage == chosen], "patient_id")
        truth = selected.outcome
        scores = selected[["Logistic", "RandomForest"]]
    elif kind == "external":
        selected = rows if group is None else rows.loc[rows.center == group]
        known = verified_index(selected.loc[selected.outcome.notna()], "patient_id")
        truth = known.outcome.astype(int)
        scores = known[["probability"]]
    elif kind == "joint":
        if group not in (None, "test", "holdout"):
            raise ValueError("Choose the shared holdout for this study.")
        scores = verified_index(run.tables["patient_probabilities"], "patient_id")
        truth = rows.loc[rows.group == "test"].groupby("patient_id").y_true.first()
        truth = truth.reindex(scores.index).astype(int)
    else:
        raise ValueError("Unsupported score view.")
    if truth.isna().any() or truth.nunique() != 2:
        raise ValueError("Two observed outcome classes are required for a binary curve.")
    return truth, scores
