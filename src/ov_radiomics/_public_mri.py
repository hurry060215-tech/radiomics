"""Local, patient-level evaluation on Jun Cheng's pinned Figshare v8 brain MRI data.

Images and original identifiers remain local. The published five folds are
assigned by the one-based MAT filename, independently of ZIP member order.
"""

import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from . import __version__, backend_info, image, mask, ml, report
from ._ml_scores import evaluate, probability_columns
from ._native_common import request
from ._region_io import new_directory, write_json
from ._types import ImageSample

DOI = "10.6084/m9.figshare.1512427.v8"
CLASSES = ("meningioma", "glioma", "pituitary")
FAMILIES = ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm")
CONFIG = dict(
    profile="python_golden_v1",
    discretization=dict(method="fixed_count", count=16),
    aggregation="direction_mean",
    gldm_alpha=0,
    voxel_array_shift=0,
)
# Exact compressed bytes, independently hashed from all six files of v8.
FILES = {
    "README 2024.txt": (3303, "1fcb55d9dbc5c9b4d650e53fa8e606af356f0eefd3df32c04a2aaff1d237aa95"),
    "cvind.mat": (5736, "b4310122ee77e08cab74332c11d77ee4c34754fbcd9d5376cbbb88f7debbd5e8"),
    "brainTumorDataPublic_1-766.zip": (
        214401279,
        "cdac0a7f4152cb34dd79b13543da96c37a6928ad8cb823e2662150b1a73ade54",
    ),
    "brainTumorDataPublic_767-1532.zip": (
        217848429,
        "d18e896d14f7af791cdd3d9b9342f9f974742a06132effde5a5219209862b4ce",
    ),
    "brainTumorDataPublic_1533-2298.zip": (
        215563856,
        "612d9f506c55c54db5f2f38b6d50741ef97a6d7c32b3e1be76e789674a97aefb",
    ),
    "brainTumorDataPublic_2299-3064.zip": (
        231679762,
        "9a673c55d139133cfbc57097bf155b5ac9f33684ee97f40bf2afba332d416a3a",
    ),
}


def _checked(folder, name, files):
    size, expected = files[name]
    path = folder / name
    if name == "README 2024.txt" and not path.exists():
        path = folder / "README.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Provide the original Figshare v8 file {name}.")
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected byte count for {name}. Keep the original file.")
    with path.open("rb") as handle:
        raw = handle.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}.")
    return io.BytesIO(raw)


def _member(h5, file, ordinal, fold):
    with h5.File(file, "r") as src:
        record = src["cjdata"]
        pid = "".join(map(chr, np.asarray(record["PID"]).ravel())).strip("\0 ")
        label = np.asarray(record["label"]).item()
        # Reverse MATLAB's HDF5 axis order for both arrays, without resampling.
        pixels = np.ascontiguousarray(record["image"][()].T)
        roi = np.ascontiguousarray(record["tumorMask"][()].T)
    if not pid or label not in (1, 2, 3):
        raise ValueError("Missing patient identity or invalid tumor class.")
    if (
        pixels.ndim != 2
        or pixels.shape != roi.shape
        or not np.isfinite(pixels).all()
        or not np.isin(roi, [0, 1]).all()
        or not roi.any()
    ):
        raise ValueError("Each slice needs a finite 2D image and matching nonempty binary ROI.")
    return pid, ordinal, int(label), int(fold), pixels, roi


def _series(folder, files):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading public brain MRI requires h5py. Install the public-mri extra."
        ) from exc
    _checked(folder, "README 2024.txt", files).close()
    with _checked(folder, "cvind.mat", files) as raw, h5py.File(raw, "r") as src:
        folds = np.asarray(src["cvind"]).ravel()
    if set(folds) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected original one-based five-fold assignments.")
    parts = []
    for name in files:
        span = re.fullmatch(r"brainTumorDataPublic_(\d+)-(\d+)\.zip", name)
        if span:
            parts.append((int(span[1]), int(span[2]), name))
    next_id = 1
    for start, stop, name in sorted(parts):
        if start != next_id or not start <= stop <= len(folds):
            raise ValueError("Archive ranges must partition the complete cvind array.")
        with _checked(folder, name, files) as data, zipfile.ZipFile(data) as archive:
            names = {f"{i}.mat" for i in range(start, stop + 1)}
            if len(archive.filelist) != len(names) or set(archive.namelist()) != names:
                raise ValueError("Unexpected, duplicate, or missing MAT archive member.")
            for ordinal in range(start, stop + 1):
                info = archive.getinfo(f"{ordinal}.mat")
                if not 0 < info.file_size <= 1024 * 1024:
                    raise ValueError("MAT member exceeds the v8 size budget.")
                with io.BytesIO(archive.read(info)) as contents:
                    yield _member(h5py, contents, ordinal, folds[ordinal - 1])
        next_id = stop + 1
    if next_id != len(folds) + 1:
        raise ValueError("Missing MRI slices for the supplied split assignments.")


def _choose(records):
    best: dict[str, tuple[tuple[Fraction, int], int, int, np.ndarray, np.ndarray]] = {}
    counts: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    seen: set[tuple[tuple[int, ...], bytes]] = set()
    for pid, ordinal, label, fold, pixels, roi in records:
        # A file-order change must not put one patient into multiple folds or classes.
        if pid in best and best[pid][1:3] != (label, fold):
            raise ValueError("One patient crosses folds or has inconsistent diagnoses.")
        digest = (pixels.shape, hashlib.sha256(pixels.tobytes()).digest())
        if digest in seen:
            raise ValueError("Duplicate image content. Check the source before validation.")
        seen.add(digest)
        counts[pid] += 1
        shapes["x".join(map(str, pixels.shape))] += 1
        class_counts[CLASSES[label - 1]] += 1
        rank = Fraction(int(np.count_nonzero(roi)), roi.size), -ordinal
        if pid not in best or rank > best[pid][0]:
            best[pid] = (rank, label, fold, pixels, roi)
    return best, counts, shapes, class_counts


def _measure(records):
    best, counts, shapes, class_counts = _choose(records)
    rows = []
    protocol = None
    features = None
    # Assign local aliases in selected-slice order. Do not persist source PIDs.
    keys = sorted(best, key=lambda pid: -best[pid][0][1])
    for i, key in enumerate(keys, 1):
        rank, label, fold, pixels, roi = best[key]
        patient = f"MRI-{i:04d}"
        volume = image.from_array(pixels, spatial_unit="unknown")
        sample = ImageSample(
            dict(patient_id=patient, sample_id=patient, modality="MR"),
            volume,
            mask.from_array(roi, geometry=volume.geometry),
        )
        extracted = sample.extract(CONFIG, families=list(FAMILIES))
        values = extracted.features.iloc[0].drop("ID")
        if features is None:
            features = tuple(values.index)
            protocol = extracted.input_protocol
        if (
            len(features) != 55
            or tuple(values.index) != features
            or not np.isfinite(values.to_numpy(float)).all()
        ):
            raise ValueError("Expected 55 finite first-order and texture measurements per patient.")
        rows.append(
            dict(
                patient_id=patient,
                fold=fold,
                outcome=CLASSES[label - 1],
                source_slice=-rank[1],
                slices=counts[key],
                roi_fraction=float(rank[0]),
                matrix="x".join(map(str, pixels.shape)),
                **values.to_dict(),
            )
        )
    if not rows:
        raise ValueError("Missing MRI data.")
    frame = pd.DataFrame(rows)
    frame.attrs["ov_radiomics_protocol_json"] = json.dumps(protocol)
    summary = dict(
        input_slices=sum(counts.values()),
        patients=len(frame),
        unselected_slices=sum(counts.values()) - len(frame),
        input_matrices=dict(shapes),
        selected_matrices=dict(Counter(frame.matrix)),
        input_classes=dict(class_counts),
        patients_by_class=dict(Counter(frame.outcome)),
    )
    return frame, features, summary


@dataclass(frozen=True)
class BrainMRICohort:
    """One representative slice per patient, with the original outer fold assignments."""

    _data: pd.DataFrame
    features: tuple
    _summary: dict

    @property
    def data(self):
        """Return a local copy, leaving the fixed patient roles intact."""
        return self._data.copy()

    @property
    def summary(self):
        return json.loads(json.dumps(self._summary))

    @property
    def flow(self):
        rows = []
        for fold, part in self._data.groupby("fold", sort=True):
            counts = part.outcome.value_counts()
            rows.append(
                dict(
                    fold=int(fold),
                    input_slices=int(part.slices.sum()),
                    patients=len(part),
                    unselected_slices=int(part.slices.sum() - len(part)),
                    **{label: int(counts.get(label, 0)) for label in CLASSES},
                )
            )
        return pd.DataFrame(rows)

    def validate(self, output):
        """Train on the other four folds, score each patient once, and verify saved models."""
        return _validate(self, output)


def load(directory: Union[str, Path]) -> BrainMRICohort:
    frame, features, summary = _measure(_series(Path(directory), FILES))
    if (
        summary["patients"] != 233
        or summary["input_slices"] != 3064
        or summary["input_classes"] != dict(zip(CLASSES, (708, 1426, 930)))
        or summary["input_matrices"] != {"512x512": 3049, "256x256": 15}
    ):
        raise ValueError("The source-derived population differs from Figshare v8.")
    summary.update(source=DOI, verified_files={k: v[1] for k, v in FILES.items()})
    return BrainMRICohort(frame, features, summary)


@dataclass(frozen=True)
class BrainMRIResult:
    """Locally saved cross-fitted models and aggregate study results."""

    path: Path
    summary: dict
    tables: dict
    figures: dict

    @property
    def metrics(self):
        return self.tables["metrics"]


def _run_fold(data, names, fold, directory):
    # Fit and persist strictly before selecting any held-out outcome column.
    held = data.fold.eq(fold)
    development = data.loc[~held, ["patient_id", "outcome", *names]].assign(split="train")
    blind = data.loc[held, ["patient_id", *names]]
    if set(development.patient_id) & set(blind.patient_id):
        raise ValueError("The outer patient groups must be disjoint.")
    fit = ml.compare(
        development,
        features=list(names),
        task="multiclass",
        models=["LR"],
        classes=list(CLASSES),
        cv=3,
        selection="mrmr",
        top_k=8,
        scale="standard",
        backend="rust",
        model_params={"LR": {"lambda": 0.01}},
        seed=42,
    )
    if fit.classes != list(CLASSES) or set(fit.folds.patient_id) != set(development.patient_id):
        raise RuntimeError("The fitted model did not preserve the development patient set.")
    fit.save(directory)
    probabilities = probability_columns(fit.config)
    before = fit.predict(blind, model="LR").set_index("patient_id").sort_index()
    blind.iloc[::-1, ::-1].to_csv(directory / "unlabeled.csv", index=False)
    reloaded = pd.read_csv(
        directory / "unlabeled.csv", dtype={"patient_id": str}, float_precision="round_trip"
    )
    reloaded.attrs.update(blind.attrs)
    replay = ml.load(directory).predict(reloaded, model="LR").set_index("patient_id").sort_index()
    if (
        not before.index.is_unique
        or not replay.index.equals(before.index)
        or not before.prediction.equals(replay.prediction)
    ):
        raise RuntimeError("Reloaded model changed patient identities or predicted classes.")
    error = float(
        np.max(np.abs(before[probabilities].to_numpy() - replay[probabilities].to_numpy()))
    )
    if not np.isfinite(error) or error > 1e-10:
        raise RuntimeError("Reloaded probabilities changed.")
    outcomes = data.loc[held].set_index("patient_id").outcome
    before["outcome"] = outcomes.loc[before.index]
    before["y_true"] = before.outcome.map(dict(zip(CLASSES, range(len(CLASSES)))))
    before["fold"] = fold
    before["stage"] = "oof"
    selected = fit.selection.loc[fit.selection.stage == "final", "feature"].to_list()
    return before.reset_index(), selected, error


def _aggregate(predictions):
    config = dict(classes=list(CLASSES), task="multiclass", threshold=0.5)
    metrics = []
    for fold, group in predictions.groupby("fold", sort=True):
        row, _ = evaluate(group, config)
        metrics.append(dict(fold=str(fold), **row))
    overall, details = evaluate(predictions, config)
    metrics.append(dict(fold="pooled", **overall))
    matrix = pd.crosstab(predictions.outcome, predictions.prediction).reindex(
        index=CLASSES, columns=CLASSES, fill_value=0
    )
    classes = []
    for item in details:
        name = item["label"]
        tp = int(matrix.loc[name, name])
        actual = int(matrix.loc[name].sum())
        predicted = int(matrix[name].sum())
        classes.append(
            dict(
                label=name,
                patients=actual,
                predicted=predicted,
                one_vs_rest_auc=item["auc"],
                recall=tp / actual,
                precision=tp / predicted if predicted else np.nan,
            )
        )
    return dict(
        metrics=pd.DataFrame(metrics),
        per_class=pd.DataFrame(classes),
        confusion=matrix.rename_axis(index="observed", columns=None).reset_index(),
    )


def _figure(predictions, tables):
    from matplotlib.figure import Figure

    from .plot_style import CATEGORICAL, COLORS, SEQUENTIAL, style_axes

    figure = Figure(figsize=(11, 4.6), constrained_layout=True)
    roc, counts = figure.subplots(1, 2)
    style_axes(roc)
    for i, row in tables["per_class"].iterrows():
        label = row.label
        curve = request(
            "roc_curve",
            y=predictions.outcome.eq(label).astype(int).tolist(),
            scores=predictions["probability::" + label].tolist(),
        )
        roc.plot(
            curve["false_positive_rate"],
            curve["true_positive_rate"],
            label=f"{label} ({row.one_vs_rest_auc:.3f})",
            color=CATEGORICAL[i],
        )
    roc.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"])
    roc.set(
        title="Pooled out-of-fold ROC", xlabel="False positive rate", ylabel="True positive rate"
    )
    roc.legend(loc="lower right", frameon=False)
    values = tables["confusion"].iloc[:, 1:].to_numpy(dtype=int)
    counts.imshow(values, cmap=SEQUENTIAL, vmin=0)
    ticks = range(len(CLASSES))
    counts.set_xticks(ticks, CLASSES)
    counts.set_yticks(ticks, CLASSES)
    counts.set(title="Patient counts", xlabel="Predicted class", ylabel="Observed class")
    for pos in np.ndindex(values.shape):
        count = values[pos]
        counts.text(
            pos[1],
            pos[0],
            str(count),
            ha="center",
            va="center",
            color="white" if count > values.max() * 0.55 else COLORS["ink"],
        )
    return figure


def _validate(cohort, output):
    frame = cohort.data
    if not frame.patient_id.is_unique or set(frame.fold) != {1, 2, 3, 4, 5}:
        raise ValueError("The study needs exactly five disjoint patient groups.")
    if any(set(g.outcome) != set(CLASSES) for _, g in frame.groupby("fold")):
        raise ValueError("Each outer fold requires all three classes.")
    with new_directory(output) as stage:
        # Full models and patient-level rows are for controlled local use only.
        (stage / ".gitignore").write_text("*\n", encoding="ascii")
        frame.to_csv(stage / "patients.csv", index=False)
        forecast = []
        check = []
        chosen: list[dict[str, object]] = []
        for fold in range(1, 6):
            part, selected, error = _run_fold(frame, cohort.features, fold, stage / f"fold-{fold}")
            forecast.append(part)
            check.append(
                dict(
                    fold=fold,
                    development=len(frame) - len(part),
                    held_out=len(part),
                    replay_error=error,
                )
            )
            chosen.extend(dict(fold=fold, feature=name) for name in selected)
        predictions = pd.concat(forecast, ignore_index=True)
        if not predictions.patient_id.is_unique or set(predictions.patient_id) != set(
            frame.patient_id
        ):
            raise RuntimeError("Each patient must have exactly one held-out prediction.")
        predictions.to_csv(stage / "predictions.csv", index=False)
        tables = _aggregate(predictions)
        tables.update(
            patient_flow=cohort.flow,
            model_replay=pd.DataFrame(check),
            selected_features=pd.DataFrame(chosen),
        )
        figures = {"Patient validation": _figure(predictions, tables)}
        summary = dict(
            **cohort.summary,
            package_version=__version__,
            backend=backend_info(),
            scope="Patient-level internal cross-validation with supplied outer folds",
            selection="Largest ROI fraction per patient, then smallest source ordinal",
            physical_units="unknown",
            features=list(cohort.features),
            extraction=CONFIG,
            families=list(FAMILIES),
            learning=dict(
                model="multinomial LR",
                l2_lambda=0.01,
                selection="mrmr",
                top_k=8,
                development_folds=3,
                scale="standard",
                seed=42,
            ),
            verified_rows=len(predictions),
            maximum_error=max(x["replay_error"] for x in check),
        )
        write_json(stage / "summary.json", summary)
        report.export(
            tables,
            stage / "report",
            figures=figures,
            title="Brain MRI · Internal validation",
            formats=("html", "pdf"),
            dpi=160,
        )
        (stage / "index.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            "<title>Brain MRI</title><style>body{max-width:60rem;margin:auto;padding:3vw;"
            "font:17px/1.7 system-ui;color:#203342}a{color:#176b75}img{max-width:100%}</style>"
            "<h1>Brain MRI · Internal validation</h1>"
            f"<p>{len(predictions)} patients. Five folds. One held-out prediction each.</p>"
            "<p>Highest ROI fraction per patient. Two-dimensional texture and intensity only. "
            "No external clinical validation.</p>"
            '<p><a href="report/index.html">Tables and figures</a> · '
            '<a href="report/report.pdf">PDF</a> · <a href="summary.json">Protocol</a></p>'
            '<img src="report/figures/figure-01.png" alt="ROC and patient counts">'
            "<p>Keep all patient tables and models local.</p></html>",
            encoding="utf8",
        )
    return BrainMRIResult(Path(output).resolve(), summary, tables, figures)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Local Figshare 1512427 v8 files"
    )
    parser.add_argument("--output", type=Path, required=True, help="New private output directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output directory.")
    result = load(args.data_dir).validate(args.output)
    print(result.metrics.to_string(index=False))
    print("Verified patient predictions", result.summary["verified_rows"])
