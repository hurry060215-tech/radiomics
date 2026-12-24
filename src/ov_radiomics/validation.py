"""Freeze unlabeled external patient predictions, then score independently supplied outcomes."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import NormalDist
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd

import ov_radiomics as rad

_Path = Union[str, os.PathLike[str]]

PREDICTION_FILES = {
    "predictions.csv",
    "input-report.json",
    "source-manifest.json",
    "patient-flow.json",
}
EVALUATION_FILES = {
    "labels.csv",
    "metrics.json",
    "calibration-overall.png",
    "calibration-by-center.pdf",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: _Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encoded(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf8")


def csv_bytes(frame: pd.DataFrame) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(frame.columns)
    writer.writerows(frame.itertuples(index=False, name=None))
    return stream.getvalue().encode("utf8")


def publish(directory, files, lock_name, metadata):
    directory = Path(directory).absolute()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    lock = encoded(dict(metadata, files={name: sha(data) for name, data in files.items()}))
    with tempfile.TemporaryDirectory(dir=directory.parent) as stage:
        staged = Path(stage) / "result"
        staged.mkdir()
        for name, data in files.items():
            (staged / name).write_bytes(data)
        (staged / lock_name).write_bytes(lock)
        if directory.exists():
            raise FileExistsError(directory)
        os.rename(staged, directory)
    return sha(lock)


def verified(directory, name, anchor, required, kind):
    """Use an independently retained digest, never a checksum obtained from inside the run."""
    directory = Path(directory)
    raw = (directory / name).read_bytes()
    if sha(raw) != anchor:
        raise ValueError(f"Externally retained SHA-256 differs from {name}.")
    lock = json.loads(raw)
    if (
        lock.get("schema_version") != 1
        or lock.get("kind") != kind
        or set(lock["files"]) != required
    ):
        raise ValueError(f"Unexpected archive schema or file set in {name}.")
    data = {}
    for item, digest in lock["files"].items():
        data[item] = (directory / item).read_bytes()
        if sha(data[item]) != digest:
            raise ValueError(f"Locked file bytes changed: {item}.")
    return lock, data


def model_inputs(model):
    payload = model.to_dict()
    if isinstance(model, rad.InferenceBundle):
        inner = payload["model"]
        fusion = model.is_fusion
        pipelines = (
            {c["name"]: c["pipeline"] for c in inner["components"]}
            if fusion
            else {"pipeline": inner["pipeline"]}
        )
        # New transfers omit source extrema. Keep a row for every numeric
        # predictor even when a historical package has no reference entry.
        stats = {
            n: {
                feature["name"]: p["numeric_reference"].get(feature["name"], {})
                for feature in p["numeric"]
            }
            for n, p in pipelines.items()
        }
        return (
            fusion,
            stats,
            "Verify patient independence at the source site. The inference package has no roster.",
        )
    fusion = payload["manifest"]["training_configuration"]["model_kind"] == "fusion"
    models = (
        {c["name"]: c["model"] for c in payload["fitted"]["components"]}
        if fusion
        else {"pipeline": payload}
    )
    stats = {}
    for name, component in models.items():
        references = (
            component["manifest"]["training_configuration"]
            .get("numeric_training_reference", {})
            .copy()
        )
        for state in component["fitted"]["preprocessing"]["numeric"]:
            references.setdefault(
                state["name"],
                dict(min=state["minimum"], max=state["maximum"], observed=None, missing=None),
            )
        stats[name] = references
    return (
        fusion,
        stats,
        "Native prediction checks supplied patient identities against the stored cohorts.",
    )


def study_inputs(path, fusion, names):
    spec = json.loads(path.read_text(encoding="utf8"))
    if not fusion:
        return {"pipeline": path}
    if spec.get("schema_version") != 1 or set(spec.get("components", {})) != set(names):
        raise ValueError(
            "Fusion study file must declare the exact named component StudyTableSpec files."
        )
    return {n: path.parent / f for n, f in spec["components"].items()}


def source_files(path):
    spec = json.loads(path.read_text(encoding="utf8"))
    if "outcome_column" not in spec or spec["outcome_column"] is not None:
        raise ValueError("Blind study must declare outcome_column=null.")
    if not isinstance(spec.get("numeric_features"), list) or not isinstance(
        spec.get("categorical_features"), list
    ):
        raise ValueError(
            "Supply explicit numeric_features and categorical_features for blind validation."
        )
    if not spec.get("id_column") or not spec.get("patient_column"):
        raise ValueError("Supply explicit id_column and patient_column.")
    paths = {"study_spec": path}
    for role in ("table", "metadata", "clinical", "feature_manifest"):
        if spec.get(role):
            paths[role] = path.parent / spec[role]
    return paths


def numeric_drift(frame, references):
    report = {}
    for name, ref in references.items():
        if name not in frame:
            continue
        values = pd.to_numeric(frame[name], errors="raise").dropna()
        lo, hi = ref.get("min"), ref.get("max")
        observed, missing = ref.get("observed"), ref.get("missing")
        outside = None if lo is None or hi is None else int(((values < lo) | (values > hi)).sum())
        external_range: list[Optional[float]] = (
            [float(values.min()), float(values.max())] if len(values) else [None, None]
        )
        report[name] = dict(
            training_range=[lo, hi],
            training_range_status="not_verified" if outside is None else "available",
            training_missing_rate=(
                missing / (missing + observed)
                if missing is not None and observed is not None and missing + observed
                else None
            ),
            external_missing=int(len(frame) - len(values)),
            external_missing_rate=float(1 - len(values) / len(frame)),
            external_range=external_range,
            outside_training_range=outside,
            outside_training_range_fraction=None
            if outside is None or not len(values)
            else outside / len(values),
        )
    return report


def linkage_report(development, external, patients):
    if development is None and external is None:
        return {"status": "not_verified", "reason": "No shared-key rosters supplied."}, {}
    if development is None or external is None:
        raise ValueError("Provide both development and external shared-key rosters.")

    def read(path, columns):
        contents = Path(path).read_bytes()
        rows = csv.reader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
        if next(rows, None) != columns:
            raise ValueError(f"Expected shared-key header: {','.join(columns)}.")
        values = list(rows)
        if not values or any(
            len(row) != len(columns) or any(not v.strip() or v.strip() != v for v in row)
            for row in values
        ):
            raise ValueError("Shared-key rosters require complete single-valued identifiers.")
        result = pd.DataFrame(values, columns=columns)
        if any(result[c].duplicated().any() for c in columns):
            raise ValueError("Duplicate identity or shared key in linkage roster.")
        return result, sha(contents)

    train, train_sha = read(development, ["study_key"])
    site, site_sha = read(external, ["ID", "study_key"])
    if set(site.ID) != set(patients):
        raise ValueError("External linkage IDs must exactly cover the incoming patients.")
    overlap = set(train.study_key) & set(site.study_key)
    if overlap:
        raise ValueError(
            f"Shared-key overlap with the development roster: {len(overlap)} patients."
        )
    return (
        dict(
            status="no_overlap_in_supplied_rosters",
            development_keys=len(train),
            external_keys=len(site),
            overlap=0,
            scope="Sites must confirm roster completeness and validity of the shared keys.",
        ),
        dict(development=train_sha, external=site_sha),
    )


def predict(args):
    path = args.model.resolve()
    model_bytes = path.read_bytes()
    model_sha = sha(model_bytes)
    raw_model = json.loads(model_bytes)
    model = (
        rad.InferenceBundle(raw_model)
        if raw_model.get("format") == "radiomics.external-inference"
        else rad.ModelBundle(raw_model)
    )
    manifest = model.manifest
    if manifest["task"] != "binary":
        raise ValueError("This validation report requires a binary probability model.")
    classes = manifest["classes"]
    threshold = manifest["threshold"]
    fusion, references, independence = model_inputs(model)
    data = {}
    before = {}
    paths = {}
    drift = {}
    flow = {}
    centers: dict[str, tuple[str, str]] = {}
    paths["input"] = args.study.resolve()
    before["input"] = file_sha(paths["input"])
    for name, spec_path in study_inputs(paths["input"], fusion, references).items():
        component_files = source_files(spec_path)
        for role, p in component_files.items():
            key = f"{name}/{role}"
            paths[key] = p
            before[key] = file_sha(p)
        loaded = rad.read_study(spec_path, task="binary")
        canonical = loaded.to_dict()["data"]
        frame = loaded.dataframe
        if canonical["outcome"]["task"] != "unlabeled" or any(
            x in ("train", "test") for x in canonical["cohorts"]
        ):
            raise ValueError("Blinded input must contain only unlabeled, named external cohorts.")
        if not len(frame):
            raise ValueError("Blinded study input is empty.")
        for meta, cohort in zip(canonical["samples"], canonical["cohorts"]):
            label = meta.get("center") or cohort
            old = centers.setdefault(meta["patient_id"], (label, cohort))
            if old != (label, cohort):
                raise ValueError(
                    "A patient has conflicting center or cohort identities across study rows."
                )
        data[name] = canonical
        drift[name] = numeric_drift(frame, references[name])
        flow[name] = dict(rows=len(frame), patients=int(frame.patient_id.nunique()))
    linkage, linkage_sha = linkage_report(
        getattr(args, "development_linkage", None), getattr(args, "external_linkage", None), centers
    )
    result = model.predict_study(data if fusion else data["pipeline"])
    tc = result.input_protocol_report
    patients = result if result.prediction_unit == "patient" else result.aggregate_patients()
    scored = patients.dataframe
    if scored.patient_id.duplicated().any() or not scored.prediction_type.eq("external").all():
        raise ValueError("Expected exactly one genuinely external prediction per patient.")
    scored = pd.DataFrame(
        {
            "ID": scored.patient_id,
            "cohort": scored.group,
            "center": [centers[p][0] for p in scored.patient_id],
            "probability": scored.probability,
        }
    )
    for key, p in paths.items():
        if file_sha(p) != before[key]:
            raise ValueError(f"Source changed during prediction: {key}")
    if file_sha(path) != model_sha:
        raise ValueError("Model file changed during prediction.")
    probabilities = {}
    for center, rows in scored.groupby("center"):
        q = rows.probability.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
        probabilities[str(center)] = dict(
            patients=len(rows),
            min_q25_median_q75_max=q,
            mean=float(rows.probability.mean()),
            at_or_above_threshold=int((rows.probability >= threshold).sum()),
        )
    files = {
        "input-report.json": encoded(
            dict(
                protocol=tc,
                numeric_drift=drift,
                probabilities_by_center=probabilities,
                independence=independence,
                shared_key_linkage=linkage,
            )
        ),
        "source-manifest.json": encoded(
            dict(model_sha256=model_sha, input_sha256=before, linkage_sha256=linkage_sha)
        ),
        "patient-flow.json": encoded(dict(components=flow, patient_predictions=len(scored))),
        "predictions.csv": csv_bytes(scored),
    }
    return publish(
        args.output,
        files,
        "prediction-lock.json",
        dict(
            kind="blinded_patient_predictions",
            schema_version=1,
            study_type=args.study_type,
            task="binary",
            classes=classes,
            positive_class=classes[1],
            threshold=threshold,
            model_sha256=model_sha,
            fit_performed=False,
        ),
    )


def wilson(events: int, n: int) -> list[Optional[float]]:
    if not n:
        return [None, None]
    z = NormalDist().inv_cdf(0.975)
    p = events / n
    den = 1 + z * z / n
    m = (p + z * z / (2 * n)) / den
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, m - d), min(1.0, m + d)]


def score(rows, classes, threshold):
    selected = rows[rows.target != ""]
    n = len(selected)
    y = selected.target.eq(classes[1]).to_numpy(dtype=int)
    p = selected.probability.to_numpy(dtype=float)
    pos = int(y.sum())
    neg = n - pos
    result: dict[str, object] = dict(
        predicted=len(rows),
        scored=n,
        missing_labels=len(rows) - n,
        events=pos,
        auc=None,
        auc_delong_95=[None, None],
    )
    if not n:
        return dict(result, status="no_observed_outcomes")
    if pos and neg:
        m = rad.binary_metrics(
            y,
            p,
            threshold=threshold,
            ci_method="delong" if min(pos, neg) >= 2 else None,
            backend="rust",
        )
        result["auc"] = float(m.auc)
        if np.isfinite([m.ci_low, m.ci_high]).all():
            result["auc_delong_95"] = [float(m.ci_low), float(m.ci_high)]
    pred = p >= threshold
    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    bins = np.minimum((5 * p).astype(int), 4)
    cal = []
    for i in range(5):
        mask = bins == i
        num = int(mask.sum())
        e = int(y[mask].sum())
        cal.append(
            dict(
                lower=i / 5,
                upper=(i + 1) / 5,
                n=num,
                events=e,
                mean_predicted=float(p[mask].mean()) if num else None,
                observed=e / num if num else None,
                observed_wilson95=wilson(e, num),
            )
        )
    return dict(
        result,
        status="evaluated" if pos and neg else "single_observed_class",
        brier=float(np.mean((p - y) ** 2)),
        log_loss=float(
            -np.mean(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1)))
        ),
        sensitivity=tp / pos if pos else None,
        specificity=tn / neg if neg else None,
        confusion=dict(TP=tp, TN=tn, FP=neg - tn, FN=pos - tp),
        mean_predicted=float(p.mean()),
        observed_prevalence=pos / n,
        calibration=cal,
    )


def evaluate(args):
    lock, files = verified(
        args.run,
        "prediction-lock.json",
        args.expected_lock_sha256,
        PREDICTION_FILES,
        "blinded_patient_predictions",
    )
    raw = args.labels.read_bytes()
    if args.expected_labels_sha256 and sha(raw) != args.expected_labels_sha256:
        raise ValueError("The received labels differ from their supplied checksum.")
    source = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if next(source, None) != ["ID", "target"]:
        raise ValueError("The labels CSV header must be ID,target.")
    labels = list(source)
    if any(len(row) != 2 for row in labels):
        raise ValueError("Each label record requires exactly ID,target.")
    labels = pd.DataFrame(labels, columns=["ID", "target"])
    preds = pd.read_csv(
        io.BytesIO(files["predictions.csv"]),
        dtype={"ID": str, "cohort": str, "center": str},
        converters={"probability": float},
        keep_default_na=False,
    )
    if (
        labels.ID.str.strip().eq("").any()
        or labels.ID.duplicated().any()
        or set(labels.ID) != set(preds.ID)
    ):
        raise ValueError(
            "Label IDs must be unique and exactly match the locked patient prediction IDs."
        )
    if not set(labels.target) <= set(lock["classes"]) | {""}:
        raise ValueError("Unexpected outcome class.")
    joined = preds.merge(labels, on="ID", validate="one_to_one")

    def report(rows):
        return score(rows, lock["classes"], lock["threshold"])

    metrics = dict(
        study_type=lock["study_type"],
        model_sha256=lock["model_sha256"],
        threshold=lock["threshold"],
        positive_class=lock["positive_class"],
        overall=report(joined),
        by_center={str(n): report(g) for n, g in joined.groupby("center")},
    )
    return publish(
        args.output,
        {"labels.csv": raw, "metrics.json": encoded(metrics), **calibration_figures(metrics)},
        "evaluation-lock.json",
        dict(
            kind="patient_evaluation",
            schema_version=1,
            prediction_lock_sha256=args.expected_lock_sha256,
        ),
    )


def calibration_figures(metrics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    from ov_radiomics.plot_style import COLORS, style_axes

    def figure(data, title):
        fig = Figure(figsize=(5.4, 5.1), constrained_layout=True)
        FigureCanvasAgg(fig)
        ax = style_axes(fig.subplots())
        ax.plot([0, 1], [0, 1], "--", color=COLORS["neutral"], lw=1)
        for entry in data.get("calibration", []):
            if not entry["n"]:
                continue
            x = entry["mean_predicted"]
            y = entry["observed"]
            lo, hi = entry["observed_wilson95"]
            ax.errorbar(
                x,
                y,
                yerr=[[max(0, y - lo)], [max(0, hi - y)]],
                fmt="o",
                capsize=4,
                color=COLORS["primary"],
            )
            ax.annotate(
                f"n={entry['n']}",
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
                color=COLORS["ink"],
            )
        if not data["scored"]:
            ax.text(
                0.5,
                0.55,
                "No observed outcomes",
                ha="center",
                transform=ax.transAxes,
                color=COLORS["ink"],
            )
        fig.suptitle(title, wrap=True, color=COLORS["ink"])
        ax.set(
            xlim=(-0.03, 1.03),
            ylim=(-0.03, 1.03),
            xlabel="Mean predicted probability",
            ylabel="Observed event fraction",
            title=(
                f"{data['scored']} scored / {data['predicted']} predicted · {data['events']} events"
            ),
        )
        return fig

    png = io.BytesIO()
    figure(metrics["overall"], "Overall calibration · 95% Wilson intervals").savefig(
        png, format="png", dpi=150
    )
    pdf = io.BytesIO()
    with PdfPages(pdf, metadata={"CreationDate": None, "ModDate": None}) as pages:
        for center, data in metrics["by_center"].items():
            pages.savefig(figure(data, f"{center} · 95% Wilson intervals"))
    return {"calibration-overall.png": png.getvalue(), "calibration-by-center.pdf": pdf.getvalue()}


def verify(args):
    elock, _ = verified(
        args.evaluation,
        "evaluation-lock.json",
        args.expected_evaluation_sha256,
        EVALUATION_FILES,
        "patient_evaluation",
    )
    verified(
        args.run,
        "prediction-lock.json",
        elock["prediction_lock_sha256"],
        PREDICTION_FILES,
        "blinded_patient_predictions",
    )
    return dict(
        status="verified",
        prediction_lock_sha256=elock["prediction_lock_sha256"],
        evaluation_lock_sha256=args.expected_evaluation_sha256,
    )


def freeze(
    model: _Path,
    study: _Path,
    output: _Path,
    *,
    study_type: Literal["synthetic", "retrospective_temporal", "independent_site"],
    development_linkage: Optional[_Path] = None,
    external_linkage: Optional[_Path] = None,
) -> str:
    """Lock predictions before labels are available and return the independent SHA-256 anchor."""
    if study_type not in ("synthetic", "retrospective_temporal", "independent_site"):
        raise ValueError("Declare the external validation design.")
    return predict(
        argparse.Namespace(
            model=Path(model),
            study=Path(study),
            output=Path(output),
            study_type=study_type,
            development_linkage=Path(development_linkage) if development_linkage else None,
            external_linkage=Path(external_linkage) if external_linkage else None,
        )
    )


def score_site(
    run: _Path,
    labels: _Path,
    output: _Path,
    *,
    expected_lock_sha256: str,
    expected_labels_sha256: Optional[str] = None,
) -> str:
    """Verify a retained prediction digest before joining one outcome per patient."""
    return evaluate(
        argparse.Namespace(
            run=Path(run),
            labels=Path(labels),
            output=Path(output),
            expected_lock_sha256=expected_lock_sha256,
            expected_labels_sha256=expected_labels_sha256,
        )
    )


def verify_archive(
    run: _Path, evaluation: _Path, *, expected_evaluation_sha256: str
) -> dict[str, str]:
    """Recheck both linked archives against the independently retained evaluation digest."""
    return verify(
        argparse.Namespace(
            run=Path(run),
            evaluation=Path(evaluation),
            expected_evaluation_sha256=expected_evaluation_sha256,
        )
    )


def main(argv=None, *, templates=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--development-linkage",
        type=Path,
        help="Authorized development roster with a study_key column.",
    )
    p.add_argument(
        "--external-linkage",
        type=Path,
        help="Authorized incoming roster with ID,study_key columns in the same linkage namespace.",
    )
    p.add_argument(
        "--study-type",
        choices=["synthetic", "retrospective_temporal", "independent_site"],
        required=True,
    )
    e = sub.add_parser("evaluate")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--labels", type=Path, required=True)
    e.add_argument("--expected-lock-sha256", required=True)
    e.add_argument("--expected-labels-sha256")
    e.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--evaluation", type=Path, required=True)
    v.add_argument("--expected-evaluation-sha256", required=True)
    if templates is not None:
        t = sub.add_parser("templates")
        t.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = {"predict": predict, "evaluate": evaluate, "verify": verify, "templates": templates}[
        args.action
    ](args)
    if args.action != "verify":
        names = {
            "predict": "prediction-lock.json",
            "evaluate": "evaluation-lock.json",
            "templates": "template-manifest.json",
        }
        report = dict(output=str(args.output.absolute()), lock=names[args.action], sha256=report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
