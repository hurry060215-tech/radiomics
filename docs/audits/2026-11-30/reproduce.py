"""Print the five research-workflow observations in the 2026-11-30 audit.

Run with the native wheel, reference dependencies and pytest available. The
fixtures are synthetic. The supplied checkout provides its NIfTI test writer
and its documented file-driven training entry point. Outputs are temporary.
"""

import argparse
import json
import runpy
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import ov_radiomics as rad


def roi_selection(repo, output):
    write_nifti = runpy.run_path(str(repo / "tests/test_native_extraction.py"))["write_nifti"]
    write_nifti(output / "image.nii", [10, 10, 20, 20, 0, 0])
    write_nifti(output / "mask.nii", [1, 1, 2, 2, 0, 0])
    cohort = output / "cohort.csv"
    cohort.write_text("sample_id,patient_id,image,mask\nS,P,image.nii,mask.nii\n", encoding="utf-8")
    samples = rad.read_cohort(cohort)
    extraction = dict(
        profile="python_golden_v1",
        discretization=dict(method="fixed_width", width=1),
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=0,
    )
    config = dict(extraction=extraction, labels=[1], preparation=[])
    for options in (dict(bin_width=1), dict(params=config)):
        result = rad.extract(samples, backend="rust", roi_label=2, **options)
        quality = result.config["records"][0]["quality"]
        labels = [item["message"] for item in quality if item["code"] == "effective_roi_labels"]
        print("batch ROI 2", list(options), result.features.original_firstorder_Mean.item(), labels)
    image = rad.image.from_array(
        np.array([[90.0, 90.0], [12.0, 12.0]]), affine=np.eye(4), spatial_unit="mm"
    )
    mask = rad.mask.from_array(np.array([[0, 0], [1, 1]]), geometry=image.geometry)
    sample = rad.ImageSample(dict(sample_id="S", patient_id="P"), image, mask)
    for label in (1, 0):
        result = sample.extract(extraction, roi_label=label, families=["firstorder", "shape_basic"])
        print("single ROI", label, result.features.original_firstorder_Mean.item())


def oblique_geometry(repo, output):
    write_nifti = runpy.run_path(str(repo / "tests/test_native_extraction.py"))["write_nifti"]
    x, y, z = np.deg2rad([11, 27, 43])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    rotation = rz @ ry @ rx
    path = output / "oblique.nii"
    write_nifti(path, list(range(1, 9)), shape=(2, 2, 2))
    header = bytearray(path.read_bytes())
    struct.pack_into("<8f", header, 76, *([1.0] * 8))  # NIfTI-1 pixdim
    for row in range(3):
        struct.pack_into("<4f", header, 280 + row * 16, *rotation[row], 0.0)  # srow_x/y/z
    path.write_bytes(header)
    image = rad.image.read_nifti(path)
    axes = np.array(image.geometry["affine"])[:3, :3]
    normalized = axes / np.linalg.norm(axes, axis=0)
    print("sform orthogonality residual", np.max(np.abs(normalized.T @ normalized - np.eye(3))))
    print("geometry diagnostics", [item["code"] for item in image.geometry["diagnostics"]])
    binary = np.zeros((2, 2, 2), dtype=np.uint32)
    binary[0, 0, 0] = 1
    mask = rad.mask.from_array(binary, geometry=image.geometry)
    for name, operation in [
        ("resample_spacing", lambda: rad.image.resample_spacing(image, [1, 1, 1])),
        ("peritumoral_ring", lambda: rad.mask.peritumoral_ring(mask, outer_mm=1)),
    ]:
        try:
            operation()
        except ValueError as error:
            print(name, str(error))
        else:
            print(name, "accepted")


def legacy_split():
    frame = pd.DataFrame(
        dict(ID=f"s{p}-{j}", patient_id=f"p{p}", target=p % 2, signal=(p % 2) * 0.1 + p / 100)
        for p in range(30)
        for j in (0, 1)
    )
    split = rad.split_data(frame, "target", test_size=0.3, random_state=14)
    fit = rad.train_models(split, "target", ["signal"], models=["LR"], cv=3, random_state=14)
    joined = fit.oof_predictions.merge(split[["ID", "patient_id"]], on="ID")
    for name, counts in (
        ("train/test", split.groupby("patient_id").group.nunique()),
        ("OOF folds", joined.groupby("patient_id").fold.nunique()),
    ):
        print(name, "patients crossing partitions", int((counts > 1).sum()), "/", len(counts))


def patient_weighting():
    records = []
    for patient in range(30):
        outcome = float(patient - 10)
        for slide, tiles, delta in [("A", 4, 0), ("B", 1, 10 if patient % 2 else -10)]:
            for tile in range(tiles):
                records.append(
                    dict(
                        ID=f"P{patient}-{slide}-T{tile}",
                        patient_id=f"P{patient}",
                        slide_id=f"P{patient}-{slide}",
                        group="train",
                        outcome=outcome,
                        x=outcome + delta,
                    )
                )
    frame = pd.DataFrame(records)
    fit = rad.train_models(
        frame,
        "outcome",
        ["x"],
        backend="rust",
        task="regression",
        models=["Ridge"],
        cv=3,
        inner_cv=2,
        fit_unit="tile",
        scoring_unit="patient",
    )
    oof = fit.oof_predictions
    patient_oof = (
        rad.PredictionTable(fit.to_dict()["models"][0]["oof"]).aggregate_patients().dataframe
    )
    truth = frame.drop_duplicates("patient_id").set_index("patient_id").outcome

    def rmse(values):
        return float(np.sqrt(np.mean((values - truth.loc[values.index]) ** 2)))

    print("fold / CV RMSE / tile-weighted RMSE / slide-weighted RMSE")
    for row in fit.cv_results.itertuples():
        by_tile = oof.loc[oof.fold == row.fold].groupby("patient_id").prediction.mean()
        by_slide = patient_oof.loc[patient_oof.fold == row.fold].set_index("patient_id").prediction
        print(row.fold, round(row.rmse, 6), round(rmse(by_tile), 6), round(rmse(by_slide), 6))


def external_prediction(repo, output):
    frame = pd.DataFrame(
        dict(
            ID=f"s{p}-{j}",
            patient_id=f"p{p}",
            group="train" if p < 24 else "test",
            target="positive" if p % 2 else "negative",
            x=(p % 2) * 0.1 + p / 100 + j / 50,
        )
        for p in range(30)
        for j in (0, 1)
    )
    frame.to_csv(output / "study.csv", index=False)
    frame.loc[frame.group.eq("train")].drop(columns="target").head(4).to_csv(
        output / "copy.csv", index=False
    )
    roles = dict(
        schema_version=1,
        id_column="ID",
        patient_column="patient_id",
        cohort_column="group",
        numeric_features=["x"],
        categorical_features=[],
    )
    for table, outcome in [("study", "target"), ("copy", None)]:
        spec = dict(roles, table=table + ".csv", outcome_column=outcome)
        (output / (table + ".json")).write_text(json.dumps(spec), encoding="utf-8")
    export = output / "model"
    subprocess.run(
        [
            sys.executable,
            str(repo / "examples/real/train_table.py"),
            "train",
            "--study",
            str(output / "study.json"),
            "--task",
            "binary",
            "--classes",
            "negative",
            "positive",
            "--models",
            "LR",
            "--predict-study",
            str(output / "copy.json"),
            "--output",
            str(export),
        ],
        check=True,
    )
    rows = pd.read_csv(export / "external-predictions.csv")
    print("external file", rows.groupby(["group", "prediction_type"]).size().to_dict())
    bundle = json.loads((export / "best-model.rad").read_bytes())
    plan = bundle["manifest"]["training_configuration"]["split_plan"]
    print(
        "patient_classes",
        "patient_classes" in plan,
        "sample_patients",
        "sample_patients" in plan,
        "fitted.training_samples",
        "training_samples" in bundle["fitted"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument(
        "--case",
        choices=["all", "roi", "geometry", "legacy", "pathology", "external"],
        default="all",
    )
    args = parser.parse_args()
    print("loaded", rad.__file__, rad.backend_info(), flush=True)
    with tempfile.TemporaryDirectory(prefix="radiomics-review-") as tempdir:
        folder = Path(tempdir)
        if args.case in ("all", "roi"):
            roi_selection(args.repo.resolve(), folder)
        if args.case in ("all", "geometry"):
            oblique_geometry(args.repo.resolve(), folder)
        if args.case in ("all", "legacy"):
            legacy_split()
        if args.case in ("all", "pathology"):
            patient_weighting()
        if args.case in ("all", "external"):
            external_prediction(args.repo.resolve(), folder)
