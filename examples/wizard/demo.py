"""Generate the local wizard demonstration and report from the normal file-based workflows."""

import argparse
import csv
import html
import json
import struct
import sys
from pathlib import Path
from string import Template
from urllib.parse import quote

SEED = 20261202
TRAIN = 48
HOLDOUT = 16
SPACING = (1.0, 1.0, 1.5)
EXAMPLES = Path(__file__).resolve().parent.parent
REAL = EXAMPLES / "real"


def demo_commands(output_root):
    """Return independent argv lists; the runner owns the enclosing output directory."""
    root = Path(output_root).resolve()
    inputs, extraction, models = (root / name for name in ("inputs", "extraction", "models"))
    demo = Path(__file__).resolve()
    commands = [
        [demo, "generate", "--output", inputs],
        [
            REAL / "nifti_extract.py",
            "--cohort",
            inputs / "cohort.csv",
            "--bin-width",
            "5",
            "--features",
            "original107",
            "--preview-samples",
            "2",
            "--output",
            extraction,
        ],
        [
            REAL / "ct_clinical_fusion.py",
            "--labels",
            inputs / "labels.csv",
            "--clinical",
            inputs / "clinical.csv",
            "--features",
            extraction / "extraction" / "features.csv",
            "--output",
            models,
        ],
        [demo, "report", "--output", root / "report"],
    ]
    return [[sys.executable, *map(str, args)] for args in commands]


def write_nifti(path, values, *, is_mask):
    """Write a scalar 3D NIfTI-1 with native x/y/z spacing, mm units and a RAS sform."""
    import numpy as np

    shape = values.shape[::-1]
    dtype, code, bits = ("u1", 2, 8) if is_mask else ("<i2", 4, 16)
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *shape, 1, 1, 1, 1)
    struct.pack_into("<hh", header, 70, code, bits)
    struct.pack_into("<8f", header, 76, 1, *SPACING, 1, 1, 1, 1)
    struct.pack_into("<ff", header, 108, 352, 1)
    header[123] = 2
    struct.pack_into("<h", header, 254, 1)
    for axis, step in enumerate(SPACING):
        row = [0, 0, 0, -step * (shape[axis] - 1) / 2]
        row[axis] = step
        struct.pack_into("<4f", header, 280 + 16 * axis, *row)
    header[344:348] = b"n+1\0"
    path.write_bytes(bytes(header) + np.asarray(values, dtype=dtype).tobytes(order="C"))


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(directory):
    import numpy as np

    directory.mkdir(parents=True, exist_ok=False)
    for name in ("images", "masks"):
        (directory / name).mkdir()
    z, y, x = np.indices((14, 20, 20))
    x, y, z = x - 9.5, y - 9.5, (z - 6.5) * SPACING[2]
    cohort, clinical, outcomes = [], [], []
    for i in range(TRAIN + HOLDOUT):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
        identifier = f"SYN-{i + 1:03d}"
        intensity, size, patient = rng.standard_normal(3)
        radius = 4 + 0.8 * np.tanh(size)
        cx, cy, cz = rng.uniform(-0.8, 0.8, 3)
        roi = ((x - cx) / radius) ** 2 + ((y - cy) / (0.83 * radius)) ** 2 + (
            (z - cz) / (1.12 * radius)
        ) ** 2 <= 1
        expected = np.where(roi, 52 + 8 * intensity, 21)
        image = np.rint(expected + rng.normal(0, 5, size=roi.shape))
        image_name = f"images/{identifier}.nii"
        mask_name = f"masks/{identifier}.nii"
        write_nifti(directory / image_name, image, is_mask=False)
        write_nifti(directory / mask_name, roi, is_mask=True)
        age = round(float(50 + 10 * patient + rng.normal(0, 2)), 1)
        bmi = round(float(24 + 2 * patient + rng.normal(0, 1)), 1)
        probability = 1 / (1 + np.exp(-(-0.25 + intensity + 0.35 * size + 0.8 * patient)))
        outcome = int(rng.random() < probability)
        cohort.append(
            dict(
                sample_id=identifier,
                patient_id=identifier,
                image=image_name,
                mask=mask_name,
                roi_label=1,
            )
        )
        clinical.append(dict(ID=identifier, age=age, BMI=bmi))
        outcomes.append(dict(ID=identifier, label=outcome, group="train" if i < TRAIN else "val"))
    write_table(directory / "cohort.csv", cohort)
    write_table(directory / "clinical.csv", clinical)
    write_table(directory / "labels.csv", outcomes)
    protocol = dict(
        source="synthetic",
        seed=SEED,
        train=TRAIN,
        val=HOLDOUT,
        spacing_xyz_mm=SPACING,
        roi_label=1,
        profile="python_original_v1",
        bin_width=5,
    )
    (directory / "generation.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(
        f"Created {len(cohort)} synthetic 3D image/ROI pairs, participant labels and clinical CSVs."
    )


def report(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    import ov_radiomics as rad

    root = directory.parent
    labels = pd.read_csv(root / "inputs" / "labels.csv", dtype={"ID": str})
    models = root / "models"
    scores = pd.read_csv(models / "holdout-predictions.csv", dtype={"ID": str})
    metrics = pd.read_csv(models / "holdout-metrics.csv").set_index("view")
    if not metrics.index.is_unique:
        raise ValueError("Each holdout view must have a single metric row.")
    extraction = root / "extraction"
    provenance = json.loads((extraction / "provenance.json").read_text(encoding="utf-8"))
    protocols = json.loads((models / "protocol.json").read_text(encoding="utf-8"))
    wide = scores.pivot(index="ID", columns="view", values="probability")
    truth = labels.loc[labels.group.eq("val")].set_index("ID").label
    if not truth.index.is_unique:
        raise ValueError("The holdout must contain one outcome per ID.")
    views = {"image": "影像", "clinical": "临床", "fusion": "联合"}
    if (
        set(wide.index) != set(truth.index)
        or set(wide) != set(views)
        or wide.isna().any().any()
        or provenance["failed_samples"]
        or provenance["feature_count"] != 107
    ):
        raise ValueError(
            "The demo report requires 107 successful features and all three holdout views."
        )
    outcomes = truth.reindex(wide.index)
    directory.mkdir(parents=True, exist_ok=False)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    rad.plot_roc(
        outcomes,
        {k.title(): wide[k] for k in views},
        ax=ax,
        title="Synthetic holdout",
        backend="rust",
    )
    fig.tight_layout()
    fig.savefig(directory / "roc.png", dpi=150)
    plt.close(fig)
    rows = []
    for key, title in views.items():
        row = metrics.loc[key]
        threshold = float(protocols["threshold"])
        detected = int((wide[key].ge(threshold) & outcomes.eq(1)).sum())
        rows.append(
            f"<tr><th>{title}</th><td>{row.auc:.3f}</td><td>{row.brier:.3f}</td>"
            f"<td>{detected} / {int(outcomes.sum())}</td></tr>"
        )
    previews = sorted((extraction / "preview").glob("*.png"))
    if not previews:
        raise ValueError("Expected at least one successful image and ROI preview.")
    preview = "../extraction/preview/" + quote(previews[0].name)
    feature_labels = "、".join(
        html.escape(n.removeprefix("original_")) for n in protocols["image_features"]
    )
    page = Template(Path(__file__).with_name("demo-report.html").read_text(encoding="utf-8"))
    page = page.substitute(
        train=int(labels.group.eq("train").sum()),
        holdout=len(truth),
        positive=int(truth.sum()),
        preview=preview,
        feature_count=provenance["feature_count"],
        features=feature_labels,
        threshold=f"{threshold:g}",
        metric_rows="".join(rows),
    )
    (directory / "index.html").write_text(page, encoding="utf-8")
    print(f"Report: {directory / 'index.html'}")


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "report"])
    parser.add_argument("--output", type=Path, required=True, help="New stage directory")
    args = parser.parse_args()
    {"generate": generate, "report": report}[args.stage](args.output.resolve())
