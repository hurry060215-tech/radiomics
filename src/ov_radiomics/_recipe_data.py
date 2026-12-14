"""Independent synthetic inputs and keyed preparation for the public research examples."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets, image, mask
from ._region_io import samples_from
from ._types import ImageSample

NAMES = (
    "Single-center CT",
    "External validation",
    "Imaging and clinical fusion",
    "Multiclass classification",
    "Continuous outcomes",
    "Tumor and surrounding tissue",
    "Concentric physical rings",
    "Multiphase CT",
    "Multisequence MRI",
    "Longitudinal Delta",
    "Shared habitats",
    "Intratumoral heterogeneity",
    "Cox survival",
    "Penalized survival",
    "Multicenter harmonization",
    "Incremental value and interpretation",
)
SEQUENCES = {
    8: ("arterial", "venous", "delayed"),
    9: ("T1", "T2", "ADC"),
    10: ("pre", "mid", "post"),
    13: (),
    14: (),
    15: (),
}
NOTES = {
    1: "Extract Original features and fit grouped classifiers using only development folds.",
    2: "Freeze site predictions before joining outcomes. Retain both digests separately.",
    3: "Use shared folds for imaging, clinical, joint and OOF stacking models.",
    4: "Evaluate one-vs-rest scores and independently refitted contrasts.",
    5: "Compare continuous predictions by outer-fold RMSE and inspect held-out residuals.",
    6: "Measure the lesion and the adjacent 0–3 mm annulus separately.",
    7: "Use disjoint 0–2, 2–4 and 4–6 mm shells. Review truncation at the image edge.",
    8: "Check alignment of arterial, venous and delayed CT phases before comparing signatures.",
    9: "Check MRI alignment and scale T1 and T2 in their ROIs. Retain quantitative ADC units.",
    10: "Pair visits by patient and lesion. Interpret only after the final measurement.",
    11: "Fit shared clusters only on development scans. Inspect occupancy and absent habitats.",
    12: "Measure spatial fragmentation at a fixed connectivity and compare with occupancy entropy.",
    13: "Inspect censoring and event counts before reading the fitted hazard ratios and PH tests.",
    14: "Repeat screening inside every fold. A zero-coefficient model remains a valid selection.",
    15: "Fit ComBat on a calibration subset. Apply frozen parameters to the other rows.",
    16: "Compare paired predictions and inspect held-out contributions on the same patients.",
}


@dataclass
class RecipeInputs:
    number: int
    data: pd.DataFrame
    images: dict = field(default_factory=dict)
    synthetic: bool = False
    seed: int = 42
    audit: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def title(self):
        return NAMES[self.number - 1]


def _simulate(number, seed):
    if number in (13, 14):
        data = datasets.survival()
        if number == 14:
            rng = np.random.default_rng(seed)
            for i in range(32):
                values = rng.normal(size=len(data))
                data[f"rad_{i:03}"] = values + (data.score * 0.55 if i < 5 else 0.0)
        return data, {}
    if number == 15:
        return datasets.multicenter(seed), {}
    rng = np.random.default_rng(seed)
    n = 64
    ids = [f"SIM-{i + 1:03d}" for i in range(n)]
    latent = rng.normal(size=(n, 4))
    age = (55 + 9 * latent[:, 1]).round()
    bmi = (24 + 2 * latent[:, 3]).round(1)
    eta = 0.65 * latent[:, 0] + 0.5 * latent[:, 1] + 0.32 * latent[:, 2] + rng.normal(size=n)
    split = np.where(np.arange(n) < 48, "train", "val")
    outcome = (eta > 0).astype(int)
    if number == 4:
        outcome = np.digitize(eta, [-0.5, 0.55])
    elif number == 5:
        outcome = 50 + 5 * eta
    data = pd.DataFrame(dict(patient_id=ids, age=age, BMI=bmi, outcome=outcome, split=split))
    if number == 2:
        data["center"] = np.where(split == "train", "A", np.where(np.arange(n) % 2 == 0, "B", "C"))
        data.loc[51, "outcome"] = np.nan
    data.attrs["ov_radiomics_synthetic"] = True
    z, y, x = np.indices((16, 24, 24))
    distance = (x - 11.5) ** 2 + 1.35 * (y - 11.5) ** 2 + ((z - 7.5) * 1.5) ** 2
    sequences = SEQUENCES.get(number, ("CT",))
    images = {key: [] for key in sequences}
    for i, key in enumerate(ids):
        density, clinical, size, extra = latent[i]
        radius = 4.5 + 0.7 * np.tanh(size)
        for j, seq in enumerate(sequences):
            followup = (j * 0.18 * np.tanh(extra + clinical)) if number == 10 else 0
            region = distance <= (radius * (1 + followup)) ** 2
            signal = 56 + 7 * density + 4 * j + 4 * j * extra + followup * 50
            field = 25 + 4 * np.tanh(size) * np.exp(-distance / 60)
            field = field + np.where(region, signal + 5 * np.sin(x + j + extra), 0)
            field = field + rng.normal(size=region.shape) * (3 + 0.5 * np.tanh(clinical))
            if seq == "ADC":
                field = field * 0.012
            volume = image.from_array(
                field, affine=np.diag([1.0, 1.0, 1.5, 1.0]), spatial_unit="mm"
            )
            metadata = dict(
                sample_id=f"{key}-{seq}",
                patient_id=key,
                lesion_id="L1",
                region="tumor",
                modality="MR" if number == 9 else "CT",
                timepoint=seq,
            )
            images[seq].append(
                ImageSample(metadata, volume, mask.from_array(region, geometry=volume.geometry))
            )
    return data, images


def patient_columns(number):
    if type(number) is not int or not 1 <= number <= len(NAMES):
        raise ValueError("Choose a recipe number between 1 and 16.")
    names = ["patient_id", "split"]
    names.extend(("duration", "event", "age") if number in (13, 14) else ("outcome",))
    if number in (2, 15):
        names.append("center")
    if number in (3, 16):
        names.extend(("age", "BMI"))
    if number == 13:
        names.append("score")
    if number == 15:
        names.extend(("age", "sex"))
    return names


def prepare(number, *, data=None, images=None, seed=42, max_header_drift_mm=0.0, synthetic=False):
    """Align an examination per patient per sequence. Mark any simulated inputs explicitly."""
    required = set(patient_columns(number))
    if type(synthetic) is not bool:
        raise ValueError("synthetic must be a boolean.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Choose a non-negative uint32 seed.")
    if data is None:
        if images is not None:
            raise ValueError("Supply the clinical/outcome table for your own scans.")
        data, images = _simulate(number, seed)
        return RecipeInputs(number, data, images, True, seed)
    if isinstance(data, (str, Path)):
        from .cohort import _frame

        data = _frame(data)
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("Supply a nonempty table with unique columns.")
    frame = data.copy()
    if synthetic:
        frame.attrs["ov_radiomics_synthetic"] = True
    if not required.issubset(frame):
        raise ValueError(f"Missing required columns: {sorted(required - set(frame))}.")
    from .cohort import _ids

    frame["patient_id"] = _ids(frame, "patient_id")
    if frame.patient_id.duplicated().any():
        raise ValueError("The recipes require one complete, unique row per patient.")
    if number in (2, 15):
        frame["center"] = _ids(frame, "center")
    if set(frame.split) != {"train", "val"}:
        raise ValueError("Map the development and validation groups to train and val first.")
    if number not in (4, 5, 13, 14):
        observed = pd.to_numeric(frame.outcome, errors="raise")
        if not observed.dropna().isin([0, 1]).all():
            raise ValueError("The binary templates use outcome 0 or 1.")
        frame["outcome"] = observed
    if number not in (2, 13, 14, 15) and frame.outcome.isna().any():
        raise ValueError("Resolve missing outcomes before the supervised comparison.")
    expected = SEQUENCES.get(number, ("CT",))
    if not isinstance(images, (dict, type(None))) or set(images or {}) != set(expected):
        raise ValueError(f"Supply exactly these named sequences: {expected}.")
    ordered = {}
    audit = []
    for key in expected:
        identified = {}
        checks = {}
        for sample, label, check in samples_from(
            images[key], max_header_drift_mm=max_header_drift_mm
        ):
            pid = sample.metadata["patient_id"]
            if pid in identified:
                raise ValueError(f"Repeated patient in sequence {key}.")
            checks[pid] = dict(
                patient_id=pid,
                sequence=key,
                sample_id=sample.metadata["sample_id"],
                label=label,
                **check,
            )
            if label != 1:
                # Swap IDs so other lesions are still excluded from peritumoral tissue.
                values = sample.mask.array
                labels = np.where(values == label, 1, np.where(values == 1, label, values))
                sample = ImageSample(
                    sample.metadata,
                    sample.image,
                    mask.from_array(labels.astype(np.uint32), geometry=sample.image.geometry),
                )
            identified[pid] = sample
        if set(identified) != set(frame.patient_id):
            raise ValueError(f"Patient keys differ in {key}.")
        ordered[key] = [identified[p] for p in frame.patient_id]
        audit.extend(checks[p] for p in frame.patient_id)
    return RecipeInputs(
        number,
        frame,
        ordered,
        frame.attrs.get("ov_radiomics_synthetic") is True,
        seed,
        pd.DataFrame(audit),
    )
