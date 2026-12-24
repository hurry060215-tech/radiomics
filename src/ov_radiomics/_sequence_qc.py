"""Inspect spatial metadata and decoded values before normalization or registration."""

import hashlib
import json
from typing import Mapping

import numpy as np
import pandas as pd

from ._region_io import load_entry, sample_entries
from .filters import _check_tolerance
from .io import read_nifti_geometry

_GRID = ("unit", "ndim", "shape", "affine")
_KNOWN = {"millimeter", "meter", "micron"}


def _digest(array):
    """Include the array shape, independently of scanner metadata."""
    # A foreground field is a bit-valued array. Numerical intensities are
    # represented identically for equivalent integer and floating-point arrays.
    value = np.asarray(array)
    if value.dtype.kind == "b":
        canonical = np.ascontiguousarray(value, dtype="u1")
        domain = b"foreground"
    else:
        canonical = np.array(value, dtype="<f8", order="C", copy=True)
        canonical[canonical == 0] = 0.0
        domain = b"intensity"
    digest = hashlib.sha256(domain + repr(canonical.shape).encode("ascii"))
    digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def describe(name, sample, label, check):
    """Describe one unprocessed image and the selected region."""
    meta = sample.metadata
    g = sample.image.geometry
    roi = sample.mask.array == label
    return dict(
        sequence=name,
        patient_id=meta["patient_id"],
        sample_id=meta["sample_id"],
        label=label,
        unit=g["unit"],
        unit_known=g["unit"] in _KNOWN,
        status="measured" if roi.any() else "empty_roi",
        roi_voxels=int(roi.sum()),
        image_sha256=_digest(sample.image.array),
        roi_sha256=_digest(roi),
        grid_sha256=hashlib.sha256(json.dumps([g[k] for k in _GRID]).encode("ascii")).hexdigest(),
        **check,
    )


def summarize(records, names):
    """Attach flags per present input. A shared delineation alone is allowed."""
    if not records:
        return pd.DataFrame()
    images: dict[tuple[str, str], dict] = {}
    rois: dict[tuple[str, str], str] = {}
    patients: dict[str, set[str]] = {}
    sequences: dict[str, set[str]] = {}
    for row in records:
        pid = row["patient_id"]
        known = sequences.setdefault(pid, set())
        if row["sequence"] in known:
            raise ValueError(f"Repeated patient in sequence {row['sequence']}.")
        known.add(row["sequence"])
        if row.get("image_sha256"):
            patients.setdefault(row["image_sha256"], set()).add(pid)
    result = []
    for row in records:
        pid = row["patient_id"]
        image_key = pid, row.get("image_sha256")
        roi_key = pid, row.get("roi_sha256")
        first = images.get(image_key)
        missing = [name for name in names if name not in sequences[pid]]
        checked = dict(
            patient_id=pid,
            sequence=row["sequence"],
            sample_id=row["sample_id"],
            unit=row.get("unit"),
            unit_known=row.get("unit_known", False),
            status=row["status"],
            content_checked=bool(image_key[1]),
            missing_sequences=", ".join(missing),
            identical_image_to=first["sequence"] if first else "",
            identical_grid=first["grid_sha256"] == row["grid_sha256"] if first else None,
            identical_roi_to=rois.get(roi_key, ""),
            shared_across_patients=len(patients[image_key[1]]) > 1 if image_key[1] else None,
        )
        checked.update(row)
        checked.pop("grid_sha256", None)
        result.append(checked)
        if image_key[1]:
            images.setdefault(image_key, row)
        if roi_key[1]:
            rois.setdefault(roi_key, row["sequence"])
    return pd.DataFrame(result)


def _headers(entry):
    image, mask = (read_nifti_geometry(entry["paths"][k]) for k in ("image", "mask"))
    exact = all(image[k] == mask[k] for k in _GRID)
    known = image["unit"] in _KNOWN and mask["unit"] in _KNOWN
    status = "header_only" if exact else "different_grids"
    if not known:
        status = "unknown_unit"
    return dict(
        unit=image["unit"],
        mask_unit=mask["unit"],
        unit_known=known,
        matching_headers=exact,
        status=status,
        shape=image["shape"],
        ndim=image["ndim"],
    )


def audit(
    series: Mapping[str, object], *, max_header_drift_mm: float = 0.0, headers_only: bool = False
) -> pd.DataFrame:
    """Inspect named visits or sequences before deciding which inputs can be measured.

    Pass paths, tables or ImageSample collections by sequence. File-backed data
    are decoded one pair at a time. Use headers_only for a fast NIfTI check.
    Missing units, unreadable files and alignment failures are reported per row.
    Hashes are available only on decoded inputs. Matching masks alone need
    not indicate duplicate imaging. No case is repaired or excluded here.
    """
    _check_tolerance(max_header_drift_mm)
    if (
        not isinstance(series, dict)
        or not series
        or any(not isinstance(name, str) or not name.strip() for name in series)
    ):
        raise ValueError("Supply a nonempty mapping of named sequences.")
    records = []
    for name, source in series.items():
        for entry, label in sample_entries(source):
            paths = entry.get("paths")
            nifti = paths and all(
                str(p).lower().endswith((".nii", ".nii.gz")) for p in paths.values()
            )
            if headers_only and not nifti:
                raise ValueError("The header-only check requires paired NIfTI paths.")
            if not paths:
                records.append(describe(name, entry["sample"], label, {}))
                continue
            meta = entry["metadata"]
            row = dict(
                sequence=name,
                patient_id=meta["patient_id"],
                sample_id=meta["sample_id"],
                label=label,
            )
            try:
                if nifti:
                    row.update(_headers(entry))
                    if headers_only or not row["unit_known"]:
                        records.append(row)
                        continue
                sample, check = load_entry(entry, max_header_drift_mm)
                row.update(describe(name, sample, label, check))
                del sample
            except (ValueError, RuntimeError, OSError) as exc:
                row.update(status="read_error", reason=str(exc))
            records.append(row)
    return summarize(records, series)
