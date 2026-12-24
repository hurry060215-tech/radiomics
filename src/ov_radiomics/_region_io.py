"""Image cohort iteration, geometry and non-destructive local result directories."""

import json
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._types import ImageSample
from .filters import _check_tolerance, _inputs, _load_pair, _sha256


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def checked_label(value) -> int:
    result = positive(value, "ROI label")
    if result > np.iinfo(np.uint32).max:
        raise ValueError("ROI labels must fit in uint32.")
    return result


def sample_entries(source, label=1):
    """Validate sample identities before decoding file-backed image pairs."""
    label = checked_label(label)
    if isinstance(source, (ImageSample, str, Path)) or hasattr(source, "columns"):
        entries = _inputs(source, label)
    else:
        entries = (dict(sample=sample, label=label) for sample in source)
    seen = set()
    for entry in entries:
        if "paths" in entry:
            key = entry["metadata"]["sample_id"]
        elif isinstance(entry["sample"], ImageSample):
            key = entry["sample"].metadata["sample_id"]
        else:
            raise TypeError("Expected ImageSample objects or a cohort manifest.")
        if key in seen:
            raise ValueError("Repeated sample identifier in cohort.")
        seen.add(key)
        yield entry, checked_label(entry["label"])
    if not seen:
        raise ValueError("An empty cohort has no measurements.")


def load_entry(entry, max_header_drift_mm):
    if "paths" not in entry:
        return entry["sample"], {}
    paths = entry["paths"]
    hashes = {k: _sha256(p) for k, p in paths.items()}
    sample, drift, corrected = _load_pair(entry["metadata"], paths, max_header_drift_mm)
    if any(_sha256(p) != hashes[k] for k, p in paths.items()):
        raise ValueError("Input changed while reading the cohort.")
    return sample, dict(header_drift_mm=drift, mask_resampled=corrected, sha256=hashes)


def samples_from(source, label=1, max_header_drift_mm=0.0):
    """Yield a single typed sample at a time and preserve stable row identities."""
    _check_tolerance(max_header_drift_mm)
    for entry, checked in sample_entries(source, label):
        sample, audit = load_entry(entry, max_header_drift_mm)
        yield sample, checked, audit


def array3(array):
    """Convert y,x or z,y,x to a C-contiguous buffer with a depth axis."""
    return np.ascontiguousarray(array[None] if array.ndim == 2 else array)


def spacing_mm(geometry: dict) -> np.ndarray:
    scale = {"millimeter": 1.0, "meter": 1000.0, "micron": 0.001}.get(geometry["unit"])
    if scale is None:
        raise ValueError("Physical measurement requires known spatial units.")
    axes = np.asarray(geometry["affine"], dtype=float)[:3, :3]
    lengths = np.linalg.norm(axes, axis=0)
    unit = axes / lengths
    if not np.allclose(unit.T @ unit, np.eye(3), atol=float(2 * np.finfo(np.float32).eps), rtol=0):
        raise ValueError("Physical measurement requires an orthogonal voxel grid.")
    return (lengths * scale)[: geometry["ndim"]]


def write_volume(path, data, geometry):
    """Export in RAS coordinates without down-casting a label or changing units."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("NIfTI export requires nibabel. Install ov-radiomics[habitat].") from exc
    value = np.asarray(data)
    if value.dtype == bool:
        value = value.astype(np.uint8)
    if tuple(value.shape[::-1]) != tuple(geometry["shape"][: geometry["ndim"]]):
        raise ValueError("Array shape differs from the original geometry.")
    affine = np.asarray(geometry["affine"], dtype=float)
    volume = nib.Nifti1Image(value.T, affine)
    volume.header.set_xyzt_units(
        {"millimeter": "mm", "meter": "meter", "micron": "micron", "unknown": "unknown"}[
            geometry["unit"]
        ]
    )
    volume.set_sform(affine, code=1)
    nib.save(volume, str(path))


@contextmanager
def new_directory(destination):
    """Publish a complete set of linked outputs together, never replace a run."""
    output = Path(destination).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rad-") as partial:
        stage = Path(partial)
        yield stage
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def write_json(path, value):
    path.write_text(
        json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf-8"
    )
