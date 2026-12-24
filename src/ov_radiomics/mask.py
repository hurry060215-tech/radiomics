"""Native ROI operations with explicit connectivity and distance units."""

import numpy as np

from ._types import MaskVolume
from .image import _prepare_volume, _read_nifti


def from_array(labels, *, geometry):
    array = np.asarray(labels)
    kind = array.dtype.kind
    if array.ndim not in (2, 3) or kind not in "biuf":
        raise ValueError("Masks require finite scalar 2D/3D nonnegative integer labels.")
    # Boolean and unsigned integers up to 32 bits already meet the label contract.
    if kind not in "bu" or array.itemsize > 4:
        if kind == "f" and not np.isfinite(array).all():
            raise ValueError("Masks require finite scalar 2D/3D nonnegative integer labels.")
        if (
            np.any(array < 0)
            or np.any(array >= 2**32)
            or (kind == "f" and np.any(array != np.floor(array)))
        ):
            raise ValueError(
                "Mask labels must be exact nonnegative uint32 values, without truncation."
            )
    expected = tuple(reversed(geometry["shape"][: geometry["ndim"]]))
    if tuple(array.shape) != expected:
        raise ValueError("Mask NumPy shape/axes differ from the declared native image geometry.")
    return MaskVolume._from_array(array, geometry)


def read_nifti(path):
    return _read_nifti(path, labels=True)


def select_labels(mask, labels):
    return _prepare_volume("mask_select_labels", mask=mask, labels=list(labels))


def resample_like(mask, reference, *, outside=0):
    geometry = (
        reference.geometry
        if hasattr(reference, "geometry")
        else reference.get("geometry", reference)
    )
    return _prepare_volume("mask_resample_like", mask=mask, reference=geometry, outside=outside)


def peritumoral_ring(mask, *, inner_mm=0.0, outer_mm=3.0, organ_mask=None):
    return _prepare_volume(
        "mask_peritumoral_ring",
        mask=mask,
        inner_mm=inner_mm,
        outer_mm=outer_mm,
        organ_mask=organ_mask,
    )


def _connectivity(value):
    return {4: "four", 8: "eight", 6: "six", 18: "eighteen", 26: "twenty_six"}.get(value, value)


def largest_component(mask, *, connectivity):
    return _prepare_volume(
        "mask_largest_component", mask=mask, connectivity=_connectivity(connectivity)
    )


def dilate_voxels(mask, *, iterations, connectivity):
    return _prepare_volume(
        "mask_dilate_voxels",
        mask=mask,
        iterations=iterations,
        connectivity=_connectivity(connectivity),
    )


def resegment(image, mask, *, lower, upper):
    """Return a distinct intensity mask. Preserve the morphology mask."""
    return _prepare_volume("mask_resegment", image=image, mask=mask, lower=lower, upper=upper)
