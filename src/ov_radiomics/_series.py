"""Explicit handoff from an already decoded, single-frame DICOM series.

The public input contract is structural. No OmicVerse code is imported here.
"""

import hashlib
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional, Protocol, Sequence, Union

import numpy as np

from . import dicom, image
from . import mask as masks
from ._region_io import checked_label
from ._types import ImageSample, MaskVolume
from .filters import align_mask

_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class _DecodedSeries(Protocol):
    """Only the public, decoded DicomSeries contract is needed."""

    @property
    def uid(self) -> str: ...

    @property
    def instance_numbers(self) -> Sequence[int]: ...

    def slice_positions(self) -> Any: ...

    def pixels(self, instance_number: int) -> np.ndarray: ...

    def pixel_to_patient(self, instance_number: int, row: int, col: int) -> np.ndarray: ...


def _uid(value: str) -> str:
    if not isinstance(value, str) or value.strip() != value:
        raise ValueError("Expected a nonempty DICOM UID without surrounding whitespace.")
    return dicom._identity({"UID": value}, "UID")


def _digest(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _records(series: _DecodedSeries) -> tuple[str, list[int], dict[int, str]]:
    """Resolve instance numbers and source SOPs independently of list order."""
    if getattr(series, "is_localizer", False):
        raise ValueError("Select a diagnostic series instead of a localizer.")
    try:
        uid = _uid(series.uid)
        numbers = list(series.instance_numbers)
        table = series.slice_positions()
        indices = table["instance_number"]
        sops = table["sop_instance_uid"]
        if not callable(series.pixel_to_patient) or not callable(series.pixels):
            raise AttributeError
    except (KeyError, AttributeError, TypeError) as exc:
        raise TypeError(
            "Expected a decoded DicomSeries with per-instance geometry and pixels."
        ) from exc
    if len(numbers) < 2:
        raise ValueError("At least two image slices are required to measure physical spacing.")
    if (
        len(indices) != len(numbers)
        or len(sops) != len(numbers)
        or any(isinstance(n, bool) or not isinstance(n, Integral) for n in [*numbers, *indices])
        or len(set(numbers)) != len(numbers)
        or set(indices) != set(numbers)
    ):
        raise ValueError("Missing, duplicate or conflicting DICOM instance numbers.")
    by_number = {int(k): _uid(v) for k, v in zip(indices, sops)}
    if len(set(by_number.values())) != len(numbers):
        raise ValueError("Duplicate SOP instance UID.")
    return uid, [int(n) for n in numbers], by_number


def _decode(
    series: _DecodedSeries, numbers: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Derive each in-plane basis from the series' public LPS pixel mapping."""
    positions = []
    volume: np.ndarray
    for index, n in enumerate(numbers):
        # The OV contract already applies the linear rescale. Never apply it twice.
        frame = np.asarray(series.pixels(n))
        if (
            frame.ndim != 2
            or min(frame.shape) < 2
            or frame.dtype.kind not in "iuf"
            or not np.isfinite(frame).all()
        ):
            raise ValueError("Each slice must be a finite real scalar image at least 2 by 2.")
        if index == 0:
            volume = np.empty((len(numbers), *frame.shape), dtype=np.float64)
        if frame.shape != volume.shape[1:]:
            raise ValueError("Inconsistent DICOM slice dimensions.")
        with np.errstate(over="ignore"):
            volume[index] = frame
        if frame.dtype.itemsize > 8 and not np.isfinite(volume[index]).all():
            raise ValueError("Slice intensities must be finite in float64.")
        origin = dicom._numbers(series.pixel_to_patient(n, 0, 0), 3, "LPS origin")
        dx = dicom._numbers(series.pixel_to_patient(n, 0, 1), 3, "LPS column") - origin
        dy = dicom._numbers(series.pixel_to_patient(n, 1, 0), 3, "LPS row") - origin
        spacing = np.array([np.linalg.norm(dx), np.linalg.norm(dy)])
        if np.any(spacing <= 0) or not np.isfinite(spacing).all():
            raise ValueError("Invalid physical pixel spacing.")
        directions = np.stack((dx, dy)) / spacing[:, None]
        if abs(directions[0] @ directions[1]) > 1e-5:
            raise ValueError("DICOM row and column axes must be orthogonal.")
        if index == 0:
            orientation = directions
            size = spacing
        if not np.allclose(directions, orientation, atol=1e-5, rtol=0):
            raise ValueError("Inconsistent DICOM slice orientation.")
        if not np.allclose(spacing, size, atol=1e-6, rtol=0):
            raise ValueError("Inconsistent physical pixel spacing.")
        positions.append(origin)

    normal = np.cross(*orientation)
    normal /= np.linalg.norm(normal)
    positions = np.asarray(positions)
    order = np.argsort(positions @ normal)
    sorted_pos = positions[order]
    offsets = (sorted_pos - sorted_pos[0]) @ normal
    step = offsets[-1] / (len(numbers) - 1)
    tol = min(dicom.GRID_MM, step / 10)
    if (
        not np.isfinite(step)
        or step <= 0
        or np.any(np.diff(offsets) <= 0)
        or not np.allclose(np.diff(offsets), step, atol=tol, rtol=0)
    ):
        raise ValueError("Duplicate, missing or irregularly spaced DICOM slice planes.")
    basis = np.column_stack(
        [orientation[0] * size[0], np.cross(normal, orientation[0]) * size[1], normal * step]
    )
    residual = 0.0
    for k, i in enumerate(order):
        for y in (0, volume.shape[1] - 1):
            for x in (0, volume.shape[2] - 1):
                expected = sorted_pos[0] + basis @ [x, y, k]
                point = dicom._numbers(series.pixel_to_patient(numbers[i], y, x), 3, "LPS position")
                residual = max(residual, float(np.linalg.norm(expected - point)))
    if not np.isfinite(residual) or residual > tol:
        raise ValueError("DICOM series does not form a regular orthogonal grid. Check gantry tilt.")
    affine = np.eye(4)
    affine[:3, :3] = basis
    affine[:3, 3] = sorted_pos[0]
    if not np.array_equal(order, np.arange(len(numbers))):
        volume = volume[order]
    return volume, _LPS_TO_RAS @ affine, order, residual


def _source_headers(series_dir, uid, ordered_sops):
    pydicom, _ = dicom._deps()
    files = dicom._headers(Path(series_dir), pydicom).get(uid, [])
    headers = {str(ds.SOPInstanceUID): ds for _, ds in files}
    if len(headers) != len(files) or set(headers) != set(ordered_sops):
        raise ValueError("The original SOP references changed while reading the source.")
    return headers


def _same_intensities(decoded, reference, series_dir, uid, ordered_sops, frame_uid):
    """Accept either physical float64 or the corresponding float32 calculation.

    Cancellation around a large CT intercept can make a relative tolerance on
    the final intensities misleading. Reconstruct the integer input only when
    needed. The public decoder values remain unchanged for measurement.
    """
    if decoded.shape != reference.shape:
        return False
    headers = None
    if frame_uid is not None:
        headers = _source_headers(series_dir, uid, ordered_sops)
        if any(str(ds.FrameOfReferenceUID) != frame_uid for ds in headers.values()):
            raise ValueError("The original DICOM frame of reference differs from the request.")
    for values, expected, sop in zip(decoded, reference, ordered_sops):
        if np.array_equal(values, expected) or np.array_equal(values, expected.astype("float32")):
            continue
        if headers is None:
            headers = _source_headers(series_dir, uid, ordered_sops)
        ds = headers[sop]
        slope = float(ds.get("RescaleSlope", 1))
        intercept = float(ds.get("RescaleIntercept", 0))
        with np.errstate(under="ignore", over="ignore", invalid="ignore", divide="ignore"):
            raw = np.rint((expected - intercept) / slope)
            rounded = raw.astype("float32") * np.float32(slope) + np.float32(intercept)
        if not np.array_equal(values, rounded):
            return False
    return True


def _source_grid_error(affine, declared, shape):
    """Compare with original DICOM coordinates independently of NIfTI rounding."""
    corners = np.asarray(list(np.ndindex(2, 2, 2))) * (np.asarray(shape[::-1]) - 1)
    delta = affine - np.asarray(declared)
    error = np.linalg.norm(corners @ delta[:3, :3].T + delta[:3, 3], axis=1).max()
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(error) or error > min(dicom.GRID_MM, spacing.min() / 10):
        raise ValueError("The decoded series differs from the source DICOM grid.")
    return float(error)


def _referenced_roi(
    *,
    series_dir,
    uid,
    frame_uid,
    ordered_sops,
    volume,
    affine,
    sample_id,
    patient_id,
    rtstruct,
    roi_name,
    roi_number,
    seg,
    segment_number,
    threshold,
):
    if series_dir is None:
        raise ValueError("Provide series_dir for source DICOM and frame-of-reference checks.")
    common = dict(series_dir=series_dir, series_uid=uid, sample_id=sample_id, patient_id=patient_id)
    with TemporaryDirectory() as root:
        folder = Path(root) / "converted"
        if rtstruct is not None:
            if segment_number is not None or threshold is not None:
                raise ValueError("A segment selector or threshold only applies to SEG.")
            if roi_number is not None:
                roi_number = checked_label(roi_number)
            qc = dicom.convert_rtstruct(
                rtstruct=rtstruct, roi_number=roi_number, roi_name=roi_name, output=folder, **common
            )
        else:
            if roi_name is not None or roi_number is not None or segment_number is None:
                raise ValueError(
                    "For SEG specify segment_number only and a fractional threshold if needed."
                )
            if threshold is not None:
                if isinstance(threshold, bool) or not isinstance(threshold, Real):
                    raise ValueError("A fractional SEG threshold must be a real number.")
                threshold = float(threshold)
            qc = dicom.convert_seg(
                seg=seg,
                segment_number=checked_label(segment_number),
                threshold=threshold,
                output=folder,
                **common,
            )
        if qc["source_series_uid_sha256"] != _digest(uid) or qc[
            "ordered_sop_uids_sha256"
        ] != _digest("\n".join(ordered_sops)):
            raise ValueError("The source SOP references or series differ from the selected ROI.")
        qc["grid_error_mm"] = _source_grid_error(affine, qc["affine_ras_mm"], volume.shape)
        reference = image.read_nifti(folder / "image.nii.gz").array
        if not _same_intensities(volume, reference, series_dir, uid, ordered_sops, frame_uid):
            raise ValueError(
                "The decoded series differs from the DICOM intensities. Check pixel scaling."
            )
        return masks.read_nifti(folder / "mask.nii.gz"), qc


def _mask_on_grid(mask, mask_sop_uids, ordered_sops, volume, sample_id, patient_id):
    if isinstance(mask, ImageSample):
        if mask.metadata["patient_id"] != patient_id or mask.metadata["sample_id"] != sample_id:
            raise ValueError(
                "The ROI sample and patient identity must match the selected study IDs."
            )
        mask = mask.mask
    if isinstance(mask, (str, Path)):
        from .io import read_mask

        mask = read_mask(mask)
    if isinstance(mask, MaskVolume):
        if mask_sop_uids is not None:
            raise ValueError("Use mask_sop_uids only with a raw z,y,x mask.")
        return mask, "physical_grid"
    if mask_sop_uids is None or isinstance(mask_sop_uids, str):
        raise ValueError("Raw mask arrays require one mask_sop_uids entry per z slice.")
    keys = [_uid(n) for n in mask_sop_uids]
    labels = np.asarray(mask)
    if (
        labels.shape != tuple(reversed(volume.geometry["shape"]))
        or len(keys) != len(ordered_sops)
        or set(keys) != set(ordered_sops)
    ):
        raise ValueError("Raw mask shape and unique SOP references must match the DICOM series.")
    by_sop = {key: i for i, key in enumerate(keys)}
    labels = labels[[by_sop[k] for k in ordered_sops]]
    return masks.from_array(labels, geometry=volume.geometry), "ordered_sop_uids"


def from_dicom_series(
    series: _DecodedSeries,
    mask: Optional[Union[MaskVolume, ImageSample, str, Path, np.ndarray]] = None,
    *,
    sample_id: str,
    patient_id: str,
    roi_label: int = 1,
    mask_sop_uids: Optional[Sequence[str]] = None,
    mask_series_uid: Optional[str] = None,
    mask_frame_uid: Optional[str] = None,
    rtstruct: Optional[Union[str, Path]] = None,
    seg: Optional[Union[str, Path]] = None,
    series_dir: Optional[Union[str, Path]] = None,
    roi_number: Optional[int] = None,
    roi_name: Optional[str] = None,
    segment_number: Optional[int] = None,
    threshold: Optional[float] = None,
    max_header_drift_mm: float = 0.0,
    return_qc: bool = False,
    **metadata: Any,
) -> Union[ImageSample, tuple[ImageSample, dict[str, Any]]]:
    """Convert one OV DicomSeries and an explicit ROI to a native ImageSample.

    Supply a MaskVolume or spatial mask path, a z,y,x label array with
    mask_sop_uids, or a referenced RTSTRUCT/SEG with the source series_dir.
    Only regular, nonlocalizer volumes with a unique instance number and SOP
    UID per slice are supported. Pixel values must already be rescaled.
    Accepted spatial masks retain their checked RAS grid. The selected
    positive integer label becomes 1, preserving all other lesions.
    Use return_qc=True to also retrieve the geometry and identity checks.
    """
    if not all(
        isinstance(s, str) and s.strip() and s == s.strip() for s in (sample_id, patient_id)
    ):
        raise ValueError("Supply nonempty, unpadded sample_id and patient_id research identifiers.")
    if sum(x is not None for x in (mask, rtstruct, seg)) != 1:
        raise ValueError("Supply exactly one mask, RTSTRUCT or SEG.")
    roi_label = checked_label(roi_label)
    uid, numbers, sops = _records(series)
    if mask_series_uid is not None and _uid(mask_series_uid) != uid:
        raise ValueError("The ROI references a different DICOM series.")
    frame_uid = getattr(series, "frame_of_reference_uid", None)
    if frame_uid is not None:
        frame_uid = _uid(frame_uid)
    if mask_frame_uid is not None:
        requested = _uid(mask_frame_uid)
        if frame_uid != requested and (frame_uid is not None or mask is not None):
            raise ValueError("The mask frame of reference differs or cannot be verified.")
        frame_uid = requested
    data, affine, order, residual = _decode(series, numbers)
    ordered = [sops[numbers[i]] for i in order]
    referenced = mask is None
    if referenced:
        if mask_sop_uids is not None or roi_label != 1:
            raise ValueError("Select a structure or segment in the referenced DICOM object.")
        labels, source = _referenced_roi(
            series_dir=series_dir,
            uid=uid,
            frame_uid=frame_uid,
            ordered_sops=ordered,
            volume=data,
            affine=affine,
            sample_id=sample_id,
            patient_id=patient_id,
            rtstruct=rtstruct,
            roi_name=roi_name,
            roi_number=roi_number,
            seg=seg,
            segment_number=segment_number,
            threshold=threshold,
        )
        if metadata.get("modality", source["modality"]) != source["modality"]:
            raise ValueError("Modality differs from the source DICOM.")
        metadata["modality"] = source["modality"]
        identity = "rtstruct" if rtstruct is not None else "seg"
    elif any(x is not None for x in (series_dir, roi_name, roi_number, segment_number, threshold)):
        raise ValueError("Do not mix DICOM conversion options with an existing mask.")
    volume = image.from_array(data, affine=affine, spatial_unit="mm")
    if not referenced:
        labels, identity = _mask_on_grid(
            mask, mask_sop_uids, ordered, volume, sample_id, patient_id
        )
    if labels.geometry["unit"] != "millimeter":
        raise ValueError("A DICOM ROI must use explicit millimeter coordinates.")
    labels, drift, corrected = align_mask(volume, labels, max_header_drift_mm)
    original = labels.array
    count = int(np.count_nonzero(original == roi_label))
    if not count:
        raise ValueError("The selected ROI label is empty.")
    if roi_label != 1:
        remapped = np.where(original == roi_label, 1, np.where(original == 1, roi_label, original))
        labels = masks.from_array(remapped, geometry=labels.geometry)
    # Keep a verified NIfTI-1 header's own rounding when no interpolation
    # was requested, so both paths measure on the identical physical lattice.
    if not np.array_equal(affine, labels.affine):
        del volume
        volume = image.from_array(data, affine=labels.affine, spatial_unit="mm")
    shape = list(reversed(data.shape))
    del data, original
    pair = ImageSample(dict(sample_id=sample_id, patient_id=patient_id, **metadata), volume, labels)
    if not return_qc:
        return pair
    checks = dict(
        shape_xyz=shape,
        ordered_sop_uids_sha256=_digest("\n".join(ordered)),
        source_series_uid_sha256=_digest(uid),
        source_mask=identity,
        source_label=roi_label,
        roi_label=1,
        roi_voxels=count,
        sorted_by_position=not np.array_equal(order, np.arange(len(order))),
        affine_ras_mm=pair.image.affine.tolist(),
        derived_affine_ras_mm=affine.tolist(),
        spacing_mm=np.linalg.norm(pair.image.affine[:3, :3], axis=0).tolist(),
        source_corner_residual_mm=residual,
        header_drift_mm=drift,
        mask_resampled=corrected,
        intensity_source="rescaled_series_pixels",
        frame_check="verified" if referenced or mask_frame_uid is not None else "not_verified",
    )
    if referenced:
        checks["source_roi_number"] = source["roi_number"]
        checks["source_grid_error_mm"] = source["grid_error_mm"]
        if seg is not None:
            checks["segmentation_type"] = source["segmentation_type"]
            checks["threshold"] = source["threshold"]
    return pair, checks
