"""Import one regular, single-frame CT/MR series and one selected RTSTRUCT or SEG ROI.

Install the optional dicom extra; this adapter writes NIfTI files for the native
extractor. Image indices are column, row, slice. Contours are sampled at voxel
centers without between-slice interpolation.
"""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

__all__ = ["convert_rtstruct", "convert_seg"]

GRID_MM = 0.01
PLANE_MM = 0.05
INDEX_EPS = 1e-6
CT = "1.2.840.10008.5.1.4.1.1.2"
MR = "1.2.840.10008.5.1.4.1.1.4"
RT = "1.2.840.10008.5.1.4.1.1.481.3"


def _deps():
    try:
        import nibabel as nib
        import pydicom
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[dicom] to use the DICOM/RTSTRUCT adapter.") from exc
    return pydicom, nib


def _numbers(value, count, field):
    array = np.asarray(value, dtype=float)
    if array.shape != (count,) or not np.isfinite(array).all():
        raise ValueError(f"{field} must contain {count} finite values.")
    return array


def _identity(ds, name):
    value = str(ds.get(name, "")).strip()
    if not value:
        raise ValueError(f"Missing {name}.")
    if name.endswith("UID"):
        parts = value.split(".")
        if len(value) > 64 or any(
            not part.isascii() or not part.isdigit() or (len(part) > 1 and part.startswith("0"))
            for part in parts
        ):
            raise ValueError(f"Invalid {name}.")
    return value


def _check_instance(ds):
    for attr, tag in (
        ("SOPClassUID", "MediaStorageSOPClassUID"),
        ("SOPInstanceUID", "MediaStorageSOPInstanceUID"),
    ):
        if _identity(ds, attr) != _identity(ds.file_meta, tag):
            raise ValueError(f"Conflicting file-meta and dataset {attr}.")


def _selected_roi(rt, number, name):
    if (number is None) == (name is None):
        raise ValueError("Select exactly one ROI by number or by its exact name.")
    definitions = list(rt.get("StructureSetROISequence", []))
    numbers = [int(d.ROINumber) for d in definitions]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Duplicate ROI numbers in StructureSetROISequence.")
    matches = [
        d
        for d in definitions
        if (int(d.ROINumber) == number if number is not None else str(d.ROIName) == name)
    ]
    if len(matches) != 1:
        raise ValueError("The ROI selection is absent or ambiguous.")
    roi = matches[0]
    groups = [
        r
        for r in rt.get("ROIContourSequence", [])
        if int(r.ReferencedROINumber) == int(roi.ROINumber)
    ]
    if len(groups) != 1 or not groups[0].get("ContourSequence"):
        raise ValueError("The selected ROI must have one nonempty contour sequence.")
    if groups[0].get("SourcePixelPlanesCharacteristicsSequence"):
        raise ValueError("An independently prescribed source contour grid is outside this adapter.")
    return roi, groups[0].ContourSequence


def _reference_series(rt, frame):
    frames = [
        f
        for f in rt.get("ReferencedFrameOfReferenceSequence", [])
        if str(f.get("FrameOfReferenceUID", "")) == frame
    ]
    if len(frames) != 1:
        raise ValueError("Selected ROI frame is absent or ambiguous in RTSTRUCT references.")
    result = {}
    for study in frames[0].get("RTReferencedStudySequence", []):
        for series in study.get("RTReferencedSeriesSequence", []):
            key = _identity(series, "SeriesInstanceUID")
            if key in result:
                raise ValueError("Duplicate RTSTRUCT referenced series.")
            result[key] = (_identity(study, "ReferencedSOPInstanceUID"), series)
    if not result:
        raise ValueError("Missing declared image series for the selected ROI frame.")
    return result


def _headers(directory, pydicom):
    from pydicom.errors import InvalidDicomError

    if not directory.is_dir():
        raise ValueError("The image series directory does not exist.")
    result: dict[str, list[tuple[Path, Any]]] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except InvalidDicomError:
            if path.suffix.lower() == ".dcm":
                raise ValueError("Unreadable DICOM Part 10 file in the image directory.") from None
            continue
        if ds.get("Modality") in ("CT", "MR"):
            result.setdefault(_identity(ds, "SeriesInstanceUID"), []).append((path, ds))
    return result


def _check_image(ds, first):
    _check_instance(ds)
    if ds.get("SOPClassUID") != {"CT": CT, "MR": MR}.get(ds.get("Modality")):
        raise ValueError("Only classic CT Image Storage or MR Image Storage is supported.")
    if int(ds.get("NumberOfFrames", 1)) != 1:
        raise ValueError("Multi-frame image instances are outside this adapter.")
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        raise ValueError("Compressed pixel transfer syntax is outside this adapter.")
    if ds.get("AnatomicalOrientationType", "BIPED") != "BIPED":
        raise ValueError("Only the human BIPED patient coordinate system is supported.")
    if int(ds.get("SamplesPerPixel", 0)) != 1 or ds.get("PhotometricInterpretation") not in (
        "MONOCHROME1",
        "MONOCHROME2",
    ):
        raise ValueError("Only scalar monochrome images are supported.")
    for field in (
        "SeriesInstanceUID",
        "StudyInstanceUID",
        "FrameOfReferenceUID",
        "Modality",
        "SOPClassUID",
    ):
        if _identity(ds, field) != _identity(first, field):
            raise ValueError(f"Mixed image {field}.")
    for field in (
        "Rows",
        "Columns",
        "PixelRepresentation",
        "BitsAllocated",
        "BitsStored",
        "HighBit",
        "PhotometricInterpretation",
        "PatientID",
    ):
        if ds.get(field) != first.get(field):
            raise ValueError(f"Inconsistent image {field}.")
    if int(ds.Rows) <= 0 or int(ds.Columns) <= 0:
        raise ValueError("Image dimensions must be positive.")
    if (
        int(ds.BitsAllocated) not in (8, 16, 32)
        or int(ds.PixelRepresentation) not in (0, 1)
        or not 1 <= int(ds.BitsStored) <= int(ds.BitsAllocated)
        or int(ds.HighBit) != int(ds.BitsStored) - 1
    ):
        raise ValueError("Unsupported integer pixel encoding.")
    if ds.get("ModalityLUTSequence") or ds.get("RealWorldValueMappingSequence"):
        raise ValueError(
            "A nonlinear or separately mapped image transform is outside this adapter."
        )
    if ("RescaleSlope" in ds) != ("RescaleIntercept" in ds) or (
        ds.Modality == "CT" and "RescaleSlope" not in ds
    ):
        raise ValueError("CT requires slope/intercept; supplied rescale fields must be a pair.")
    slope, intercept = float(ds.get("RescaleSlope", 1)), float(ds.get("RescaleIntercept", 0))
    if not np.isfinite([slope, intercept]).all() or slope == 0:
        raise ValueError("Invalid linear pixel rescale.")


def _geometry(items):
    if len(items) < 2:
        raise ValueError("At least two image slices are required to measure the slice spacing.")
    first = items[0][1]
    orientation = _numbers(first.ImageOrientationPatient, 6, "ImageOrientationPatient").reshape(
        2, 3
    )
    if not np.allclose(orientation @ orientation.T, np.eye(2), atol=1e-5, rtol=0):
        raise ValueError("Image orientation is not orthonormal.")
    u = orientation[0] / np.linalg.norm(orientation[0])
    normal: np.ndarray = np.cross(u, orientation[1])
    normal /= np.linalg.norm(normal)
    v = np.cross(normal, u)
    spacing = _numbers(first.PixelSpacing, 2, "PixelSpacing")
    if np.any(spacing <= 0):
        raise ValueError("PixelSpacing must be positive.")
    positions = []
    sops = set()
    for _, ds in items:
        _check_image(ds, first)
        sop = _identity(ds, "SOPInstanceUID")
        if sop in sops:
            raise ValueError("Duplicate image SOP instance.")
        sops.add(sop)
        orient = _numbers(ds.ImageOrientationPatient, 6, "ImageOrientationPatient").reshape(2, 3)
        if not np.allclose(orient, orientation, atol=1e-5, rtol=0):
            raise ValueError("Inconsistent slice orientation.")
        if not np.allclose(
            _numbers(ds.PixelSpacing, 2, "PixelSpacing"), spacing, atol=1e-6, rtol=0
        ):
            raise ValueError("Inconsistent in-plane spacing.")
        positions.append(_numbers(ds.ImagePositionPatient, 3, "ImagePositionPatient"))
    positions = np.array(positions)
    order = np.argsort(positions @ normal)
    sorted_pos = positions[order]
    offsets = (sorted_pos - sorted_pos[0]) @ normal
    dz = offsets[-1] / (len(items) - 1)
    if (
        dz <= 0
        or np.any(np.diff(offsets) <= 0)
        or not np.allclose(np.diff(offsets), dz, atol=min(GRID_MM, dz / 10), rtol=0)
    ):
        raise ValueError("Duplicate, missing or irregularly spaced slice planes.")
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack([u * spacing[1], v * spacing[0], normal * dz])
    affine[:3, 3] = sorted_pos[0]
    predicted = sorted_pos[0] + np.arange(len(items))[:, None] * affine[:3, 2]
    residual = float(np.linalg.norm(sorted_pos - predicted, axis=1).max())
    if residual > min(GRID_MM, dz / 10):
        raise ValueError(
            "Slice positions do not form one regular orthogonal grid (including gantry tilt)."
        )
    for _, ds in items:
        if "SpacingBetweenSlices" in ds and not np.isclose(
            float(ds.SpacingBetweenSlices), dz, atol=min(GRID_MM, dz / 10), rtol=0
        ):
            raise ValueError("SpacingBetweenSlices conflicts with physical image positions.")
    return [items[int(i)] for i in order], affine, residual


def _verify_refs(refs, lookup):
    for ref in refs:
        target = _identity(ref, "ReferencedSOPInstanceUID")
        if target not in lookup or _identity(ref, "ReferencedSOPClassUID") != lookup[target][1]:
            raise ValueError(
                "Referenced SOP instance/class conflicts with the selected image series."
            )


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _polygon(xy, shape):
    # Round only coordinates within one millionth of an integer voxel index.
    xy = np.where(abs(xy - np.rint(xy)) <= INDEX_EPS, np.rint(xy), xy)
    xy = xy[np.any(xy != np.roll(xy, 1, axis=0), axis=1)]
    if len(xy) < 3 or abs(_cross(xy, np.roll(xy, -1, axis=0)).sum()) < 1e-8:
        raise ValueError("Degenerate closed contour.")
    if np.any(xy < -0.5 - INDEX_EPS) or np.any(xy > np.array(shape) - 0.5 + INDEX_EPS):
        raise ValueError("Contour extends outside the image field of view.")
    ends = np.roll(xy, -1, axis=0)
    for i, (a, b) in enumerate(zip(xy, ends)):
        tail = slice(i + 2, len(xy) - int(i == 0))
        c, d = xy[tail], ends[tail]
        boxes = np.all(
            np.maximum(np.minimum(a, b), np.minimum(c, d))
            <= np.minimum(np.maximum(a, b), np.maximum(c, d)),
            axis=1,
        )
        if np.any(
            boxes
            & (_cross(b - a, c - a) * _cross(b - a, d - a) <= 0)
            & (_cross(d - c, a - c) * _cross(d - c, b - c) <= 0)
        ):
            raise ValueError("A self-intersecting closed contour is outside this adapter.")
    # Half-open ray crossings determine the interior. Edges through voxel
    # centers are included, independently of vertex order and edge winding.
    result = np.zeros(shape, dtype=bool)

    def span(row, left, right):
        start = max(0, int(np.ceil(left - INDEX_EPS)))
        stop = min(shape[0], int(np.floor(right + INDEX_EPS)) + 1)
        if start < stop:
            result[start:stop, row] = True

    for row in range(
        max(0, int(np.ceil(xy[:, 1].min()))), min(shape[1], int(np.floor(xy[:, 1].max())) + 1)
    ):
        crossing = (xy[:, 1] > row) != (ends[:, 1] > row)
        a, b = xy[crossing], ends[crossing]
        hits = np.sort(a[:, 0] + (row - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        if len(hits) % 2:
            raise ValueError("Unpaired polygon crossings.")
        for left, right in zip(hits[::2], hits[1::2]):
            span(row, left, right)
        horizontal = (xy[:, 1] == row) & (ends[:, 1] == row)
        for left, right in zip(xy[horizontal, 0], ends[horizontal, 0]):
            span(row, min(left, right), max(left, right))
        for x in xy[xy[:, 1] == row, 0]:
            span(row, x, x)
    return result


def _raster(contours, items, affine, declared_sops):
    lookup = {str(ds.SOPInstanceUID): (k, str(ds.SOPClassUID)) for k, (_, ds) in enumerate(items)}
    shape = (int(items[0][1].Columns), int(items[0][1].Rows), len(items))
    mask = np.zeros(shape, dtype=np.uint8, order="F")
    modes = {str(c.ContourGeometricType) for c in contours}
    if len(modes) != 1 or not modes <= {"CLOSED_PLANAR", "CLOSEDPLANAR_XOR"}:
        raise ValueError("ROI requires one supported closed contour type; mixed types are invalid.")
    mode = modes.pop()
    dz = float(np.linalg.norm(affine[:3, 2]))
    tol = min(PLANE_MM, dz / 4)
    inverse = np.linalg.inv(affine[:3, :3])
    by_plane = 0
    max_residual = 0.0
    for c in contours:
        count = int(c.NumberOfContourPoints)
        if count < 3:
            raise ValueError("A closed contour needs at least three points.")
        if c.get("ContourSlabThickness") or c.get("ContourOffsetVector"):
            raise ValueError("Contour slabs and offsets are outside this adapter.")
        data = _numbers(c.ContourData, 3 * count, "ContourData").reshape(-1, 3)
        vox = (data - affine[:3, 3]) @ inverse.T
        refs = c.get("ContourImageSequence", [])
        if len(refs) > 1:
            raise ValueError("A single-frame contour cannot reference multiple images here.")
        if refs:
            _verify_refs(refs, lookup)
            k = lookup[str(refs[0].ReferencedSOPInstanceUID)][0]
            if refs[0].get("ReferencedFrameNumber") not in (None, 1, "1"):
                raise ValueError("Unsupported referenced frame number.")
        else:
            k = int(np.rint(vox[:, 2].mean()))
            by_plane += 1
        residual = float(abs(vox[:, 2] - k).max() * dz)
        max_residual = max(max_residual, residual)
        if not 0 <= k < shape[2] or residual > tol:
            raise ValueError("Contour is off-plane or disagrees with its referenced SOP.")
        if str(items[k][1].SOPInstanceUID) not in declared_sops:
            raise ValueError("Contour plane resolves outside the declared contour image set.")
        filled = _polygon(vox[:, :2], shape[:2])
        if mode == "CLOSEDPLANAR_XOR":
            mask[:, :, k] ^= filled
        else:
            if np.any(mask[:, :, k] & filled):
                raise ValueError(
                    "Overlapping CLOSED_PLANAR contours are ambiguous; use explicit XOR."
                )
            mask[:, :, k] |= filled
    if not mask.any():
        raise ValueError("The selected ROI covers no voxel centers.")
    return mask, dict(
        contour_type=mode,
        contours=len(contours),
        contours_matched_by_plane=by_plane,
        max_contour_plane_residual_mm=max_residual,
        contoured_slices=int(np.any(mask, axis=(0, 1)).sum()),
    )


def convert_rtstruct(
    series_dir: Union[str, Path],
    rtstruct: Union[str, Path],
    output: Union[str, Path],
    *,
    sample_id: str,
    patient_id: str,
    roi_number: Optional[int] = None,
    roi_name: Optional[str] = None,
    series_uid: Optional[str] = None,
) -> dict[str, Any]:
    """Convert a referenced series and a named or numbered ROI to a new output directory."""
    pydicom, _ = _deps()
    if not all(isinstance(x, str) and x.strip() for x in (sample_id, patient_id)):
        raise ValueError("Explicit nonempty study sample and patient identifiers are required.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rt_bytes = Path(rtstruct).read_bytes()
    rt = pydicom.dcmread(io.BytesIO(rt_bytes))
    _check_instance(rt)
    if rt.get("Modality") != "RTSTRUCT" or rt.get("SOPClassUID") != RT:
        raise ValueError("Expected an RT Structure Set Storage object.")
    roi, contours = _selected_roi(rt, roi_number, roi_name)
    frame = _identity(roi, "ReferencedFrameOfReferenceUID")
    if rt.get("FrameOfReferenceUID") and str(rt.FrameOfReferenceUID) != frame:
        raise ValueError("RTSTRUCT frame conflicts with the selected ROI frame.")
    references = _reference_series(rt, frame)
    candidates = _headers(Path(series_dir), pydicom)
    matches = set(references) & set(candidates)
    if series_uid is not None:
        matches &= {str(series_uid)}
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one matching declared image series; supply its series UID."
        )
    selected = matches.pop()
    items, affine, residual = _geometry(candidates[selected])
    first = items[0][1]
    if (
        _identity(first, "FrameOfReferenceUID") != frame
        or _identity(rt, "StudyInstanceUID") != first.StudyInstanceUID
    ):
        raise ValueError("RTSTRUCT and images disagree on the selected frame or study.")
    if rt.get("PatientID") and first.get("PatientID") and rt.PatientID != first.PatientID:
        raise ValueError("RTSTRUCT and series patient identifiers conflict.")
    lookup = {str(ds.SOPInstanceUID): (k, str(ds.SOPClassUID)) for k, (_, ds) in enumerate(items)}
    declared_study, declared_series = references[selected]
    if declared_study != first.StudyInstanceUID:
        raise ValueError("RTSTRUCT referenced study does not match the image study.")
    series_refs = declared_series.get("ContourImageSequence", [])
    if not series_refs:
        raise ValueError("The selected declared series has no referenced SOP instances.")
    _verify_refs(series_refs, lookup)
    declared_sops = {str(ref.ReferencedSOPInstanceUID) for ref in series_refs}
    for contour in contours:
        if any(
            str(ref.ReferencedSOPInstanceUID) not in declared_sops
            for ref in contour.get("ContourImageSequence", [])
        ):
            raise ValueError("Contour references a SOP outside the declared contour image set.")
    mask, info = _raster(contours, items, affine, declared_sops)
    info["rtstruct_file_sha256"] = hashlib.sha256(rt_bytes).hexdigest()
    return _publish(
        items, affine, residual, mask, int(roi.ROINumber), info, output, sample_id, patient_id
    )


def _publish(items, affine, residual, mask, number, info, output, sample_id, patient_id):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pydicom, nib = _deps()
    first = items[0][1]
    selected = str(first.SeriesInstanceUID)
    lookup = [str(ds.SOPInstanceUID) for _, ds in items]
    volume = np.empty(mask.shape, dtype=np.float64, order="F")
    source_hash = hashlib.sha256()
    for k, (path, header) in enumerate(items):
        encoded = path.read_bytes()
        source_hash.update(hashlib.sha256(encoded).digest())
        ds = pydicom.dcmread(io.BytesIO(encoded))
        _check_image(ds, header)
        same_fields = (
            "SOPInstanceUID",
            "PixelSpacing",
            "ImageOrientationPatient",
            "ImagePositionPatient",
            "RescaleSlope",
            "RescaleIntercept",
        )
        if any(ds.get(field) != header.get(field) for field in same_fields):
            raise ValueError("DICOM instance changed during conversion.")
        pixels = ds.pixel_array
        if pixels.shape != (int(header.Rows), int(header.Columns)):
            raise ValueError("Decoded pixels disagree with header dimensions.")
        volume[:, :, k] = pixels.T.astype(np.float64) * float(ds.get("RescaleSlope", 1)) + float(
            ds.get("RescaleIntercept", 0)
        )
    if not np.isfinite(volume).all():
        raise ValueError("Nonfinite physical image intensities.")
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    qc = dict(
        modality=str(first.Modality),
        roi_number=number,
        shape_xyz=list(mask.shape),
        spacing_mm=np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        affine_ras_mm=ras.tolist(),
        roi_voxels=int(mask.sum()),
        max_slice_grid_residual_mm=residual,
        **info,
    )
    qc["ordered_image_files_sha256"] = source_hash.hexdigest()
    qc["reader_versions"] = {"pydicom": pydicom.__version__, "nibabel": nib.__version__}
    qc["source_series_uid_sha256"] = hashlib.sha256(selected.encode()).hexdigest()
    qc["ordered_sop_uids_sha256"] = hashlib.sha256("\n".join(lookup).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "converted"
        stage.mkdir()
        for name, arr in (("image", volume), ("mask", mask)):
            ni = nib.Nifti1Image(arr, ras)
            ni.header.set_xyzt_units("mm")
            ni.set_sform(ras, code=1)
            ni.set_qform(ras, code=1)
            nib.save(ni, stage / f"{name}.nii.gz")
        with (stage / "cohort.csv").open("w", encoding="utf-8", newline="") as h:
            writer = csv.writer(h)
            writer.writerow(["sample_id", "patient_id", "image", "mask", "modality", "roi_label"])
            writer.writerow(
                [sample_id, patient_id, "image.nii.gz", "mask.nii.gz", first.Modality, 1]
            )
        k = int(mask.sum(axis=(0, 1)).argmax())
        fig = Figure(figsize=(6, 5), constrained_layout=True)
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        plane = volume[:, :, k].T
        lo, hi = np.asarray(np.percentile(plane, [1, 99]))
        cmap = "gray_r" if first.PhotometricInterpretation == "MONOCHROME1" else "gray"
        ax.imshow(plane, cmap=cmap, origin="lower", vmin=lo, vmax=hi, interpolation="nearest")
        overlay = np.zeros((*plane.shape, 4))
        overlay[mask[:, :, k].T.astype(bool)] = [0.9, 0.36, 0.17, 0.45]
        ax.imshow(overlay, origin="lower", interpolation="nearest")
        ax.set(
            xlabel="Source column index",
            ylabel="Source row index",
            title=f"{first.Modality} · ROI {number} · slice {k}",
        )
        fig.savefig(stage / "overlay.png", dpi=150)
        qc["overlay_slice_index"] = k
        qc["overlay_window"] = [float(lo), float(hi)]
        qc["photometric_interpretation"] = str(first.PhotometricInterpretation)
        (stage / "qc.json").write_text(
            json.dumps(qc, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return qc


def _one(ds, key):
    sequence = ds.get(key, [])
    if len(sequence) != 1:
        raise ValueError(f"Expected exactly one {key} item.")
    return sequence[0]


def _frame_geometry(group, shared, sequence, attribute, size):
    owner = group if sequence in group else shared
    if sequence in group and sequence in shared:
        raise ValueError(f"Ambiguous shared and per-frame {sequence}.")
    return _numbers(_one(owner, sequence).get(attribute), size, attribute)


def convert_seg(
    series_dir: Union[str, Path],
    seg: Union[str, Path],
    output: Union[str, Path],
    *,
    sample_id: str,
    patient_id: str,
    segment_number: int,
    threshold: Optional[float] = None,
    series_uid: Optional[str] = None,
) -> dict[str, Any]:
    """Map one same-grid binary or explicitly thresholded fractional SEG segment to CT/MR."""
    pydicom, _ = _deps()
    if not all(isinstance(x, str) and x.strip() for x in (sample_id, patient_id)):
        raise ValueError("Supply nonempty research IDs.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    raw = Path(seg).read_bytes()
    ds = pydicom.dcmread(io.BytesIO(raw))
    _check_instance(ds)
    if ds.get("Modality") != "SEG" or ds.SOPClassUID != "1.2.840.10008.5.1.4.1.1.66.4":
        raise ValueError("Expected DICOM Segmentation Storage.")
    if ds.file_meta.TransferSyntaxUID.is_compressed:
        raise ValueError("Only uncompressed SEG is supported.")
    kind = ds.get("SegmentationType")
    if kind not in ("BINARY", "FRACTIONAL") or ds.get("PhotometricInterpretation") != "MONOCHROME2":
        raise ValueError("Expected binary or fractional MONOCHROME2 segmentation.")
    depth = 1 if kind == "BINARY" else 8
    if (
        ds.get("BitsAllocated"),
        ds.get("BitsStored"),
        ds.get("HighBit"),
        ds.get("SamplesPerPixel"),
        ds.get("PixelRepresentation"),
    ) != (depth, depth, depth - 1, 1, 0):
        raise ValueError("Invalid SEG pixel format.")
    if kind == "FRACTIONAL":
        maximum = int(ds.get("MaximumFractionalValue", 0))
        if (
            threshold is None
            or not 0 < threshold <= 1
            or not 1 <= maximum <= 255
            or ds.get("SegmentationFractionalType") not in ("OCCUPANCY", "PROBABILITY")
        ):
            raise ValueError(
                "Specify an explicit fractional threshold in (0, 1] and valid scaling."
            )
    elif threshold is not None:
        raise ValueError("A binary segment does not accept a fractional threshold.")
    numbers = [int(s.SegmentNumber) for s in ds.get("SegmentSequence", [])]
    if segment_number not in numbers or len(set(numbers)) != len(numbers) or min(numbers) < 1:
        raise ValueError(
            "Segment numbers must be unique, positive and include the requested segment."
        )
    series = _one(ds, "ReferencedSeriesSequence")
    uid = _identity(series, "SeriesInstanceUID")
    candidates = _headers(Path(series_dir), pydicom)
    if uid not in candidates or (series_uid is not None and uid != str(series_uid)):
        raise ValueError("The referenced source series was not provided.")
    items, affine, residual = _geometry(candidates[uid])
    first = items[0][1]
    for field in ("StudyInstanceUID", "FrameOfReferenceUID"):
        if _identity(ds, field) != _identity(first, field):
            raise ValueError("SEG and source disagree on " + field)
    if ds.get("PatientID") and first.get("PatientID") and ds.PatientID != first.PatientID:
        raise ValueError("SEG patient identity differs from source images.")
    if (ds.Rows, ds.Columns) != (first.Rows, first.Columns):
        raise ValueError("Only SEG on the original source grid is supported.")
    lookup = {
        str(header.SOPInstanceUID): (i, str(header.SOPClassUID))
        for i, (_, header) in enumerate(items)
    }
    refs = series.get("ReferencedInstanceSequence", [])
    if not refs:
        raise ValueError("Missing referenced source instances.")
    _verify_refs(refs, lookup)
    declared = {str(r.ReferencedSOPInstanceUID) for r in refs}
    shared = _one(ds, "SharedFunctionalGroupsSequence")
    groups = ds.get("PerFrameFunctionalGroupsSequence", [])
    count = int(ds.get("NumberOfFrames", 0))
    if count < 1 or count != len(groups):
        raise ValueError("Missing SEG per-frame identification.")
    pixels = ds.pixel_array
    if count == 1 and pixels.ndim == 2:
        pixels = pixels[None, :, :]
    if pixels.shape != (count, first.Rows, first.Columns):
        raise ValueError("Invalid SEG frame dimensions.")
    if kind == "FRACTIONAL":
        if np.any(pixels > maximum):
            raise ValueError("Fractional pixel exceeds declared maximum.")
        pixels = pixels.astype(float) / maximum >= threshold
    mask = np.zeros((int(first.Columns), int(first.Rows), len(items)), dtype=np.uint8)
    seen = set()
    for frame, group in enumerate(groups):
        number = int(_one(group, "SegmentIdentificationSequence").ReferencedSegmentNumber)
        if number not in numbers:
            raise ValueError("Unknown segment identifier in SEG frame.")
        source = _one(_one(group, "DerivationImageSequence"), "SourceImageSequence")
        _verify_refs([source], lookup)
        sop = str(source.ReferencedSOPInstanceUID)
        if sop not in declared or source.get("SpatialLocationsPreserved") == "NO":
            raise ValueError("Frame source is undeclared or spatial locations changed.")
        k, _ = lookup[sop]
        if (number, k) in seen:
            raise ValueError("Duplicate segmentation frame for a segment and source slice.")
        seen.add((number, k))
        for sequence, key, n, atol in (
            ("PlanePositionSequence", "ImagePositionPatient", 3, GRID_MM),
            ("PlaneOrientationSequence", "ImageOrientationPatient", 6, 1e-6),
            ("PixelMeasuresSequence", "PixelSpacing", 2, 1e-6),
        ):
            actual = _frame_geometry(group, shared, sequence, key, n)
            if not np.allclose(actual, items[k][1].get(key), atol=atol, rtol=0):
                raise ValueError("SEG geometry conflicts with the referenced slice: " + key)
        if number == segment_number:
            mask[:, :, k] = pixels[frame].T
    if not mask.any():
        raise ValueError("Selected SEG segment is empty.")
    info = dict(
        seg_file_sha256=hashlib.sha256(raw).hexdigest(),
        segmentation_type=kind,
        segment_number=segment_number,
        threshold=threshold,
        frames=count,
        omitted_empty_slices=len(items) - sum(n == segment_number for n, _ in seen),
        volume_mm3=float(mask.sum() * abs(np.linalg.det(affine[:3, :3]))),
    )
    return _publish(
        items, affine, residual, mask, segment_number, info, output, sample_id, patient_id
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rtstruct", type=Path)
    source.add_argument("--seg", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--series-uid")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--roi-number", type=int)
    group.add_argument("--segment-number", type=int)
    group.add_argument("--roi-name")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    options = vars(args)
    if args.seg:
        if args.segment_number is None:
            parser.error("--seg requires --segment-number.")
        for field in ("rtstruct", "roi_number", "roi_name"):
            options.pop(field)
        qc = convert_seg(**options)
    else:
        if args.segment_number is not None or args.threshold is not None:
            parser.error("Segment options require --seg.")
        for field in ("seg", "segment_number", "threshold"):
            options.pop(field)
        qc = convert_rtstruct(**options)
    print(f"Converted {qc['modality']} · {qc['shape_xyz']} · {qc['roi_voxels']} ROI voxels")


if __name__ == "__main__":
    main()
