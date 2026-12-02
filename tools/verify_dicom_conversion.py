"""Independently check a converted pair against GDCM and scikit-image voxel-center polygons."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def verify(series_dir, rtstruct, converted):
    import nibabel as nib
    import pydicom
    import SimpleITK as sitk
    from skimage.draw import polygon

    converted = Path(converted)
    qc = json.loads((converted / "qc.json").read_text(encoding="utf8"))
    candidates = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(series_dir)) or ()
    ids = [
        u
        for u in candidates
        if hashlib.sha256(u.encode()).hexdigest() == qc["source_series_uid_sha256"]
    ]
    if len(ids) != 1:
        raise ValueError(
            "Point --series-dir at the folder containing the selected image instances."
        )
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(series_dir), ids[0]))
    reader.SetOutputPixelType(sitk.sitkFloat64)
    ref = reader.Execute()
    image = nib.load(converted / "image.nii.gz")
    nmask = nib.load(converted / "mask.nii.gz")
    if image.shape != nmask.shape or not np.array_equal(image.affine, nmask.affine):
        raise AssertionError("Converted image and ROI grids differ.")
    if tuple(ref.GetSize()) != image.shape:
        raise AssertionError("Source and converted shapes differ.")
    physical = np.asarray(image.dataobj).T
    source = sitk.GetArrayViewFromImage(ref)
    worst_voxel = max(float(np.max(np.abs(a - b))) for a, b in zip(physical, source))
    corners = itertools.product(*[(-0.5, n - 0.5) for n in image.shape])
    max_corner = max(
        float(
            np.linalg.norm(
                np.asarray(ref.TransformContinuousIndexToPhysicalPoint(c))
                - np.array([-1, -1, 1]) * (image.affine @ [*c, 1])[:3]
            )
        )
        for c in corners
    )
    del physical
    ds = pydicom.dcmread(rtstruct)
    (roi,) = [g for g in ds.ROIContourSequence if int(g.ReferencedROINumber) == qc["roi_number"]]
    labels = np.zeros(source.shape, dtype=np.uint8)
    for c in roi.ContourSequence:
        physical_points = np.array(c.ContourData, dtype=float).reshape(-1, 3)
        points = np.asarray(
            [ref.TransformPhysicalPointToContinuousIndex(tuple(p)) for p in physical_points]
        )
        # Apply the documented near-integer convention in index space before the
        # independent rasterizer. GDCM supplies geometry, not the converter.
        points = np.where(abs(points - np.rint(points)) <= 1e-6, np.rint(points), points)
        z = int(np.rint(points[:, 2].mean()))
        rows, cols = polygon(points[:, 1], points[:, 0], shape=labels.shape[1:])
        if c.ContourGeometricType == "CLOSEDPLANAR_XOR":
            labels[z, rows, cols] ^= 1
        else:
            labels[z, rows, cols] = 1
    actual = np.asanyarray(nmask.dataobj).T
    mismatches = int(np.count_nonzero(labels != actual))
    denominator = int(labels.sum()) + int(actual.sum())
    result = {
        "source_size_xyz": list(image.shape),
        "roi_voxels": int(actual.sum()),
        "independent_roi_voxels": int(labels.sum()),
        "mask_differing_voxels": mismatches,
        "dice": 2 * int(np.count_nonzero(labels & actual)) / denominator if denominator else None,
        "max_intensity_error": worst_voxel,
        "max_outer_corner_error_mm": max_corner,
        "versions": {
            "pydicom": pydicom.__version__,
            "nibabel": nib.__version__,
            "SimpleITK": sitk.Version_VersionString(),
            "scikit-image": __import__("skimage").__version__,
        },
    }
    result["passed"] = bool(
        worst_voxel <= 1e-6 and max_corner <= 0.01 and mismatches == 0 and denominator > 0
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series-dir", type=Path, required=True)
    parser.add_argument("--rtstruct", type=Path, required=True)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = verify(args.series_dir, args.rtstruct, args.converted)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    print(json.dumps(value))
    raise SystemExit(0 if value["passed"] else 1)
