"""Series geometry is verified against external-world points and independent fixtures."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")

IDS = dict(sample_id="s1", patient_id="p1")
ROOT = Path(__file__).resolve().parents[1]


class Series:
    """Structural double. All coordinates are specified independently in LPS."""

    uid = "1.2.3.45"
    is_localizer = False

    def __init__(self):
        self.instance_numbers = [31, 5, 77, 19]
        self.sops = {n: f"1.2.3.45.{n}" for n in self.instance_numbers}
        self.indices = {31: 1, 5: 3, 77: 0, 19: 2}
        self.offsets = {}
        self.corner_error = False
        self.x_axis = np.array([0.8, 0.6, 0.0])
        self.y_axis = np.array([-0.36, 0.48, 0.8])
        self.normal = np.array([0.48, -0.64, 0.6])
        self.origin = np.array([17.0, -13.0, 19.0])
        self.frames = {
            n: np.arange(15).reshape(3, 5) * 2 + 100 * self.indices[n] - 1000.0
            for n in self.instance_numbers
        }

    def pixels(self, n):
        return self.frames[n]

    def slice_positions(self):
        # Order by research identifier to ensure lookup is keyed.
        return pd.DataFrame(
            [
                dict(instance_number=i, sop_instance_uid=self.sops[i])
                for i in sorted(self.instance_numbers)
            ]
        )

    def pixel_to_patient(self, n, y, x):
        pos = (
            self.origin
            + self.x_axis * 0.7 * x
            + self.y_axis * 1.4 * y
            + self.normal * (self.indices[n] * 2.1)
            + self.offsets.get(n, 0.0)
        )
        if self.corner_error and x > 1 and y > 1:
            pos = pos + 0.2
        return pos


def mask_for(series):
    labels = np.zeros((4, 3, 5), dtype=np.uint32)
    for k in range(4):
        labels[k, 1, k] = 7
    labels[2, 0, -1] = 1
    uids = [series.sops[n] for n in series.instance_numbers]
    raw = labels[[series.indices[n] for n in series.instance_numbers]]
    return labels, dict(mask=raw, mask_sop_uids=uids, roi_label=7)


def test_bridge_infers_lps_axes_sorts_positions_and_preserves_foreground_identity():
    series = Series()
    original, args = mask_for(series)
    study, qc = rad.io.from_dicom_series(series, **args, **IDS, modality="CT", return_qc=True)
    assert qc["sorted_by_position"] and qc["frame_check"] == "not_verified"
    assert qc["shape_xyz"] == [5, 3, 4] and qc["roi_voxels"] == 4
    assert series.uid not in json.dumps(qc)
    assert qc["header_drift_mm"] == 0 and not qc["mask_resampled"]
    np.testing.assert_allclose(qc["spacing_mm"], [0.7, 1.4, 2.1])
    actual = study.image.array
    assert actual.shape == (4, 3, 5)
    assert study.metadata["modality"] == "CT" and study.metadata["patient_id"] == "p1"
    for n, k in series.indices.items():
        np.testing.assert_array_equal(actual[k], series.frames[n])
        for y, x in [(0, 0), (0, 1), (1, 0), (2, 4)]:
            point = study.image.affine @ [x, y, k, 1.0]
            ref = series.pixel_to_patient(n, y, x)
            np.testing.assert_allclose(point[:3], ref * [-1, -1, 1], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(study.mask.array == 1, original == 7)
    np.testing.assert_array_equal(study.mask.array == 7, original == 1)


@pytest.mark.parametrize(
    "problem,match",
    [
        ("localizer", "localizer"),
        ("number", "instance numbers"),
        ("sop", "Duplicate SOP"),
        ("single", "two image slices"),
        ("axes", "orthogonal"),
        ("gap", "irregular"),
        ("duplicate", "Duplicate"),
        ("tilt", "regular orthogonal"),
        ("corner", "regular orthogonal"),
        ("shape", "slice dimensions"),
        ("pixel", "finite"),
    ],
)
def test_malformed_series_rejected_before_measurement(problem, match):
    series = Series()
    _, options = mask_for(series)
    if problem == "localizer":
        series.is_localizer = True
    if problem == "number":
        series.instance_numbers[0] = 5
    if problem == "sop":
        series.sops[31] = series.sops[5]
    if problem == "single":
        series.instance_numbers = [77]
    if problem == "axes":
        series.x_axis = series.y_axis
    if problem == "gap":
        series.indices[5] = 4
    if problem == "duplicate":
        series.indices[19] = 1
    if problem == "tilt":
        series.offsets[31] = series.x_axis * 0.2
    if problem == "corner":
        series.corner_error = True
    if problem == "shape":
        series.frames[5] = series.frames[5].T
    if problem == "pixel":
        series.frames[19][0, 0] = np.nan
    with pytest.raises(ValueError, match=match):
        rad.io.from_dicom_series(series, **IDS, **options)


def test_wrong_mask_keys_frames_units_and_header_drift_cannot_pass_silently():
    series = Series()
    _, args = mask_for(series)
    with pytest.raises(ValueError, match="mask_sop_uids"):
        rad.io.from_dicom_series(series, args["mask"], **IDS)
    for kwargs, match in [
        (dict(mask_sop_uids=args["mask_sop_uids"][:-1]), "SOP references"),
        (dict(mask_sop_uids=["1.2.3"] * 4), "SOP references"),
        (dict(mask_series_uid="1.2.3.4"), "different DICOM series"),
        (dict(mask_frame_uid="1.2.3.4"), "frame of reference"),
        (dict(roi_label=10), "empty"),
        (dict(rtstruct="unused"), "exactly one"),
        (dict(roi_number=4), "mix DICOM"),
    ]:
        with pytest.raises(ValueError, match=match):
            rad.io.from_dicom_series(series, **dict(args, **kwargs), **IDS)
    series.frame_of_reference_uid = "1.2.3.40"
    ok, qc = rad.io.from_dicom_series(
        series, **args, **IDS, return_qc=True, mask_frame_uid="1.2.3.40"
    )
    assert qc["frame_check"] == "verified"
    with pytest.raises(ValueError, match="identity"):
        rad.io.from_dicom_series(series, ok, patient_id="other", sample_id="s1")
    grid = ok.mask.geometry
    grid["unit"] = "unknown"
    with pytest.raises(ValueError, match="millimeter"):
        rad.io.from_dicom_series(series, rad.mask.from_array(ok.mask.array, geometry=grid), **IDS)
    grid["unit"] = "millimeter"
    grid["affine"][0][3] += 0.0001
    rounded = rad.mask.from_array(ok.mask.array, geometry=grid)
    with pytest.raises(ValueError, match="grids differ"):
        rad.io.from_dicom_series(series, rounded, **IDS)
    corrected, qc = rad.io.from_dicom_series(
        series, rounded, **IDS, return_qc=True, max_header_drift_mm=0.001
    )
    assert qc["mask_resampled"]
    np.testing.assert_array_equal(corrected.mask.array, ok.mask.array)
    grid["affine"][0][3] += 8
    with pytest.raises(ValueError):
        rad.io.from_dicom_series(
            series,
            rad.mask.from_array(ok.mask.array, geometry=grid),
            **IDS,
            max_header_drift_mm=100,
        )


def _fixtures(path):
    spec = importlib.util.spec_from_file_location("series_fixture", ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _source(directory):
    dcm = pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    series = Series()
    files = [dcm.dcmread(p) for p in sorted(directory.glob("*.dcm"))]
    series.uid = str(files[0].SeriesInstanceUID)
    series.instance_numbers = [int(f.InstanceNumber) for f in files]
    series.sops = {int(f.InstanceNumber): str(f.SOPInstanceUID) for f in files}
    series.frames = {
        int(f.InstanceNumber): f.pixel_array.astype(float) * float(f.RescaleSlope)
        + float(f.RescaleIntercept)
        for f in files
    }

    def point(n, y, x):
        ds = files[series.instance_numbers.index(n)]
        basis = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
        spacing = np.asarray(ds.PixelSpacing, dtype=float)
        return (
            np.asarray(ds.ImagePositionPatient, dtype=float)
            + np.array([x, y]) * spacing[::-1] @ basis
        )

    series.pixel_to_patient = point
    return series


@pytest.mark.parametrize("modality", ["CT", "MR"])
def test_rtstruct_matches_generated_truth_and_rejects_double_scaling(tmp_path, modality):
    pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    fixture = _fixtures("tools/generate_dicom_fixture.py")
    case = tmp_path / "case"
    info = fixture.write_fixture(case, 511, modality)
    options = dict(
        rtstruct=case / "rtstruct.dcm",
        roi_name="SYNTHETIC_TARGET",
        series_dir=case / "images",
        **IDS,
    )
    series = _source(case / "images")
    with pytest.raises(ValueError, match="frame of reference"):
        rad.io.from_dicom_series(series, **options, mask_frame_uid="1.2.3.456")
    pair, qc = rad.io.from_dicom_series(
        series, **options, return_qc=True, mask_frame_uid=fixture.uid(511, "frame")
    )
    assert qc["frame_check"] == "verified" and qc["source_mask"] == "rtstruct"
    assert qc["source_grid_error_mm"] < 1e-7
    assert pair.metadata["modality"] == modality
    ref = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(info["affine_lps"])
    np.testing.assert_allclose(pair.image.affine, ref, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(pair.mask.array, np.load(case / "expected-mask.npy").T)
    series.frames[series.instance_numbers[0]] *= 2
    with pytest.raises(ValueError, match="scaling"):
        rad.io.from_dicom_series(series, **options)
    series.sops[series.instance_numbers[0]] = "1.2.3.4444"
    with pytest.raises(ValueError, match="SOP references"):
        rad.io.from_dicom_series(series, **options)


def test_fractional_slope_preserves_decoder_rounding_without_a_second_rescale(tmp_path):
    dcm = pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    fixture = _fixtures("tools/generate_dicom_fixture.py")
    case = tmp_path / "case"
    fixture.write_fixture(case, 47, "CT")
    directory = case / "images"
    for file in directory.glob("*.dcm"):
        ds = dcm.dcmread(file)
        ds.RescaleSlope, ds.RescaleIntercept = "1.024", "-630"
        fixture.write_dicom(ds, file)
    series = _source(directory)
    for file in directory.glob("*.dcm"):
        ds = dcm.dcmread(file)
        scaled = ds.pixel_array.astype(np.float32) * np.float32(1.024) - np.float32(630)
        series.frames[int(ds.InstanceNumber)] = scaled
    options = dict(series_dir=directory, rtstruct=case / "rtstruct.dcm", roi_number=1, **IDS)
    pair = rad.io.from_dicom_series(series, **options)
    for k, n in enumerate(sorted(series.instance_numbers, reverse=True)):
        np.testing.assert_array_equal(pair.image.array[k], series.frames[n])
    series.frames[series.instance_numbers[0]][0, 0] += 0.001
    with pytest.raises(ValueError, match="scaling"):
        rad.io.from_dicom_series(series, **options)


def test_geometry_of_referenced_dicom_cannot_be_shifted_with_rounding_override(tmp_path):
    pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    case = tmp_path / "case"
    _fixtures("tools/generate_dicom_fixture.py").write_fixture(case)
    series = _source(case / "images")
    point = series.pixel_to_patient
    series.pixel_to_patient = lambda n, y, x: point(n, y, x) + [0, 0.1, 0]
    with pytest.raises(ValueError, match="source DICOM grid"):
        rad.io.from_dicom_series(
            series,
            **IDS,
            series_dir=case / "images",
            rtstruct=case / "rtstruct.dcm",
            roi_number=1,
            max_header_drift_mm=0.2,
        )


@pytest.mark.parametrize("fractional", [False, True])
def test_existing_seg_converter_preserves_sparse_frames(tmp_path, fractional):
    pytest.importorskip("pydicom")
    pytest.importorskip("nibabel")
    fixture = _fixtures("tests/test_dicom_seg.py")
    ds, truth = fixture.segmentation(tmp_path, fractional)
    directory = tmp_path / "source/images"
    seg = tmp_path / "reference.dcm"
    fixture.fixture.write_dicom(ds, seg)
    pair, qc = rad.io.from_dicom_series(
        _source(directory),
        seg=seg,
        series_dir=directory,
        segment_number=1,
        threshold=0.5 if fractional else None,
        **IDS,
        return_qc=True,
    )
    assert qc["frame_check"] == "verified" and qc["source_mask"] == "seg"
    np.testing.assert_array_equal(pair.mask.array, truth.T)
    assert qc["threshold"] == (0.5 if fractional else None)
    assert qc["segmentation_type"] == ("FRACTIONAL" if fractional else "BINARY")
