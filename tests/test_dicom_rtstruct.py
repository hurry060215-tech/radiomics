"""Public synthetic DICOM acceptance; all identifiers and pixels are generated in tmp_path."""

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
nib = pytest.importorskip("nibabel")

from ov_radiomics.dicom import convert_rtstruct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dicom_fixture", ROOT / "tools/generate_dicom_fixture.py"
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def run(source, target, **options):
    options = {"roi_number": 1, **options}
    return convert_rtstruct(
        source / "images",
        source / "rtstruct.dcm",
        target,
        sample_id="001",
        patient_id="P1",
        **options,
    )


def save(ds, path):
    fixture.write_dicom(ds, path)


@pytest.mark.parametrize("modality", ["CT", "MR"])
def test_synthetic_oblique_pixels_holes_and_native_contract(tmp_path, modality):
    source = tmp_path / "source"
    facts = fixture.write_fixture(source, 42, modality)
    # Reverse winding independently; overlap XOR and the hole must remain unchanged.
    rt = pydicom.dcmread(source / "rtstruct.dcm")
    for c in rt.ROIContourSequence[0].ContourSequence[::2]:
        c.ContourData = np.array(c.ContourData).reshape(-1, 3)[::-1].ravel().tolist()
    save(rt, source / "rtstruct.dcm")
    # Per-slice scaling is intentional, guarding against using only the first slice's transform.
    if modality == "MR":
        for file in (source / "images").glob("*.dcm"):
            dark = pydicom.dcmread(file)
            dark.PhotometricInterpretation = "MONOCHROME1"
            save(dark, file)
    image_path = next((source / "images").glob("*.dcm"))
    ds = pydicom.dcmread(image_path)
    ds.RescaleSlope = "3"
    ds.RescaleIntercept = "7"
    save(ds, image_path)
    out = tmp_path / "converted"
    qc = run(source, out, roi_number=None, roi_name="SYNTHETIC_TARGET")
    im = nib.load(out / "image.nii.gz")
    mask = nib.load(out / "mask.nii.gz")
    labels = np.asarray(mask.dataobj)
    values = np.asarray(im.dataobj)
    assert im.header.get_xyzt_units()[0] == "mm" and labels.dtype == np.uint8
    np.testing.assert_array_equal(labels, np.load(source / "expected-mask.npy"))
    np.testing.assert_allclose(
        im.affine,
        np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.array(facts["affine_lps"]),
        atol=2e-6,
        rtol=0,
    )
    np.testing.assert_allclose(mask.affine, im.affine, atol=0, rtol=0)
    for p in (source / "images").glob("*.dcm"):
        d = pydicom.dcmread(p)
        index = 100 - int(d.InstanceNumber)
        np.testing.assert_array_equal(
            values[:, :, index],
            d.pixel_array.T.astype(float) * float(d.RescaleSlope) + float(d.RescaleIntercept),
        )
    assert qc["photometric_interpretation"] == (
        "MONOCHROME1" if modality == "MR" else "MONOCHROME2"
    )
    assert qc["overlay_window"][0] <= qc["overlay_window"][1]
    assert qc["roi_voxels"] == facts["roi_voxels"] and qc["contour_type"] == "CLOSEDPLANAR_XOR"
    assert len(qc["ordered_image_files_sha256"]) == 64 and qc["contoured_slices"] == 5
    assert (out / "overlay.png").read_bytes().startswith(b"\x89PNG")
    (row,) = csv.DictReader((out / "cohort.csv").read_text().splitlines())
    assert row == {
        "sample_id": "001",
        "patient_id": "P1",
        "image": "image.nii.gz",
        "mask": "mask.nii.gz",
        "modality": modality,
        "roi_label": "1",
    }
    keep = (out / "qc.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(source, out)
    assert (out / "qc.json").read_bytes() == keep


def test_planar_union_and_sop_free_contour_assignment(tmp_path):
    source = tmp_path / "source"
    fixture.write_fixture(source)
    rt = pydicom.dcmread(source / "rtstruct.dcm")
    group = rt.ROIContourSequence[0]
    # Keep two disconnected polygons on the same slice. Move the inner
    # rectangle four voxel rows above the first polygon in a synthetic grid.
    outer, second = group.ContourSequence[:2]
    affine = np.asarray(json.loads((source / "expected.json").read_text())["affine_lps"])

    def contour(c, xy):
        a = np.c_[xy, np.ones(len(xy)), np.ones(len(xy))]
        c.ContourData = (a @ affine.T)[:, :3].ravel().tolist()
        c.ContourGeometricType = "CLOSED_PLANAR"

    contour(outer, [[2, 2], [4, 2], [4, 4], [2, 4]])
    contour(second, [[9, 8], [11, 8], [11, 10], [9, 10]])
    del second.ContourImageSequence
    group.ContourSequence = [outer, second]
    save(rt, source / "rtstruct.dcm")
    qc = run(source, tmp_path / "out")
    assert qc["roi_voxels"] == 18 and qc["contours_matched_by_plane"] == 1
    arr = np.asarray(nib.load(tmp_path / "out/mask.nii.gz").dataobj)
    assert arr[2:5, 2:5, 1].all() and arr[9:12, 8:11, 1].all()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("frame", "frame"),
        ("rt-frame", "frame"),
        ("undeclared-plane", "declared contour image set"),
        ("study", "study"),
        ("series", "series"),
        ("class", "SOP"),
        ("unknown-sop", "SOP"),
        ("wrong-plane-sop", "off-plane"),
        ("wrong-declared-class", "SOP"),
        ("missing-top-sop", "declared contour image set"),
        ("off-plane", "off-plane"),
        ("mixed-xor", "mixed types"),
        ("open", "closed contour"),
        ("ambiguous-nesting", "ambiguous"),
        ("self-intersection", "contour"),
        ("bad-count", "ContourData"),
        ("outside", "field of view"),
        ("duplicate-roi", "Duplicate ROI"),
        ("ambiguous-name", "ambiguous"),
        ("missing-roi", "selection"),
        ("unknown-geometry", "source contour grid"),
        ("empty-contours", "nonempty contour"),
    ],
)
def test_invalid_rt_rejected_without_partial_outputs(tmp_path, case, expected):
    source = tmp_path / "source"
    facts = fixture.write_fixture(source)
    out = tmp_path / "out"
    rt = pydicom.dcmread(source / "rtstruct.dcm")
    group = rt.ROIContourSequence[0]
    contours = group.ContourSequence
    c = contours[0]
    rf = rt.ReferencedFrameOfReferenceSequence[0]
    study = rf.RTReferencedStudySequence[0]
    series = study.RTReferencedSeriesSequence[0]
    byname = False
    number = 1
    bad = fixture.uid(99, "wrong")
    if case == "frame":
        rt.StructureSetROISequence[0].ReferencedFrameOfReferenceUID = bad
    elif case == "rt-frame":
        rt.FrameOfReferenceUID = bad
    elif case == "undeclared-plane":
        for item in contours:
            del item.ContourImageSequence
        del series.ContourImageSequence[1]
    elif case == "study":
        study.ReferencedSOPInstanceUID = bad
    elif case == "series":
        series.SeriesInstanceUID = bad
    elif case == "class":
        c.ContourImageSequence[0].ReferencedSOPClassUID = pydicom.uid.MRImageStorage
    elif case == "unknown-sop":
        c.ContourImageSequence[0].ReferencedSOPInstanceUID = bad
    elif case == "wrong-plane-sop":
        c.ContourImageSequence[0].ReferencedSOPInstanceUID = series.ContourImageSequence[
            3
        ].ReferencedSOPInstanceUID
    elif case == "wrong-declared-class":
        series.ContourImageSequence[0].ReferencedSOPClassUID = pydicom.uid.MRImageStorage
    elif case == "missing-top-sop":
        del series.ContourImageSequence[1]
    elif case == "off-plane":
        c.ContourData[2] = float(c.ContourData[2]) + 0.8
    elif case == "mixed-xor":
        c.ContourGeometricType = "CLOSED_PLANAR"
    elif case == "open":
        for x in contours:
            x.ContourGeometricType = "OPEN_PLANAR"
    elif case == "ambiguous-nesting":
        for x in contours:
            x.ContourGeometricType = "CLOSED_PLANAR"
    elif case == "self-intersection":
        pts = np.asarray(c.ContourData).reshape(-1, 3)
        c.ContourData = pts[[0, 2, 1, 3]].ravel().tolist()
    elif case == "bad-count":
        c.NumberOfContourPoints = 100
    elif case == "outside":
        delta = np.array(facts["affine_lps"])[:3, 0] * 100
        c.ContourData = (np.asarray(c.ContourData).reshape(-1, 3) + delta).ravel().tolist()
    elif case == "duplicate-roi":
        rt.StructureSetROISequence.append(deepcopy(rt.StructureSetROISequence[0]))
    elif case == "ambiguous-name":
        dup = deepcopy(rt.StructureSetROISequence[0])
        dup.ROINumber = 17
        rt.StructureSetROISequence.append(dup)
        byname = True
    elif case == "missing-roi":
        number = 990
    elif case == "unknown-geometry":
        group.SourcePixelPlanesCharacteristicsSequence = [pydicom.dataset.Dataset()]
    elif case == "empty-contours":
        group.ContourSequence = []
    save(rt, source / "rtstruct.dcm")
    with pytest.raises(ValueError, match=expected):
        run(
            source,
            out,
            roi_number=None if byname else number,
            roi_name="SYNTHETIC_TARGET" if byname else None,
        )
    assert not out.exists()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("duplicate-sop", "Duplicate image SOP"),
        ("duplicate-position", "slice planes"),
        ("different-orientation", "orientation"),
        ("inplane-shift", "regular orthogonal grid"),
        ("irregular-spacing", "slice planes"),
        ("mismatched-frame", "Mixed image Frame"),
        ("multiframe", "Multi-frame"),
        ("pixel-spacing", "spacing"),
        ("color", "monochrome"),
        ("image-meta", "file-meta"),
        ("wrong-class", "classic CT"),
        ("nonlinear", "nonlinear"),
        ("bad-spacing-tag", "SpacingBetweenSlices"),
        ("rescale", "rescale fields"),
    ],
)
def test_invalid_series_rejected_without_output(tmp_path, case, expected):
    source = tmp_path / "source"
    facts = fixture.write_fixture(source)
    out = tmp_path / "out"
    paths = sorted((source / "images").glob("*.dcm"))
    p = paths[3]
    d = pydicom.dcmread(p)
    old = np.asarray(d.ImagePositionPatient, dtype=float)
    aff = np.array(facts["affine_lps"])
    if case == "duplicate-sop":
        shutil.copy2(p, p.with_name("duplicate.dcm"))
    elif case == "duplicate-position":
        d.ImagePositionPatient = pydicom.dcmread(paths[2]).ImagePositionPatient
    elif case == "different-orientation":
        d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    elif case == "inplane-shift":
        d.ImagePositionPatient = (old + 0.4 * aff[:3, 0]).tolist()
    elif case == "irregular-spacing":
        d.ImagePositionPatient = (old + 0.2 * aff[:3, 2]).tolist()
    elif case == "mismatched-frame":
        d.FrameOfReferenceUID = fixture.uid(99, "other")
    elif case == "multiframe":
        d.NumberOfFrames = 2
    elif case == "pixel-spacing":
        d.PixelSpacing = [1.5, 0.9]
    elif case == "color":
        d.PhotometricInterpretation = "RGB"
    elif case == "image-meta":
        # Saving with original File Meta retained must preserve the contradictory UID.
        d.file_meta.MediaStorageSOPInstanceUID = fixture.uid(99, "mismatch")
    elif case == "wrong-class":
        d.SOPClassUID = pydicom.uid.EnhancedCTImageStorage
        d.file_meta.MediaStorageSOPClassUID = d.SOPClassUID
    elif case == "nonlinear":
        d.ModalityLUTSequence = [pydicom.dataset.Dataset()]
    elif case == "bad-spacing-tag":
        d.SpacingBetweenSlices = 8
    elif case == "rescale":
        del d.RescaleIntercept
    if case == "image-meta":
        fixture.write_dicom(d, p, enforce=False)
    else:
        save(d, p)
    with pytest.raises(ValueError, match=expected):
        run(source, out)
    assert not out.exists()


def test_dicom_module_is_lazy_with_unavailable_extras():
    code = """
import sys
class Unavailable:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pydicom', 'nibabel'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Unavailable())
import ov_radiomics as rad
assert callable(rad.dicom.convert_rtstruct)
assert 'pydicom' not in sys.modules and 'nibabel' not in sys.modules
try:
    rad.dicom.convert_rtstruct(
        'no-files', 'no-rt', 'no-out', sample_id='S', patient_id='P', roi_number=1
    )
except ImportError as error:
    assert 'ov-radiomics[dicom]' in str(error)
else:
    raise AssertionError('The missing optional backend must be diagnosed')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_series_selection_must_be_unambiguous(tmp_path):
    source = tmp_path / "mixed"
    fixture.write_fixture(source)
    rt_path = source / "rtstruct.dcm"
    rt = pydicom.dcmread(rt_path)
    declared = rt.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
    original = declared.RTReferencedSeriesSequence[0]
    extra = deepcopy(original)
    other_uid = fixture.uid(101, "other-series")
    extra.SeriesInstanceUID = other_uid
    declared.RTReferencedSeriesSequence.append(extra)
    fixture.write_dicom(rt, rt_path)
    path = next((source / "images").glob("*.dcm"))
    image = pydicom.dcmread(path)
    image.SeriesInstanceUID = other_uid
    fixture.write_dicom(image, source / "images/secondary.dcm")
    with pytest.raises(ValueError, match="exactly one matching"):
        run(source, tmp_path / "ambiguous")
    assert not (tmp_path / "ambiguous").exists()
    assert (
        run(source, tmp_path / "explicit", series_uid=original.SeriesInstanceUID)["roi_voxels"] > 0
    )


def test_full_original_external_validation_from_dicom(tmp_path, monkeypatch, native_backend):
    """Exercise both hospitals with the same physical extraction protocol."""
    import pandas as pd

    import ov_radiomics as rad

    monkeypatch.syspath_prepend(str(ROOT / "examples" / "real"))
    import external_validation

    protocol = {
        "profile": "python_original_v1",
        "discretization": {"method": "fixed_count", "count": 12},
        "aggregation": "direction_mean",
        "gldm_alpha": 0,
        "voxel_array_shift": 0.0,
    }
    predictors = ["original_firstorder_Mean", "original_shape_VoxelVolume"]
    measurements = {
        "schema_version": 1,
        "features": {
            name: {
                "definition": name,
                "unit": unit,
                "roi": "synthetic target",
                "discretization": "not_applicable",
                "normalization": "none",
                "implementation": protocol["profile"],
            }
            for name, unit in zip(predictors, ("HU", "mm3"))
        },
    }

    def extract(station, base_seed, count):
        station.mkdir()
        rows = []
        for index in range(count):
            name = f"{station.name}-{index:02d}"
            source = station / (name + "-source")
            output = station / name
            fixture.write_fixture(source, base_seed + index, "CT")
            convert_rtstruct(
                source / "images",
                source / "rtstruct.dcm",
                output,
                sample_id=name,
                patient_id=name,
                roi_number=1,
            )
            image = rad.image.read_nifti(output / "image.nii.gz")
            mask = rad.mask.read_nifti(output / "mask.nii.gz")
            sample = rad.ImageSample(dict(sample_id=name, patient_id=name), image, mask)
            frame = sample.extract(protocol).features
            assert frame.shape == (1, 108)  # ID and the 107 Original features
            rows.append(frame[["ID", *predictors]])
        table = pd.concat(rows, ignore_index=True)
        table["patient_id"] = table.ID
        return table

    a, b = tmp_path / "A", tmp_path / "B"
    train, external = extract(a, 20, 12), extract(b, 50, 4)
    train["group"] = "train"
    train["target"] = ["1" if i % 2 == 0 else "0" for i in range(len(train))]
    result = rad.train_models(
        train,
        "target",
        predictors,
        backend="rust",
        models=["LR"],
        classes=["0", "1"],
        cv=3,
        inner_cv=2,
        input_protocol=measurements,
    )
    original = result.models["LR"]
    artifact = b / "inference.rad-inference"
    original.export_inference(artifact)
    external["group"] = "external_B"
    external.to_csv(b / "data.csv", index=False)
    study = b / "study.json"
    study.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "table": "data.csv",
                "id_column": "ID",
                "patient_column": "patient_id",
                "cohort_column": "group",
                "outcome_column": None,
                "numeric_features": predictors,
                "categorical_features": [],
                "input_protocol": measurements,
            }
        ),
        encoding="utf8",
    )
    fitted = rad.load_inference(artifact)
    expected = original.predict(external, input_protocol=measurements).dataframe
    got = fitted.predict(external, input_protocol=measurements).dataframe
    np.testing.assert_array_equal(expected.probability, got.probability)
    locking = subprocess.run(
        [
            sys.executable,
            external_validation.__file__,
            "predict",
            "--model",
            str(artifact),
            "--study",
            str(study),
            "--study-type",
            "synthetic",
            "--output",
            str(b / "locked"),
        ],
        cwd=b,
        text=True,
        capture_output=True,
        check=True,
    )
    anchor = json.loads(locking.stdout.strip().splitlines()[-1])["sha256"]
    labels = b / "labels.csv"
    pd.DataFrame({"ID": external.ID, "target": ["1", "0", "1", "0"]}).iloc[::-1].to_csv(
        labels, index=False
    )
    subprocess.run(
        [
            sys.executable,
            external_validation.__file__,
            "evaluate",
            "--run",
            str(b / "locked"),
            "--expected-lock-sha256",
            anchor,
            "--labels",
            str(labels),
            "--output",
            str(b / "evaluated"),
        ],
        cwd=b,
        check=True,
    )
    metrics = json.loads((b / "evaluated" / "metrics.json").read_bytes())
    assert metrics["overall"]["scored"] == 4
    assert metrics["by_center"]["external_B"]["events"] == 2
