"""DICOM SEG with deliberately reversed, sparse source references and an oblique grid."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
nib = pytest.importorskip("nibabel")

from ov_radiomics.dicom import convert_seg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "seg_fixture", ROOT / "tools/generate_dicom_fixture.py"
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def item(**kwargs):
    result = pydicom.dataset.Dataset()
    for key, value in kwargs.items():
        setattr(result, key, value)
    return result


def segmentation(tmp_path, fractional=False):
    fixture.write_fixture(tmp_path / "source")
    directory = tmp_path / "source/images"
    images = [pydicom.dcmread(p) for p in sorted(directory.glob("*.dcm"))]
    first = images[0]
    ds = pydicom.dcmread(directory / "slice-01.dcm")
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.SegmentationStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = fixture.uid(12, "seg")
    ds.SeriesInstanceUID = fixture.uid(12, "seg-series")
    ds.Modality = "SEG"
    ds.BitsAllocated = ds.BitsStored = 8 if fractional else 1
    ds.PixelRepresentation = 0
    ds.HighBit = ds.BitsStored - 1
    ds.SegmentationType = "FRACTIONAL" if fractional else "BINARY"
    if fractional:
        ds.MaximumFractionalValue = 100
        ds.SegmentationFractionalType = "PROBABILITY"
    ds.SegmentSequence = [
        item(SegmentNumber=1, SegmentLabel="Tumor"),
        item(SegmentNumber=2, SegmentLabel="Other"),
    ]

    def ref(i):
        return item(
            ReferencedSOPClassUID=images[i].SOPClassUID,
            ReferencedSOPInstanceUID=images[i].SOPInstanceUID,
        )

    ds.ReferencedSeriesSequence = [
        item(
            SeriesInstanceUID=first.SeriesInstanceUID,
            ReferencedInstanceSequence=[ref(i) for i in range(len(images))],
        )
    ]
    ds.SharedFunctionalGroupsSequence = [
        item(
            PixelMeasuresSequence=[item(PixelSpacing=first.PixelSpacing)],
            PlaneOrientationSequence=[item(ImageOrientationPatient=first.ImageOrientationPatient)],
        )
    ]
    frames = []
    groups = []
    truth = np.load(tmp_path / "source/expected-mask.npy")
    for i in [1, 3, 5, 2, 4, 3]:
        number = 2 if len(frames) == 5 else 1
        frame = (
            truth[:, :, 6 - i].T.copy() if number == 1 else np.ones((ds.Rows, ds.Columns), "uint8")
        )
        frames.append(frame)
        groups.append(
            item(
                DerivationImageSequence=[item(SourceImageSequence=[ref(i)])],
                SegmentIdentificationSequence=[item(ReferencedSegmentNumber=number)],
                PlanePositionSequence=[item(ImagePositionPatient=images[i].ImagePositionPatient)],
            )
        )
    ds.NumberOfFrames = len(groups)
    ds.PerFrameFunctionalGroupsSequence = groups
    ds.PixelData = (
        (np.stack(frames) * 90).tobytes()
        if fractional
        else np.packbits(np.stack(frames).ravel(), bitorder="little").tobytes()
    )
    return ds, truth


def convert(tmp_path, ds, **kwargs):
    path = tmp_path / "seg.dcm"
    fixture.write_dicom(ds, path)
    return convert_seg(
        tmp_path / "source/images",
        path,
        tmp_path / "out",
        sample_id="001",
        patient_id="P",
        segment_number=1,
        **kwargs,
    )


@pytest.mark.parametrize("fractional", [False, True])
def test_seg_uses_source_sops_not_frame_order_and_excludes_other_segments(tmp_path, fractional):
    ds, truth = segmentation(tmp_path, fractional)
    if fractional:
        with pytest.raises(ValueError, match="threshold"):
            convert(tmp_path, ds)
    info = convert(tmp_path, ds, threshold=0.5 if fractional else None)
    np.testing.assert_array_equal(nib.load(tmp_path / "out/mask.nii.gz").get_fdata(), truth)
    assert info["omitted_empty_slices"] == 2
    assert info["volume_mm3"] == pytest.approx(float(truth.sum()) * 0.9 * 1.4 * 2.7)
    assert (tmp_path / "out/overlay.png").exists()


@pytest.mark.parametrize("issue", ["plane", "frame", "missing", "repeat"])
def test_seg_rejects_unverified_sources(tmp_path, issue):
    ds, _ = segmentation(tmp_path)
    frame = ds.PerFrameFunctionalGroupsSequence[0]
    if issue == "plane":
        frame.PlanePositionSequence[0].ImagePositionPatient[1] += 2
    elif issue == "frame":
        ds.FrameOfReferenceUID = fixture.uid(99, "bad")
    elif issue == "missing":
        del frame.DerivationImageSequence
    else:
        ds.PerFrameFunctionalGroupsSequence[-1] = frame
    with pytest.raises(ValueError):
        convert(tmp_path, ds)
    assert not (tmp_path / "out").exists()
