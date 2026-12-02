"""Write a deterministic, oblique synthetic CT/MR series and RTSTRUCT; no clinical inputs."""

import argparse
import inspect
import json
import uuid
from pathlib import Path

import numpy as np


def uid(seed, label):
    return "2.25." + str(uuid.uuid5(uuid.NAMESPACE_URL, f"radiomics-fixture/{seed}/{label}").int)


def write_dicom(dataset, path, *, enforce=True):
    """Write Part 10 using the installed pydicom file-writer API."""
    if "enforce_file_format" in inspect.signature(dataset.save_as).parameters:
        dataset.save_as(path, enforce_file_format=enforce)
    else:  # pydicom 2.4
        dataset.is_little_endian = True
        dataset.is_implicit_VR = False
        dataset.save_as(path, write_like_original=not enforce)


def write_fixture(output, seed=17, modality="CT"):
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import (
        CTImageStorage,
        ExplicitVRLittleEndian,
        MRImageStorage,
        RTStructureSetStorage,
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    study, series, frame = [uid(seed, name) for name in ("study", modality, "frame")]
    storage = CTImageStorage if modality == "CT" else MRImageStorage
    columns, rows, slices = 18, 16, 7
    a, b = np.deg2rad([30.0, 15.0])
    u = np.array([np.cos(a), np.sin(a), 0.0])
    v = np.array([-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])
    affine = np.eye(4)
    affine[:3, :3] = np.column_stack([0.9 * u, 1.4 * v, 2.7 * np.cross(u, v)])
    affine[:3, 3] = [-32, 14, 57]

    def to_ds(coords):
        return [format(float(n), ".10g") for n in coords]

    patient = "SYNTHETIC-" + str(seed)

    def dataset(path, kind, instance):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = kind
        meta.MediaStorageSOPInstanceUID = instance
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = kind, instance
        ds.PatientID, ds.PatientName = patient, "Synthetic^Fixture"
        ds.StudyInstanceUID, ds.FrameOfReferenceUID = study, frame
        return ds

    refs = []
    rng = np.random.default_rng(seed)
    y, x = np.indices((rows, columns))
    for k in range(slices):
        # Reverse filename order so a lexical stacking implementation fails.
        path = images / f"slice-{slices - k:02}.dcm"
        sop = uid(seed, f"{modality}-slice-{k}")
        ds = dataset(path, storage, sop)
        ds.Modality, ds.SeriesInstanceUID = modality, series
        ds.InstanceNumber, ds.Rows, ds.Columns = 100 - k, rows, columns
        ds.ImageOrientationPatient = to_ds([*u, *v])
        ds.ImagePositionPatient = to_ds(affine[:3, 3] + k * affine[:3, 2])
        ds.PixelSpacing, ds.SliceThickness = ["1.4", "0.9"], "2.7"
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = ("2", "-1000") if modality == "CT" else ("0.5", "-5")
        raw = (
            520 + seed % 31 + 3 * x + 4 * y + 7 * k + rng.integers(-6, 7, (rows, columns))
        ).astype("<i2")
        ds.PixelData = raw.tobytes()
        write_dicom(ds, path)
        ref = Dataset()
        ref.ReferencedSOPClassUID, ref.ReferencedSOPInstanceUID = storage, sop
        refs.append(ref)

    rt = dataset(output / "rtstruct.dcm", RTStructureSetStorage, uid(seed, "rt-" + modality))
    rt.Modality, rt.SeriesInstanceUID = "RTSTRUCT", uid(seed, "structure-series-" + modality)
    rt.StructureSetLabel = "SYNTHETIC"
    rf, st, se = Dataset(), Dataset(), Dataset()
    rf.FrameOfReferenceUID = frame
    st.ReferencedSOPClassUID, st.ReferencedSOPInstanceUID = "1.2.840.10008.3.1.2.3.1", study
    se.SeriesInstanceUID, se.ContourImageSequence = series, refs
    st.RTReferencedSeriesSequence, rf.RTReferencedStudySequence = [se], [st]
    rt.ReferencedFrameOfReferenceSequence = [rf]
    roi = Dataset()
    roi.ROINumber, roi.ROIName, roi.ReferencedFrameOfReferenceUID = 1, "SYNTHETIC_TARGET", frame
    roi.ROIGenerationAlgorithm = "AUTOMATIC"
    rc = Dataset()
    rc.ReferencedROINumber, rc.ContourSequence = 1, []
    rt.StructureSetROISequence, rt.ROIContourSequence = [roi], [rc]
    expected = np.zeros((columns, rows, slices), dtype=np.uint8)
    for k in range(1, slices - 1):
        xmax = 12 + seed % 3 + k % 2
        # Two closed loops; XOR removes a hole independently of winding.
        for left, top, right, bottom in [(2, 2, xmax, 12), (6, 5, 8, 7)]:
            points = np.array(
                [
                    [left - 0.25, top - 0.25, k, 1],
                    [right + 0.25, top - 0.25, k, 1],
                    [right + 0.25, bottom + 0.25, k, 1],
                    [left - 0.25, bottom + 0.25, k, 1],
                ]
            )
            c = Dataset()
            c.ContourGeometricType, c.NumberOfContourPoints = "CLOSEDPLANAR_XOR", len(points)
            c.ContourImageSequence = [refs[k]]
            c.ContourData = to_ds((points @ affine.T)[:, :3].ravel())
            rc.ContourSequence.append(c)
            expected[left : right + 1, top : bottom + 1, k] ^= 1
    write_dicom(rt, output / "rtstruct.dcm")
    np.save(output / "expected-mask.npy", expected, allow_pickle=False)
    facts = dict(
        synthetic=True,
        seed=int(seed),
        modality=modality,
        roi_number=1,
        roi_name="SYNTHETIC_TARGET",
        shape_xyz=list(expected.shape),
        affine_lps=affine.tolist(),
        roi_voxels=int(expected.sum()),
    )
    (output / "expected.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf8")
    return facts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--modality", choices=("CT", "MR"), default="CT")
    args = parser.parse_args()
    print(json.dumps(write_fixture(args.output, args.seed, args.modality)))
