"""Verify a real OmicVerse DicomSeries handoff using synthetic oblique CT and MR."""

import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _fixture():
    path = Path(__file__).with_name("generate_dicom_fixture.py")
    spec = importlib.util.spec_from_file_location("generate_dicom_fixture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_fixture


def _check_case(ov, rad, root, modality, seed):
    base = root / modality
    info = _fixture()(base, seed, modality)
    images, rt = base / "images", base / "rtstruct.dcm"
    expected_mask = np.load(base / "expected-mask.npy", allow_pickle=False).T
    expected_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(info["affine_lps"])
    ids = dict(sample_id=f"synthetic-{modality}", patient_id=f"study-{seed}")
    converted = root / f"{modality}-reference"
    rad.io.convert_rtstruct(images, rt, converted, **ids, roi_number=1)
    mask = converted / "mask.nii.gz"
    reference = rad.io.read_sample(converted / "image.nii.gz", mask, **ids)
    spec = dict(profile="original", bin_count=16)
    expected = rad.Radiomics.from_images(reference, **spec)
    columns = list(expected.features)
    if len(columns) != 107 or len(set(columns)) != 107:
        raise RuntimeError("The Original profile must contain 107 distinct feature columns.")
    if not np.isfinite(expected.data[columns].to_numpy(dtype=float)).all():
        raise RuntimeError("The reference must be finite for this synthetic image.")

    (series,) = ov.radiology.read_dicom_study(images, load_pixels=modality == "MR")
    results = []
    for name, kwargs in [
        ("nifti", dict(mask=mask)),
        ("rtstruct", dict(series_dir=images, rtstruct=rt, roi_number=1)),
    ]:
        sample, qc = ov.radiomics.io.from_dicom_series(series, **ids, **kwargs, return_qc=True)
        np.testing.assert_allclose(qc["derived_affine_ras_mm"], expected_ras, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(sample.mask.array, expected_mask)
        np.testing.assert_array_equal(sample.image.affine, reference.image.affine)
        np.testing.assert_array_equal(sample.image.array, reference.image.array)
        if qc["frame_check"] != ("verified" if name == "rtstruct" else "not_verified"):
            raise RuntimeError("Unexpected DICOM frame verification result.")
        result = ov.radiomics.Radiomics.from_images(sample, **spec)
        np.testing.assert_array_equal(result.features, expected.features)
        np.testing.assert_array_equal(result.data[columns], expected.data[columns])
        results.append(
            dict(
                modality=modality,
                roi=name,
                roi_voxels=qc["roi_voxels"],
                frame_check=qc["frame_check"],
                source_corner_residual_mm=qc["source_corner_residual_mm"],
                header_drift_mm=qc["header_drift_mm"],
                identical_features=len(columns),
            )
        )
    return results


def check(output):
    """Check installed package access and emit just an aggregate JSON receipt."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    import omicverse as ov

    import ov_radiomics as rad

    if ov.radiomics.io.from_dicom_series is not rad.io.from_dicom_series:
        raise RuntimeError("ov.radiomics must expose the installed radiomics bridge.")
    with TemporaryDirectory() as tmp:
        checks = []
        for seed, modality in enumerate(("CT", "MR"), start=17):
            checks.extend(_check_case(ov, rad, Path(tmp), modality, seed))
    receipt = dict(
        synthetic=True,
        omicverse_version=getattr(ov, "__version__", "source"),
        radiomics_version=rad.__version__,
        identical_features=sum(row["identical_features"] for row in checks),
        checks=checks,
    )
    encoded = json.dumps(receipt, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "receipt.json").open("x", encoding="utf8") as stream:
        stream.write(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory for receipt.json")
    check(parser.parse_args().output)
