"""Opt-in whole-image filtering coupled to native 3D feature measurement."""

import csv
import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import filters

pytestmark = pytest.mark.usefixtures("native_backend")
GOLDEN = Path(__file__).resolve().parents[1] / "golden"
REFERENCE = json.loads((GOLDEN / "filters_v1/reference.json").read_text(encoding="utf8"))


def make_sample(case, *, unit="mm", scale=1.0):
    spacing = np.array(case["spacing_xyz"]) * scale
    volume = rad.image.from_array(
        np.reshape(case["image"], case["shape_zyx"]),
        affine=np.diag([*spacing, 1.0]),
        spatial_unit=unit,
    )
    roi = rad.mask.from_array(np.reshape(case["mask"], case["shape_zyx"]), geometry=volume.geometry)
    return rad.ImageSample(dict(sample_id="0001", patient_id="P01"), volume, roi)


def require_standard():
    pytest.importorskip("pywt")
    pytest.importorskip("SimpleITK")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.filterwarnings("ignore::DeprecationWarning:radiomics.imageoperations")
def test_lbp_harmonics_preserve_percentile_ties_against_independent_images(seed):
    """Discrete CT-like intensities put many voxels exactly on the trim boundaries."""
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("trimesh")
    special = pytest.importorskip("scipy.special")
    operations = pytest.importorskip("radiomics.imageoperations")
    if not hasattr(special, "sph_harm"):
        pytest.skip("PyRadiomics 3.0.1 requires the legacy SciPy harmonic entry point.")
    values = np.random.default_rng(seed).integers(-5, 27, size=(11, 13, 15)).astype(float)
    labels = np.zeros(values.shape, dtype=np.uint8)
    labels[1:-1, 1:-1, 1:-1] = 1
    image = rad.image.from_array(values, affine=np.eye(4), spatial_unit="mm")
    mask = rad.mask.from_array(labels, geometry=image.geometry)
    sample = rad.ImageSample(dict(sample_id="LBP", patient_id="phantom"), image, mask)
    measured = filters.extract(sample, profile="lbp3d", bin_width=1).features.iloc[0]
    reference = operations.getLBP3DImage(
        sitk.GetImageFromArray(values), sitk.GetImageFromArray(labels), label=1
    )
    observed = []
    for volume, name, _ in reference:
        if name not in ("lbp-3D-m1", "lbp-3D-m2"):
            continue
        observed.append(name)
        x = sitk.GetArrayFromImage(volume)[labels == 1]
        low, high = np.percentile(x, [10, 90])
        trimmed = x[(x >= low) & (x <= high)]
        expected = np.abs(trimmed - trimmed.mean()).mean()
        assert measured[name + "_firstorder_RobustMeanAbsoluteDeviation"] == pytest.approx(
            expected, rel=1e-8, abs=1e-10
        )
    assert observed == ["lbp-3D-m1", "lbp-3D-m2"]


@pytest.mark.parametrize("profile,count", [("pointwise", 479), ("transforms", 572)])
def test_native_transforms_match_reference_without_optional_image_packages(profile, count):
    case = REFERENCE["cases"][0]
    sample = make_sample(case)
    before = sample.image.array.copy()
    result = filters.extract(sample, profile=profile, bin_width=case["settings"]["binWidth"])
    expected = {
        k: v
        for k, v in case["features"].items()
        if k.startswith(("original_", "square_", "squareroot_", "logarithm_", "exponential_"))
        or (profile == "transforms" and k.startswith("gradient_"))
    }
    assert len(expected) == len(result.feature_table.definitions) == count
    actual = result.features.set_index("ID").iloc[0]
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=1e-10, rel=1e-8), key
    np.testing.assert_array_equal(before, sample.image.array)
    software = result.feature_table.effective_parameters["workflow"]["filters"]["software"]
    assert set(software) == {"numpy"}


@pytest.mark.parametrize("shape", [(7, 8, 9), (1, 7, 2), (27, 33, 49)])
def test_native_gradient_matches_simpleitk_at_edges_and_interior(shape, native_backend):
    sitk = pytest.importorskip("SimpleITK")
    rng = np.random.default_rng(623)
    spacing = (0.81, 1.303, 4.552)
    for values in [rng.normal(size=shape), rng.integers(-2, 3, size=shape).astype(float)]:
        volume = sitk.GetImageFromArray(values)
        volume.SetSpacing(spacing)
        expected = sitk.GetArrayFromImage(sitk.GradientMagnitude(volume))
        actual = native_backend.intensity_transform(values, "gradient", spacing)
        np.testing.assert_array_equal(actual, expected)


def test_gradient_uses_physical_spacing_and_is_invariant_to_rigid_grid_orientation():
    case = REFERENCE["cases"][0]
    source = make_sample(case)
    affine = source.image.affine
    affine[:3, :] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, -1]]) @ affine[:3, :] / 1000
    rotated = rad.image.from_array(source.image.array, affine=affine, spatial_unit="m")
    labels = rad.mask.from_array(source.mask.array, geometry=rotated.geometry)
    sample = rad.ImageSample(source.metadata, rotated, labels)
    options = dict(profile="gradient", bin_width=3.25)
    expected = filters.extract(source, **options).features.filter(regex="^gradient_")
    actual = filters.extract(sample, **options).features.filter(regex="^gradient_")
    assert expected.shape == (1, 93)
    pd.testing.assert_frame_equal(actual, expected)


def test_typed_filter_boundary_detaches_arrays_and_rejects_ambiguous_layout(native_backend):
    source = np.arange(24, dtype="float64").reshape(2, 3, 4)
    expected = np.square(source) / source.max()
    transformed = native_backend.intensity_transform(source, "square")
    source.fill(42)
    np.testing.assert_allclose(transformed, expected)
    transformed.fill(0)
    assert np.all(source == 42)
    with pytest.raises(ValueError, match="C-contiguous"):
        native_backend.intensity_transform(source[:, :, ::2], "square")
    with pytest.raises(ValueError, match="finite"):
        native_backend.intensity_transform(np.full_like(source, np.inf), "square")
    with pytest.raises(ValueError, match="unknown variant"):
        native_backend.intensity_transform(source, "made-up")
    with pytest.raises(ValueError, match="spacing"):
        native_backend.intensity_transform(source, "gradient")


@pytest.mark.parametrize(
    "case_index,profile,count", [(0, "standard", 1130), (0, "all", 1967), (1, "standard", 1688)]
)
def test_profiles_against_independent_pyradiomics_301(case_index, profile, count):
    require_standard()
    if profile == "all":
        pytest.importorskip("skimage.feature")
        pytest.importorskip("trimesh")
        pytest.importorskip("scipy")
    assert REFERENCE["software"]["PyRadiomics"].lstrip("v") == "3.0.1"
    case = REFERENCE["cases"][case_index]
    settings, kinds = case["settings"], case["image_types"]
    result = filters.extract(
        make_sample(case),
        profile=profile,
        bin_width=settings["binWidth"],
        roi_label=case["roi_label"],
        sigmas=kinds["LoG"]["sigma"],
        wavelet=kinds["Wavelet"]["wavelet"],
        levels=kinds["Wavelet"]["level"],
        voxel_array_shift=settings["voxelArrayShift"],
    )
    expected = {
        k: v
        for k, v in case["features"].items()
        if profile == "all" or k.startswith(("original_", "wavelet", "log-sigma-"))
    }
    actual = result.features.set_index("ID").iloc[0]
    assert len(expected) == len(actual) == count
    assert set(actual.index) == set(expected)
    assert sum("_shape_" in name for name in actual.index) == 14
    assert list(actual.index[:107]) == sorted(k for k in expected if k.startswith("original_"))
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=1e-10, rel=1e-8), key


def test_physical_sigma_uses_mm_for_equivalent_inputs_and_rejects_missing_scales():
    pytest.importorskip("SimpleITK")
    case = REFERENCE["cases"][0]
    options = dict(profile="log", bin_width=3.25)
    mm = filters.extract(make_sample(case), **options)
    meters = filters.extract(make_sample(case, unit="m", scale=0.001), **options)
    pd.testing.assert_frame_equal(mm.features, meters.features)
    with pytest.raises(RuntimeError, match="LoG sigma"):
        filters.extract(make_sample(case), sigmas=[1, 35], **options)
    recorded = filters.extract(make_sample(case), sigmas=[1, 35], on_error="record", **options)
    assert recorded.config["status"] == "empty" and recorded.feature_table is None
    assert list(recorded.features.columns) == ["ID"]
    assert "LoG sigma" in recorded.diagnostics.error.item()


def test_transforms_fit_the_entire_field_after_preparation_and_retain_the_selected_roi():
    case = REFERENCE["cases"][1]
    sample = make_sample(case)
    operations = [dict(operation="clip_range", lower=-2.0, upper=6.0)]
    result = filters.extract(
        sample, profile="square", bin_width=2, roi_label=3, preparation=operations
    )
    expected = (np.clip(sample.image.array, -2, 6) ** 2 / 6)[sample.mask.array == 3]
    assert result.features.square_firstorder_Mean.item() == pytest.approx(expected.mean())
    assert len(result.feature_table.definitions) == 200
    workflow = result.feature_table.effective_parameters["workflow"]
    assert workflow["preparation"] == operations
    assert workflow["filters"]["roi_label"] == 3
    with pytest.raises(RuntimeError, match="spatial units"):
        filters.extract(make_sample(case, unit="unknown"), profile="square", bin_count=16)


def test_explicit_header_rounding_limit_preserves_labels_and_rejects_true_misregistration():
    sample = make_sample(REFERENCE["cases"][0])
    source = sample.image
    geometry = source.geometry
    geometry["affine"][0][3] += 0.0001
    shifted = rad.mask.from_array(sample.mask.array, geometry=geometry)
    for limit in (0.0, 0.00001):
        with pytest.raises(ValueError, match="grids differ"):
            filters.align_mask(source, shifted, limit)
    corrected, drift, changed = filters.align_mask(source, shifted, 0.001)
    assert changed and drift == pytest.approx(0.0001)
    np.testing.assert_array_equal(corrected.array, sample.mask.array)
    np.testing.assert_array_equal(corrected.affine, source.affine)
    geometry["affine"][0][3] = 1.0
    displaced = rad.mask.from_array(sample.mask.array, geometry=geometry)
    with pytest.raises(ValueError, match="grids differ"):
        filters.align_mask(source, displaced, 2.0)


def cohort(tmp_path, *, wrong_label=False):
    path = tmp_path / "cohort.csv"
    source = GOLDEN / "ibsi_digital_v1"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "patient_id", "center", "image", "mask", "roi_label"])
        for i in (2, 1):
            writer.writerow(
                [
                    f"00{i}",
                    f"P{i}",
                    "Site1",
                    source / "image.nii.gz",
                    source / "mask.nii.gz",
                    9 if i == 2 and wrong_label else 1,
                ]
            )
    return path


def test_standard_cli_round_trip_and_column_specific_input_protocol(tmp_path):
    require_standard()
    path = cohort(tmp_path)
    out = tmp_path / "filtered table"
    command = [
        sys.executable,
        "-m",
        "ov_radiomics.filters",
        "--cohort",
        str(path),
        "--output",
        str(out),
        "--bin-count",
        "12",
        "--labels",
        "7",
        "--n-jobs",
        "2",
        "--preview-samples",
        "1",
    ]
    subprocess.run(command, check=True)
    receipt = json.loads((out / "provenance.json").read_text(encoding="utf8"))
    assert receipt["n_input"] == receipt["n_included"] == 2 and receipt["n_excluded"] == 0
    assert receipt["feature_count"] == 1130
    assert (out / receipt["previews"][0]["path"]).is_file()
    assert (out / "failures.csv").read_text(encoding="utf8").count("\n") == 1
    table = rad.read_feature_table(out / "features.csv")
    expected = filters.extract(path, bin_count=12)
    pd.testing.assert_frame_equal(table.features, expected.features)
    assert table.metadata.sample_id.tolist() == ["001", "002"]
    assert table.metadata.patient_id.tolist() == ["P1", "P2"]
    assert table.metadata.center.tolist() == ["Site1", "Site1"]
    (out / "clinical.csv").write_text(
        "sample_id,cohort,target\n002,train,1\n001,train,0\n", encoding="utf8"
    )
    study = rad.read_study(
        dict(
            schema_version=1,
            table="features.csv",
            feature_manifest="features.csv.manifest.json",
            clinical="clinical.csv",
            clinical_key="sample",
            clinical_id_column="sample_id",
            outcome_column="target",
            numeric_features=["wavelet-LLH_glcm_Contrast", "original_shape_MeshVolume"],
        ),
        base=out,
    )
    assert study.dataframe.target.tolist() == ["0", "1"]
    protocol = study.dataframe.attrs["input_protocol"]["features"]
    texture = protocol["wavelet-LLH_glcm_Contrast"]
    assert texture["discretization"] == dict(method="fixed_count", count=12)
    assert texture["calculation"]["filter"]["wavelet"] == "coif1"
    assert texture["calculation"]["aggregation"] == "direction_mean"
    assert texture["roi"] == {"label": 1}
    assert protocol["original_shape_MeshVolume"]["unit"] == "mm3"
    assert protocol["original_shape_MeshVolume"]["discretization"] == "not_applicable"
    # A matching header alone does not establish the extraction protocol.
    name = "wavelet-LLH_glcm_Contrast"
    model_frame = pd.DataFrame(
        [
            dict(
                ID=f"S{i}",
                patient_id=f"P{i}",
                group="train",
                target=str(i % 2),
                **{name: (i * 3) % 7},
            )
            for i in range(24)
        ]
    )
    model_frame.attrs["input_protocol"] = dict(schema_version=1, features={name: texture})
    model = rad.train_models(
        model_frame, "target", [name], backend="rust", classes=["0", "1"], cv=3, inner_cv=2
    ).models["LR"]
    conflicting = dict(texture, calculation=dict(texture["calculation"]))
    conflicting["calculation"]["filter"] = dict(texture["calculation"]["filter"], wavelet="db2")
    report = model.check_input_protocol(dict(schema_version=1, features={name: conflicting}))
    assert report["status"] == "conflict"
    assert [(d["feature"], d["field"]) for d in report["conflicts"]] == [(name, "calculation")]
    with pytest.raises(SystemExit):
        filters.main(command[3:])


def test_recorded_failure_never_enters_native_feature_table(tmp_path):
    path = cohort(tmp_path, wrong_label=True)
    result = filters.extract(path, profile="square", bin_count=10, on_error="record")
    assert result.config["status"] == "partial"
    assert result.config["n_included"] == result.config["n_excluded"] == 1
    assert result.features.set_index("ID").loc["002"].isna().all()
    assert result.feature_table.metadata.sample_id.tolist() == ["001"]
    assert result.diagnostics.set_index("ID").loc["002", "error"]


def test_typed_nifti_reader_audits_header_correction_and_preserves_original_values(tmp_path):
    rows = rad.read_cohort(cohort(tmp_path))
    expected = filters.extract(rows, profile="original", bin_count=16)
    raw = bytearray(gzip.decompress(Path(rows.loc[0, "mask"]).read_bytes()))
    struct.pack_into("<f", raw, 292, 0.0001)  # srow_x translation in a copy of the phantom
    shifted = tmp_path / "rounded-mask.nii"
    shifted.write_bytes(raw)
    rows.loc[0, "mask"] = str(shifted)
    with pytest.raises(RuntimeError, match="grids differ"):
        filters.extract(rows, profile="original", bin_count=16)
    corrected = filters.extract(rows, profile="original", bin_count=16, max_header_drift_mm=0.001)
    pd.testing.assert_frame_equal(corrected.features, expected.features)
    assert corrected.features.shape == (2, 108)
    assert corrected.diagnostics.mask_resampled.sum() == 1
    assert corrected.diagnostics.header_drift_mm.max() == pytest.approx(0.0001)
    assert corrected.feature_table.effective_parameters["workflow"]["extraction"]["profile"] == (
        "python_original_v1"
    )
    sample, drift, changed = rad.ImageSample._from_nifti(
        {"sample_id": "002", "patient_id": "P2"}, rows.loc[0, "image"], shifted, 0.001
    )
    assert sample.metadata["sample_id"] == "002"
    assert changed and drift == pytest.approx(0.0001)
    assert not sample.image.array.flags.writeable and not sample.mask.array.flags.writeable


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(bin_width=1, bin_count=2),
        dict(bin_width=float("nan")),
        dict(bin_count=2.2),
        dict(bin_count=8, profile="made-up"),
        dict(bin_count=8, profile="log", sigmas=[]),
        dict(bin_count=8, profile="log", sigmas=[1.0, 1.0]),
        dict(bin_count=8, profile="log", sigmas=[-1.0]),
        dict(bin_count=8, profile="wavelet", levels=0),
    ],
)
def test_invalid_profiles_are_rejected_before_measurement(kwargs):
    with pytest.raises(ValueError):
        filters.extract(make_sample(REFERENCE["cases"][0]), **kwargs)
