"""Image-to-feature acceptance that needs no Python imaging/model backend."""

import builtins
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics._backend import try_native


def write_nifti(path, values, shape=(3, 2)):
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, len(shape), *shape, *([1] * (7 - len(shape))))
    struct.pack_into("<hh", header, 70, 64, 64)
    struct.pack_into("<8f", header, 76, 1, 2, 3, 4, 1, 1, 1, 1)
    struct.pack_into("<ff", header, 108, 352, 1)
    header[123] = 2
    struct.pack_into("<h", header, 254, 1)
    for offset, value in ((280, 2), (300, 3), (320, 4)):
        struct.pack_into("<f", header, offset, value)
    header[344:348] = b"n+1\0"
    Path(path).write_bytes(header + struct.pack("<" + "d" * len(values), *values))


def test_recipe_manifest_joins_zero_padded_ids_and_preserves_nonselected_tissue(tmp_path):
    if try_native() is None:
        pytest.skip("native image reader required")
    dims = (5, 5, 5)
    write_nifti(tmp_path / "image.nii", list(range(125)), dims)
    labels = np.zeros(dims, dtype=int)
    labels[1:4, 1:4, 1:4] = 2
    labels[1:4, 1:4, 4] = 1
    write_nifti(tmp_path / "mask.nii", labels.ravel().tolist(), dims)
    source = rad.recipes.templates(6, tmp_path / "inputs")
    patients = source / "patients.csv"
    with patients.open("a", encoding="utf8") as stream:
        stream.write("002,train,0\n001,val,1\n")
    images = source / "CT.csv"
    with images.open("a", encoding="utf8") as stream:
        stream.write("A,001,../image.nii,../mask.nii,1\nB,002,../image.nii,../mask.nii,2\n")
    cohort = rad.recipes.prepare(6, data=patients, images={"CT": images}, synthetic=True)
    assert cohort.data.patient_id.tolist() == ["002", "001"]
    assert cohort.audit.label.tolist() == [2, 1]
    selected = cohort.images["CT"][0]
    np.testing.assert_array_equal(selected.mask.array == 1, labels == 2)
    region = rad.regions.extract(selected, rings_mm=(3,), bin_count=16)
    assert not (region.masks["ring-1-0-3mm"] & (labels == 1)).any()


def test_header_audit_reports_unknown_units_and_grid_disagreement_without_voxel_reads(tmp_path):
    if try_native() is None:
        pytest.skip("native header reader required")
    for name in ("image", "mask"):
        path = tmp_path / (name + ".nii")
        write_nifti(path, [1] * 27, (3, 3, 3))
        header = bytearray(path.read_bytes()[:352])
        header[123] = 0
        if name == "mask":
            struct.pack_into("<f", header, 292, 2)
        # Deliberately omit all voxel values. A header check cannot validate content.
        path.write_bytes(header)
    geometry = rad.io.read_nifti_geometry(tmp_path / "image.nii")
    assert geometry["unit"] == "unknown"
    assert tuple(geometry["shape"]) == (3, 3, 3)
    cohort = pd.DataFrame(
        [dict(ID="i", patient_id="p", image=tmp_path / "image.nii", mask=tmp_path / "mask.nii")]
    )
    for mode in (True, False):
        audit = rad.multimodal.audit({"MR": cohort}, headers_only=mode)
        assert not audit.loc[0, "unit_known"] and not audit.loc[0, "matching_headers"]
        assert not audit.loc[0, "content_checked"]
        assert pd.isna(audit.loc[0, "shared_across_patients"])
        assert audit.loc[0, "status"] == "unknown_unit" and "image_sha256" not in audit
    with pytest.raises(ValueError):
        rad.io.read_image(tmp_path / "image.nii")


def firstorder_config(labels):
    return dict(
        extraction=dict(
            profile="python_golden_v1",
            discretization=dict(method="fixed_width", width=1),
            aggregation="direction_mean",
            gldm_alpha=0,
            voxel_array_shift=0,
        ),
        labels=labels,
        preparation=[],
        families=["firstorder"],
    )


@pytest.fixture
def samples(tmp_path):
    if try_native() is None:
        pytest.skip("Native extension is not built.")
    write_nifti(tmp_path / "image.nii", [1, 1, 2, 2, 3, 3])
    write_nifti(tmp_path / "mask.nii", [1] * 6)
    (tmp_path / "cohort.csv").write_text(
        "sample_id,patient_id,image,mask\nB,P1,image.nii,mask.nii\nA,P1,image.nii,mask.nii\n"
    )
    return rad.read_cohort(tmp_path / "cohort.csv")


def test_package_import_does_not_import_reference_or_imaging_packages():
    code = (
        "import sys; import ov_radiomics as rad; assert not"
        ' set(["sklearn","statsmodels","scipy","joblib","radiomics","SimpleITK"]) &'
        " set(sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_api_threads_and_cache_without_reference_imports(samples, tmp_path, monkeypatch):
    original_import = builtins.__import__
    forbidden = {"sklearn", "statsmodels", "scipy", "joblib", "radiomics", "SimpleITK"}

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in forbidden:
            raise AssertionError("Native extraction attempted Python backend import: " + name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    first = rad.extract(
        samples,
        backend="rust",
        profile="python_golden_v1",
        bin_width=1,
        n_jobs=1,
        cache=tmp_path / "cache",
    )
    second = rad.extract(
        samples,
        backend="rust",
        profile="python_golden_v1",
        bin_width=1,
        n_jobs=3,
        cache=tmp_path / "cache",
    )
    pd.testing.assert_frame_equal(first.features, second.features)
    pd.testing.assert_frame_equal(first.features, rad.extract(samples, bin_width=1).features)
    qc = rad.check_images(samples)
    assert qc.ok.all() and qc.roi_voxels.tolist() == [6, 6]
    assert list(first.features.ID) == ["A", "B"]
    assert list(first.diagnostics.patient_id) == ["P1", "P1"]
    assert first.features.original_firstorder_Mean.tolist() == [2.0, 2.0]
    assert first.config["implementation_sha256"] == second.config["implementation_sha256"]
    assert first.config["cache_summary"] == dict(
        enabled=True, hits=0, misses=2, rejected=0, write_failures=0
    )
    assert second.config["cache_summary"] == dict(
        enabled=True, hits=2, misses=0, rejected=0, write_failures=0
    )


def test_failures_remain_rows_and_auto_does_not_change_algorithm(samples):
    changed = samples.copy()
    changed.loc[0, "image"] = "missing-image.nii"
    result = rad.extract(changed, backend="auto", bin_width=1, on_error="record")
    assert len(result.features) == 2
    assert not result.diagnostics.loc[result.diagnostics.ID == "B", "ok"].item()
    assert result.features.loc[result.features.ID == "B", "original_firstorder_Mean"].isna().all()
    with pytest.raises(RuntimeError, match="B:"):
        rad.extract(changed, backend="rust", bin_width=1)
    with pytest.raises(ValueError, match="explicit bin_width"):
        rad.extract(samples, backend="auto")
    with pytest.raises(ValueError, match="Unsupported native configuration"):
        rad.extract(samples, params={"imageType": {"Wavelet": {}}}, backend="auto")


def test_native_preparation_and_strict_configuration(samples):
    config = dict(
        extraction=dict(
            profile="python_golden_v1",
            discretization=dict(method="fixed_width", width=1),
            aggregation="direction_mean",
            gldm_alpha=0,
            voxel_array_shift=0,
        ),
        labels=[1],
        preparation=[dict(operation="resegment", lower=2, upper=3)],
    )
    result = rad.extract(samples, params=config, backend="rust")
    assert result.features.original_firstorder_Mean.tolist() == [2.5, 2.5]
    assert result.features.original_shape_basic_VoxelCount.tolist() == [6, 6]
    config["unsupported_filter"] = "LoG"
    with pytest.raises(ValueError, match="unknown field"):
        rad.extract(samples, params=config, backend="rust")


def test_per_sample_roi_labels_are_not_silently_ignored(samples, tmp_path):
    write_nifti(tmp_path / "mask.nii", [1, 1, 2, 2, 0, 0])
    changed = samples.copy()
    changed["roi_label"] = [2.0, None]
    result = rad.extract(changed, backend="rust", bin_width=1)
    assert result.features.set_index("ID").original_firstorder_Mean.to_dict() == {
        "A": 1.0,
        "B": 2.0,
    }
    changed.loc[0, "roi_label"] = 2.5
    with pytest.raises(ValueError, match="without truncation"):
        rad.extract(changed, backend="rust", bin_width=1)


@pytest.mark.parametrize("from_json", [False, True])
def test_explicit_label_agrees_with_config_and_row_overrides(samples, tmp_path, from_json):
    write_nifti(tmp_path / "mask.nii", [1, 1, 2, 2, 0, 0])
    config = firstorder_config([2])
    params = config
    if from_json:
        params = tmp_path / "extract.json"
        params.write_text(json.dumps(config))
    cache = tmp_path / "cache"
    default = rad.extract(samples, backend="rust", params=params, cache=cache)
    assert default.features.original_firstorder_Mean.tolist() == [2.0, 2.0]
    with pytest.raises(ValueError, match="roi_label conflicts"):
        rad.extract(samples, backend="rust", params=params, roi_label=1, cache=cache)
    samples["roi_label"] = [1, None]
    result = rad.extract(samples, backend="rust", params=params, roi_label=2, cache=cache)
    assert result.features.set_index("ID").original_firstorder_Mean.to_dict() == {
        "A": 2.0,
        "B": 1.0,
    }
    recorded = {
        row["metadata"]["sample_id"]: next(
            json.loads(q["message"]) for q in row["quality"] if q["code"] == "effective_roi_labels"
        )
        for row in result.config["records"]
    }
    assert recorded == {"A": [2], "B": [1]}
    assert result.cache_summary["hits"] == 1
    assert result.cache_summary["misses"] == 1


def test_background_label_rejected_for_prepared_sample_and_batch(samples, tmp_path):
    write_nifti(tmp_path / "mask.nii", [0, 0, 1, 1, 0, 0])
    image = rad.image.read_nifti(tmp_path / "image.nii")
    mask = rad.mask.read_nifti(tmp_path / "mask.nii")
    sample = rad.ImageSample(dict(sample_id="S", patient_id="P"), image, mask)
    config = firstorder_config([1])
    with pytest.raises(ValueError, match="background"):
        sample.extract(config["extraction"], roi_label=0)
    with pytest.raises(ValueError, match="background"):
        rad.extract(samples, backend="rust", bin_width=1, roi_label=0)


@pytest.mark.parametrize("shear", [0.0, 0.001])
def test_float32_oblique_nifti_distance_operations(samples, tmp_path, shear):
    # Compound rotation, anisotropic voxels, and float32 NIfTI-1 sform rows.
    a, b, c = np.deg2rad([11, 27, 43])
    rx = [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
    ry = [[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]
    rz = [[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]
    linear = np.asarray(rz) @ ry @ rx @ np.diag([1, 2, 3])
    linear[:, 1] += shear * linear[:, 0]
    path = tmp_path / "oblique.nii"
    write_nifti(path, list(range(27)), shape=(3, 3, 3))
    data = bytearray(path.read_bytes())
    struct.pack_into("<8f", data, 76, 1, 1, 2, 3, 1, 1, 1, 1)
    for i in range(3):
        struct.pack_into("<4f", data, 280 + 16 * i, *linear[i], 0)
    path.write_bytes(data)
    image = rad.image.read_nifti(path)
    labels = np.zeros((3, 3, 3), dtype=np.uint32)
    labels[1, 1, 1] = 1
    mask = rad.mask.from_array(labels, geometry=image.geometry)
    flagged = any(q["code"] == "sheared_affine" for q in image.geometry["diagnostics"])
    assert flagged == bool(shear)
    if shear:
        with pytest.raises(ValueError, match="Sheared affine"):
            rad.image.resample_spacing(image, [2, 2, 2])
        with pytest.raises(ValueError, match="Sheared affine"):
            rad.mask.peritumoral_ring(mask, outer_mm=1.5)
    else:
        grid = rad.image.resample_spacing(image, [2, 2, 2]).geometry
        np.testing.assert_allclose(np.linalg.norm(np.asarray(grid["affine"])[:3, :3], axis=0), 2)
        ring = rad.mask.peritumoral_ring(mask, outer_mm=1.5)
        expected = np.zeros_like(labels)
        expected[1, 1, [0, 2]] = 1
        np.testing.assert_array_equal(ring.array, expected)
