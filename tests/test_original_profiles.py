"""Compare full named feature rows to frozen, independently computed PyRadiomics 3.0.1 outputs."""

import json
from pathlib import Path

import numpy as np
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")
FIXTURES = Path(__file__).resolve().parents[1] / "golden" / "original_v1"
REFERENCE = json.loads((FIXTURES / "statistics-reference.json").read_text(encoding="utf8"))


def prepared(case):
    shape = case["shape_zyx"]
    affine = np.eye(4)
    for i, spacing in enumerate(case["spacing_xyz"]):
        affine[i, i] = spacing
    image = rad.image.from_array(
        np.array(case["image"], dtype=float).reshape(shape), affine=affine, spatial_unit="mm"
    )
    roi = rad.mask.from_array(
        np.array(case["mask"], dtype=np.uint32).reshape(shape), geometry=image.geometry
    )
    return rad.ImageSample(dict(sample_id=case["name"], patient_id="synthetic"), image, roi)


def config(case, profile):
    return dict(
        profile=profile,
        discretization=dict(method="fixed_width", width=case["bin_width"]),
        aggregation="direction_mean",
        gldm_alpha=0,
        voxel_array_shift=case["voxel_array_shift"],
    )


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: c["name"])
def test_original93_matches_frozen_pyradiomics(case):
    sample = prepared(case)
    table = sample.extract(config(case, "python_original93_v1")).features.set_index("ID")
    expected = case["features"]
    assert set(table.columns) == set(expected) and len(expected) == 93
    for name, value in expected.items():
        assert table[name].item() == pytest.approx(value, abs=1e-10, rel=1e-8), name
    legacy = sample.extract(config(case, "python_golden_v1")).features.set_index("ID")
    assert legacy.shape[1] == 66
    assert len(set(legacy).intersection(table)) == 55
    np.testing.assert_array_equal(
        legacy[sorted(set(legacy).intersection(table))],
        table[sorted(set(legacy).intersection(table))],
    )


def test_original93_family_selection():
    case = REFERENCE["cases"][0]
    sample = prepared(case)
    cfg = config(case, "python_original93_v1")
    full = sample.extract(cfg).features
    for family, count in [
        ("firstorder", 18),
        ("glcm", 24),
        ("glrlm", 16),
        ("glszm", 16),
        ("gldm", 14),
        ("ngtdm", 5),
    ]:
        selected = sample.extract(cfg, families=[family]).features
        assert len(selected.columns) == count + 1
        np.testing.assert_array_equal(selected, full[selected.columns])
    with pytest.raises(ValueError, match="outside"):
        sample.extract(cfg, families=["shape_basic"])


SHAPE = json.loads((FIXTURES / "shape-reference.json").read_text(encoding="utf8"))


@pytest.mark.parametrize("case", SHAPE["cases"], ids=lambda c: c["name"])
def test_mesh_shape_matches_frozen_pyradiomics(case):
    sample = prepared(case)
    cfg = config(case, "python_original_v1")
    table = sample.extract(cfg, families=["shape"]).features.set_index("ID")
    expected = case["features"]
    assert set(table.columns) == set(expected) and len(expected) == 14
    for name, value in expected.items():
        assert table[name].item() == pytest.approx(value, abs=1e-10, rel=1e-8), name


def test_original107_full_schema_and_values():
    case = REFERENCE["cases"][0]
    sample = prepared(case)
    expected = {**case["features"], **SHAPE["cases"][0]["features"]}
    table = sample.extract(config(case, "python_original_v1")).features.set_index("ID")
    manifest = json.loads((FIXTURES / "schema.json").read_text(encoding="utf8"))
    assert len(expected) == 107 and set(table.columns) == set(expected)
    assert list(table.columns) == manifest["feature_names"]
    for name, value in expected.items():
        assert table[name].item() == pytest.approx(value, abs=1e-10, rel=1e-8), name
    for profile, unwanted in [
        ("python_original93_v1", "shape"),
        ("python_golden_v1", "shape"),
        ("python_original_v1", "shape_basic"),
    ]:
        with pytest.raises(ValueError, match="outside"):
            sample.extract(config(case, profile), families=[unwanted])


def test_every_binary_cube_mesh_matches_reference_topology():
    values = np.ones((2, 2, 2))
    affine = np.diag([*SHAPE["binary_cube_spacing_xyz"], 1.0])
    image = rad.image.from_array(values, affine=affine, spatial_unit="mm")
    cfg = config(REFERENCE["cases"][0], "python_original_v1")
    columns = ["original_shape_" + name for name in SHAPE["binary_cube_fields"]]
    for bits, expected in enumerate(SHAPE["binary_cubes"], start=1):
        array = np.array([(bits >> i) & 1 for i in range(8)], dtype="uint32").reshape(values.shape)
        mask = rad.mask.from_array(array, geometry=image.geometry)
        sample = rad.ImageSample(dict(sample_id="cube", patient_id="synthetic"), image, mask)
        actual = sample.extract(cfg, families=["shape"]).features[columns].iloc[0].to_numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8, err_msg=f"cube {bits}")


def test_mesh_shape_units_orientation_and_input_boundaries():
    case = SHAPE["cases"][0]
    values = np.array(case["image"], dtype=float).reshape(case["shape_zyx"])
    labels = np.array(case["mask"], dtype=np.uint32).reshape(values.shape)
    cfg = config(case, "python_original_v1")

    def extract(array, roi, affine, unit, family="shape"):
        image = rad.image.from_array(array, affine=affine, spatial_unit=unit)
        mask = rad.mask.from_array(roi, geometry=image.geometry)
        sample = rad.ImageSample(dict(sample_id="transformed", patient_id="synthetic"), image, mask)
        return sample.extract(cfg, families=[family]).features.set_index("ID")

    affine = np.diag([*case["spacing_xyz"], 1.0])
    flip_rotate = (
        np.array([[0, -1, 0, 14], [1, 0, 0, -12], [0, 0, -1, 3], [0, 0, 0, 1]], dtype=float)
        @ affine
    )
    in_meters = flip_rotate.copy()
    in_meters[:3, :] /= 1000
    first = extract(values, labels, affine, "mm")
    np.testing.assert_allclose(
        extract(values, labels, in_meters, "meter"), first, atol=1e-10, rtol=1e-8
    )
    with pytest.raises(ValueError, match="units"):
        extract(values, labels, affine, "unknown")
    shear = affine.copy()
    shear[0, 1] = 0.3
    with pytest.raises(ValueError, match="Sheared"):
        extract(values, labels, shear, "mm")
    with pytest.raises(ValueError, match="3D"):
        extract(values[1], labels[1], affine, "mm")
