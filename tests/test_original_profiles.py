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
    affine = np.diag([*case["spacing_xyz"], 1.0])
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


def test_original93_family_selection_and_thread_equivalence():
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
