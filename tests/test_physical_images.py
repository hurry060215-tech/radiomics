"""Controlled oblique geometry, deformation and MR bias regressions."""

import numpy as np
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")
pytest.importorskip("SimpleITK")


def shifted(shift=0):
    z, y, x = np.indices((20, 26, 30))
    radius = ((x - 12 - shift) / 5) ** 2 + ((y - 14) / 4) ** 2 + ((z - 8) / 4) ** 2
    second = ((x - 18 - shift) / 3) ** 2 + ((y - 8) / 3) ** 2 + ((z - 12) / 3) ** 2
    values = 10 + 80 * np.exp(-radius) + 25 * np.exp(-second)
    affine = np.array(
        [[0.0, -1.0, 0.0, 30.0], [1.0, 0.0, 0.0, -10.0], [0.0, 0.0, 1.2, 5.0], [0, 0, 0, 1.0]]
    )
    image = rad.image.from_array(values, affine=affine, spatial_unit="mm")
    return image, rad.mask.from_array(3 * (radius < 1), geometry=image.geometry)


@pytest.mark.parametrize("ext", [".mha", ".mhd", ".nrrd", ".nii.gz"])
def test_exchange_preserves_array_grid_labels_and_existing_files(tmp_path, ext):
    source, roi = shifted()
    a = tmp_path / ("image" + ext)
    b = tmp_path / ("mask" + ext)
    rad.io.write_volume(source, a)
    rad.io.write_volume(roi, b)
    restored = rad.io.read_sample(a, b, sample_id="0001", patient_id="P")
    np.testing.assert_allclose(restored.image.affine, source.affine, atol=1e-6)
    np.testing.assert_array_equal(restored.image.array, source.array)
    np.testing.assert_array_equal(restored.mask.array, roi.array)
    with pytest.raises(FileExistsError):
        rad.io.write_volume(roi, b)


@pytest.mark.parametrize("method", ["rigid", "affine", "bspline"])
def test_known_displacement_and_reloaded_physical_transform(tmp_path, method):
    fixed, truth = shifted()
    moving, roi = shifted(2)
    registration = rad.pp.register(
        fixed,
        moving,
        method=method,
        metric="mean_squares",
        iterations=35,
        fixed_mask=truth,
        moving_mask=roi,
        mesh_size=2,
    )
    assert registration.qc["after"]["foreground_dice"] > 0.93
    assert registration.qc["after"]["correlation"] > registration.qc["before"]["correlation"]
    assert set(np.unique(registration.mask.array)) == {0, 3}
    np.testing.assert_array_equal(registration.propagate(roi).array, registration.mask.array)
    folder = registration.save(tmp_path / method)
    restored = rad.pp.load_registration(folder, fixed, moving, moving_mask=roi)
    np.testing.assert_allclose(restored.image.array, registration.image.array, atol=1e-9)
    np.testing.assert_array_equal(restored.mask.array, registration.mask.array)
    assert (folder / "overlay.png").is_file()
    with pytest.raises(FileExistsError):
        registration.save(folder)


def test_n4_inverts_smooth_multiplicative_bias_and_restores_grid():
    z, y, x = np.indices((20, 28, 32))
    roi = (x - 16) ** 2 + (y - 14) ** 2 + (z - 10) ** 2 < 9**2
    raw = (100 + np.random.default_rng(42).normal(size=x.shape)) * np.exp((x - 16) / 42)
    volume = rad.image.from_array(raw, spatial_unit="mm")
    masked = rad.mask.from_array(roi, geometry=volume.geometry)
    corrected, bias = rad.pp.n4(volume, masked, iterations=(12, 10), shrink=1, return_bias=True)
    np.testing.assert_allclose(corrected.array * bias.array, raw, atol=1e-6)
    assert corrected.array[roi].std() < raw[roi].std()
    with pytest.raises(ValueError, match="positive"):
        rad.pp.n4(rad.image.from_array(-raw, spatial_unit="mm"), masked)
