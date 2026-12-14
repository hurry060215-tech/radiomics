"""Measure physical multi-label regions and compare all planar features independently."""

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import regions

pytestmark = pytest.mark.usefixtures("native_backend")


def sample(data, labels, spacing=(0.7, 1.4, 2.3), key="case"):
    image = rad.image.from_array(data, affine=np.diag([*spacing, 1.0]), spatial_unit="mm")
    roi = rad.mask.from_array(labels, geometry=image.geometry)
    return rad.ImageSample(dict(sample_id=key, patient_id="P"), image, roi)


@pytest.mark.parametrize("mode,axis", [("2d", 0), ("2.5d", 0), ("2.5d", 1), ("2.5d", 2)])
@pytest.mark.parametrize("aggregation", ["direction_mean", "merge_matrices"])
def test_independent_planar_features(mode, axis, aggregation):
    sitk = pytest.importorskip("SimpleITK")
    reference = pytest.importorskip("radiomics.featureextractor")
    rng = np.random.default_rng(614)
    shape = (9, 13) if mode == "2d" else (6, 9, 13)
    values = rng.integers(-4, 9, shape).astype(float)
    labels = (rng.uniform(size=shape) > 0.3).astype("uint8")
    image = sitk.GetImageFromArray(values)
    image.SetSpacing([0.7, 1.4, 2.3][: values.ndim])
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(image)
    options = dict(
        binWidth=2.0, additionalInfo=False, force2D=values.ndim == 3, force2Ddimension=axis
    )
    if aggregation == "merge_matrices":
        options.update(weightingNorm="no_weighting")
    extractor = reference.RadiomicsFeatureExtractor(**options)
    extractor.disableAllFeatures()
    for family in ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"):
        extractor.enableFeatureClassByName(family)
    if mode == "2d":
        extractor.enableFeatureClassByName("shape2D")
    expected = extractor.execute(image, mask, label=1)
    panel = regions.extract(
        sample(values, labels), mode=mode, bin_width=2.0, slice_axis=axis, aggregation=aggregation
    )
    actual = panel.features.iloc[0, 3:].to_dict()
    assert set(actual) == set(expected)
    assert len(actual) == (102 if mode == "2d" else 93)
    np.testing.assert_allclose(
        [actual[name] for name in sorted(expected)],
        [float(expected[name]) for name in sorted(expected)],
        atol=1e-10,
        rtol=1e-8,
        equal_nan=True,
    )


def test_planar_pooling_restricts_neighbors_but_keeps_shared_bins():
    labels = np.ones((2, 4, 6), dtype=int)
    img = sample(np.stack((np.zeros((4, 6)), np.ones((4, 6)) * 3)), labels)
    pooled = regions.extract(img, mode="2.5d", bin_width=1)
    assert pooled.features.original_glcm_Contrast.item() == 0.0
    assert pooled.features.original_glszm_LargeAreaEmphasis.item() == 24**2
    assert pooled.features.original_firstorder_Variance.item() == 2.25
    assert regions.extract(img, mode="3d", bin_width=1).features.original_glcm_Contrast.item() > 0.0


def test_slice_aggregation_modes_follow_declared_areas_and_world_spacing():
    values = np.zeros((3, 4, 6))
    values[1] = 9
    labels = np.ones_like(values)
    labels[1, :, 2:] = 0
    labels[2] = 0
    img = sample(values, labels, spacing=(1.0, 2.0, 3.0))
    a, b, c = [
        regions.extract(img, mode="2d", slice_aggregation=mode)
        for mode in ("largest", "mean", "weighted")
    ]
    assert a.qc.selected_slice.item() == 0
    assert a.features.original_shape2D_PixelSurface.item() == 48.0
    assert a.features.original_firstorder_Mean.item() == 0
    assert b.features.original_firstorder_Mean.item() == 4.5
    assert c.features.original_firstorder_Mean.item() == 2.25
    assert b.slices.pixels.tolist() == [24, 8]
    sagittal = regions.extract(img, mode="2d", slice_axis=2)
    assert sagittal.features.original_shape2D_PixelSurface.item() == 48.0
    assert sagittal.qc.unit.item() == "mm3"


def test_multi_label_rings_respect_spacing_organ_and_empty_regions(tmp_path):
    z, y, x = np.indices((9, 11, 15))
    values = z + 2 * y + 3 * x
    labels = np.zeros_like(values)
    labels[3:6, 4:7, 6:9] = 1
    labels[3:6, 4:7, 10:12] = 2
    img = sample(values, labels, spacing=(1.0, 2.0, 4.0))
    organ = rad.mask.from_array(y <= 6, geometry=img.image.geometry)
    panel = regions.extract(img, labels=(1, 2, 3), rings_mm=(1, 3), organ_mask=organ)
    assert panel.features.shape == (9, 110)
    assert panel.wide().shape == (1, 2 + 9 * 107)
    assert panel.qc.status.tolist() == ["ok"] * 6 + ["empty"] * 3
    for label in (1, 2):
        distances = np.full_like(values, np.inf, dtype=float)
        for p in np.argwhere(labels == label):
            distances = np.minimum(
                distances, np.sqrt(((z - p[0]) * 4) ** 2 + ((y - p[1]) * 2) ** 2 + (x - p[2]) ** 2)
            )
        for a, b in ((0, 1), (1, 3)):
            target = (distances > a) & (distances <= b) & (labels == 0) & (y <= 6)
            actual = panel.masks[f"ring-{label}-{a}-{b}mm"]
            np.testing.assert_array_equal(actual, target)
    assert panel.qc.measure.iloc[0] == 27 * 8
    assert panel.features.loc[panel.features.region == "roi-3"].iloc[0, 3:].isna().all()
    with pytest.raises(ValueError, match="empty"):
        regions.extract(img, labels=(3,), on_empty="raise")
    saved = panel.save(tmp_path / "regions")
    with np.load(saved / "masks.npz", allow_pickle=False) as files:
        np.testing.assert_array_equal(files["roi-1"], labels == 1)
    assert pd.read_csv(saved / "quality.csv").status.tolist() == panel.qc.status.tolist()
    with pytest.raises(FileExistsError):
        panel.save(saved)


def test_ring_rejects_incompatible_grids_and_duplicate_roi_requests():
    img = rad.datasets.phantom()
    geometry = img.image.geometry
    geometry["affine"][0][3] += 2
    wrong = rad.mask.from_array(img.mask.array, geometry=geometry)
    with pytest.raises(ValueError, match="grids differ"):
        regions.extract(img, rings_mm=(2,), organ_mask=wrong)
    for bad in (
        {"labels": (1, 1)},
        {"rings_mm": (3, 2)},
        {"labels": (0,)},
        {"slice_axis": -1},
        {"mode": "3d", "slice_aggregation": "weighted"},
    ):
        with pytest.raises(ValueError):
            regions.extract(img, **bad)
    with pytest.raises(ValueError, match="empty"):
        list(regions.batch([]))
