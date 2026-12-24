"""Sparse local measurements checked by direct enumeration and optional real CUDA."""

import os
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import voxel

pytestmark = pytest.mark.usefixtures("native_backend")


def sample(ndim=3):
    shape = (3, 4, 6) if ndim == 3 else (4, 6)
    coords = np.indices(shape)
    values = (coords[0] ** 2 + coords[-1] ** 2 - 5 * coords[-2]).astype(float)
    labels = np.where(coords.sum(axis=0) % 3 != 0, 3, 0).astype(np.uint32)
    labels.flat[0] = 2
    im = rad.image.from_array(values, affine=np.diag([0.75, 1.5, 2.0, 1.0]), spatial_unit="mm")
    return rad.ImageSample(
        dict(sample_id="s1", patient_id="p"), im, rad.mask.from_array(labels, geometry=im.geometry)
    )


def local_reference(img, r, plane):
    values, selected = img.image.array, img.mask.array == 3
    gray = np.floor(values / 3.0).astype(int)
    gray -= gray[selected].min() - 1
    points = np.argwhere(selected)
    expected = []
    for center in points:
        keep = (np.abs(points - center) <= r).all(axis=1)
        if plane == "2d" and values.ndim == 3:
            keep &= points[:, 0] == center[0]
        window = points[keep]
        raw = values[tuple(window.T)]
        labels = gray[tuple(window.T)]
        _, counts = np.unique(labels, return_counts=True)
        p = counts / len(window)
        pairs = [
            abs(labels[i] - labels[j])
            for i, j in combinations(range(len(window)), 2)
            if np.abs(window[i] - window[j]).max() == 1
        ]
        d = np.array(pairs, dtype=float)
        expected.append(
            dict(
                intensity=values[tuple(center)],
                gray=gray[tuple(center)],
                count=len(raw),
                mean=raw.mean(),
                variance=raw.var(),
                std=raw.std(),
                minimum=raw.min(),
                maximum=raw.max(),
                range=np.ptp(raw),
                energy=(raw**2).sum(),
                rms=np.sqrt((raw**2).mean()),
                entropy=-p.dot(np.log2(p)),
                uniformity=p.dot(p),
                pair_count=len(d),
                contrast=(d**2).mean() if len(d) else 0.0,
                dissimilarity=d.mean() if len(d) else 0.0,
                homogeneity=(1.0 / (1 + d**2)).mean() if len(d) else np.nan,
            )
        )
    return pd.DataFrame(expected)


@pytest.mark.parametrize("ndim,plane", [(2, "2d"), (3, "2d"), (3, "3d")])
def test_direct_enumeration_sparse_maps_matches_all_features_at_boundary_and_holes(ndim, plane):
    img = sample(ndim)
    opts = dict(features=voxel.FEATURES, radii=(1, 2), bin_width=3.0, roi_label=3, plane=plane)
    measured = voxel.maps(img, **opts)
    values = img.image.array
    selected = img.mask.array == 3
    np.testing.assert_array_equal(measured.coordinates, np.argwhere(selected))
    assert len(measured.data) == selected.sum() and measured.data.shape[1] == 32
    np.testing.assert_array_equal(measured.dense("intensity")[selected], values[selected])
    assert np.isnan(measured.dense("intensity")[~selected]).all()
    for radius in (1, 2):
        reference = local_reference(img, radius, plane)
        for feature in voxel.FEATURES:
            column = feature if feature in ("intensity", "gray") else f"{feature}_r{radius}"
            np.testing.assert_allclose(
                measured.data[column], reference[feature], atol=1e-12, rtol=1e-12
            )
    if (os.cpu_count() or 1) >= 2:
        try:
            parallel = voxel.maps(img, n_jobs=2, **opts)
        except ValueError as exc:
            if "logical CPU budget" not in str(exc):
                raise
        else:
            pd.testing.assert_frame_equal(parallel.data, measured.data, check_exact=True)


def test_cache_round_trip_and_invalidation(tmp_path):
    img = sample()
    cache = tmp_path / "cache"
    opts = dict(roi_label=3, cache=cache)
    one = voxel.maps(img, **opts)
    two = voxel.maps(img, **opts)
    assert two.cache_hit and not one.cache_hit
    pd.testing.assert_frame_equal(one.data, two.data, check_exact=True)
    (cache / f"{one.fingerprint}.npz").write_bytes(b"invalid")
    assert not voxel.maps(img, **opts).cache_hit
    assert not voxel.maps(img, radii=(2,), **opts).cache_hit
    raw = img.image.array.copy()
    raw[img.mask.array == 3] += 1
    changed = rad.ImageSample(
        img.metadata,
        rad.image.from_array(raw, affine=img.image.affine, spatial_unit="mm"),
        img.mask,
    )
    assert not voxel.maps(changed, **opts).cache_hit
    saved = one.save(tmp_path / "example")
    loaded = voxel.VoxelMaps.load(saved)
    np.testing.assert_array_equal(one.dense("contrast"), loaded.dense("contrast"))
    assert (saved / "voxels.csv").is_file()
    with pytest.raises(FileExistsError):
        one.save(saved)
    streamed = voxel.batch(iter([img, img]), **opts)
    assert next(streamed).cache_hit
    with pytest.raises(ValueError, match="Repeated"):
        next(streamed)


def test_isolated_center_has_an_explicit_empty_pair_convention(tmp_path):
    img = sample()
    table = voxel.maps(img, roi_label=2, features=voxel.FEATURES)
    assert table.data.pair_count.iloc[0] == 0 and table.data.contrast.iloc[0] == 0
    assert table.data["count"].iloc[0] == 1 and table.data.uniformity.iloc[0] == 1
    assert table.data.entropy.iloc[0] == 0
    assert np.isnan(table.data.homogeneity.iloc[0])
    opts = dict(features=["pair_count", "homogeneity"], radii=(1, 2), roi_label=2, cache=tmp_path)
    first = voxel.maps(img, **opts)
    cached = voxel.maps(img, **opts)
    assert not first.cache_hit and cached.cache_hit
    pd.testing.assert_frame_equal(first.data, cached.data)
    assert cached.data.filter(like="homogeneity_").isna().all().all()
    with pytest.raises(ValueError, match="isolated voxels"):
        rad.habitat.analyze(img, roi_label=2, features=("intensity", "homogeneity"))


@pytest.mark.parametrize(
    "params",
    [
        {"radii": [0]},
        {"radii": []},
        {"radii": [1, 1]},
        {"features": ["missing"]},
        {"features": ["mean", "mean"]},
        {"plane": "4d"},
        {"bin_count": 4, "bin_width": 1},
        {"device": "unavailable"},
        {"n_jobs": 0},
    ],
)
def test_invalid_options(params):
    with pytest.raises(ValueError):
        voxel.maps(sample(), roi_label=3, **params)


def test_cuda_matches_all_native_statistics():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Real CUDA device unavailable")
    for ndim, plane in ((2, "2d"), (3, "3d"), (3, "2d")):
        img = sample(ndim)
        opts = dict(features=voxel.FEATURES, plane=plane, radii=(1, 2), bin_width=3.0, roi_label=3)
        a = voxel.maps(img, **opts)
        b = voxel.maps(img, device="cuda", **opts)
        np.testing.assert_allclose(a.data, b.data, atol=1e-10, rtol=1e-10)
        isolated = voxel.maps(
            img, roi_label=2, features=("homogeneity", "pair_count"), device="cuda"
        )
        assert isolated.data.pair_count.iloc[0] == 0
        assert np.isnan(isolated.data.homogeneity.iloc[0])


def test_saved_map_keeps_world_coordinates(tmp_path):
    nib = pytest.importorskip("nibabel")
    img = sample()
    maps = voxel.maps(img, roi_label=3)
    maps.save(tmp_path / "maps", nifti=True)
    n = nib.load(tmp_path / "maps/mean.nii.gz")
    np.testing.assert_allclose(n.affine, img.image.affine)
    np.testing.assert_allclose(n.get_fdata().T, maps.dense("mean"), equal_nan=True)
    assert n.header.get_xyzt_units()[0] == "mm"
