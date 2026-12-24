"""In-image habitats, frozen application, spatial heterogeneity and independent metrics."""

import json

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import habitat

pytestmark = pytest.mark.usefixtures("native_backend")


def images():
    for i in range(3):
        phantom = rad.datasets.phantom(120 + i)
        yield rad.ImageSample(
            dict(sample_id=f"scan-{i}", patient_id=f"patient-{i}"), phantom.image, phantom.mask
        )


def test_fragmentation_has_known_face_and_full_connectivity_results():
    checker = np.array([[1, 2, 1], [2, 1, 2], [1, 2, 1]], dtype=int)
    expected = 1 - (1 / 5 + 1 / 4) / 9
    assert habitat.ith_score(checker) == pytest.approx(expected)
    assert habitat.ith_score(checker, connectivity=8) == 0
    labels = np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]])
    assert habitat.ith_score(labels) == 0.75
    assert habitat.ith_score(labels, connectivity=18) == 0.75
    assert habitat.ith_score(labels, connectivity=26) == 0.0
    with pytest.raises(ValueError, match="connectivity"):
        habitat.ith_score(checker, connectivity=6)
    with pytest.raises(ValueError, match="positive"):
        habitat.ith_score(checker * 0)
    for bad in [-1.0, np.inf, 0.1, 2**32]:
        with pytest.raises(ValueError, match="nonnegative integer"):
            habitat.ith_score(np.array([[bad, 1]]))


def test_cluster_scores_agree_with_independent_metrics_and_reject_unaligned_inputs():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(673)
    x = pd.DataFrame(rng.normal(size=(173, 4)))
    y = pd.Series(np.r_[np.repeat(["A", "B"], 86), ["C"]])
    result = habitat.cluster_scores(x, y)
    assert result["silhouette"] == pytest.approx(metrics.silhouette_score(x, y), abs=1e-12)
    assert result["davies_bouldin"] == pytest.approx(metrics.davies_bouldin_score(x, y), abs=1e-12)
    assert result["calinski_harabasz"] == pytest.approx(
        metrics.calinski_harabasz_score(x, y), abs=1e-12
    )
    compressed = habitat.cluster_scores(x, y, sample_size=29)
    assert compressed == habitat.cluster_scores(x, y, sample_size=29)
    assert compressed["silhouette_n"] == 29
    assert compressed["davies_bouldin"] == result["davies_bouldin"]
    with pytest.raises(ValueError, match="align"):
        habitat.cluster_scores(x, y[::-1])


@pytest.mark.parametrize("method", ["kmeans", "slic", "gmm"])
def test_auto_k_frozen_application_and_image_outputs(method, tmp_path):
    if method == "slic":
        pytest.importorskip("skimage.segmentation")
    elif method == "gmm":
        pytest.importorskip("sklearn.mixture")
    image = next(images())
    result = habitat.analyze(
        image, method=method, n_clusters="auto", candidates=(3, 2, 4), n_segments=58, random_state=7
    )
    assert result.scores.selected.sum() == 1
    k = result.model.n_clusters
    assert result.scores.loc[result.scores.silhouette.idxmax(), "k"] == k
    np.testing.assert_array_equal(result.labels > 0, image.mask.array == 1)
    assert set(np.unique(result.labels)) == set(range(k + 1))
    assert result.summary.voxels.sum() == int((image.mask.array == 1).sum())
    assert result.summary.fraction.sum() == pytest.approx(1.0)
    assert result.summary.measure.sum() == pytest.approx(
        result.summary.voxels.sum() * 0.8 * 0.8 * 1.5
    )
    assert 0.0 <= result.heterogeneity()["ith_score"] <= 1.0
    if method == "slic":
        assert result.model.training["slic_scaling"] == "roi_zscore"
        np.testing.assert_array_equal(result.supervoxels > 0, result.labels > 0)
        for label in np.unique(result.supervoxels):
            assert len(np.unique(result.labels[result.supervoxels == label])) == 1
    else:
        observed = result.model.predict(result.local.data.iloc[:, ::-1])
        np.testing.assert_array_equal(observed.to_numpy(), result.labels[result.labels > 0])
        with pytest.raises(ValueError, match="columns"):
            result.model.predict(result.local.data.iloc[:, :-1])
    dest = result.save(tmp_path / "site", features=True)
    assert (dest / "overlay.png").read_bytes().startswith(b"\x89PNG")
    assert (dest / "overlay.pdf").read_bytes().startswith(b"%PDF")
    assert (dest / "measurements/features.csv").exists()
    np.testing.assert_array_equal(np.load(dest / "labels.npy"), result.labels)
    assert len(list((dest / "masks").glob("*.npy"))) == k
    loaded = habitat.SpatialModel.load(dest / "model.json")
    np.testing.assert_array_equal(habitat.apply(image, loaded).labels, result.labels)
    with pytest.raises(FileExistsError):
        result.save(dest)
    payload = json.loads((dest / "model.json").read_text())
    payload["scale"][0] = 0
    (dest / "model.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        habitat.SpatialModel.load(dest / "model.json")


def test_slic_channels_have_unit_scale_and_original_group_means(monkeypatch):
    module = pytest.importorskip("skimage.segmentation")
    from ov_radiomics import _habitat_spatial as spatial

    seen = []

    def record(data, **kwargs):
        foreground = kwargs["mask"]
        seen.append(data[foreground])
        return foreground.astype(int)

    monkeypatch.setattr(module, "slic", record)
    local = rad.voxel.maps(next(images()), features=("entropy", "intensity"))
    raw = local.data.to_numpy().copy()
    baseline = spatial._representation(local, "slic", 20, 0.1)[0]
    np.testing.assert_allclose(baseline.iloc[0], raw.mean(axis=0))
    local.data["intensity"] = local.data["intensity"] * 10000 + 4000
    spatial._representation(local, "slic", 20, 0.1)
    np.testing.assert_allclose(seen[0].std(axis=0), 1.0)
    np.testing.assert_allclose(seen[0].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(seen[0], seen[1], atol=1e-11)
    spatial._representation(local, "slic", 20, 0.1, standardize_slic=False)
    np.testing.assert_array_equal(seen[-1], local.data.to_numpy())


def test_gmm_new_observations_follow_training_scaler_and_reference_posteriors():
    mixture = pytest.importorskip("sklearn.mixture")
    a, b, _ = images()
    result = habitat.analyze(a, method="gmm", n_clusters=3, random_state=14)
    model = result.model
    train = (result.local.data.to_numpy() - model.center) / model.scale
    fitted = mixture.GaussianMixture(
        n_components=3,
        covariance_type="diag",
        reg_covar=1e-6,
        max_iter=300,
        n_init=3,
        random_state=14,
    ).fit(train)
    order = np.lexsort(fitted.means_.T[::-1])
    changed = habitat.apply(b, model)
    x = (changed.local.data.to_numpy() - model.center) / model.scale
    labels = fitted.predict_proba(x)[:, order].argmax(axis=1) + 1
    np.testing.assert_array_equal(labels, changed.labels[changed.labels > 0])


def test_training_rows_only_and_permutation_invariant_capped_pool(tmp_path):
    nib = pytest.importorskip("nibabel")
    records = []
    for i, img in enumerate(images()):
        m = tmp_path / f"{i}-mask.nii.gz"
        x = tmp_path / f"{i}.nii.gz"
        for path, volume in ((m, img.mask), (x, img.image)):
            obj = nib.Nifti1Image(volume.array.T, volume.affine)
            obj.header.set_xyzt_units("mm")
            obj.set_sform(volume.affine, code=1)
            nib.save(obj, path)
        records.append(
            dict(
                ID=str(i),
                patient_id=f"person{i}",
                image=x,
                mask=m,
                group="train" if i < 2 else "test",
            )
        )
    frame = pd.DataFrame(records)
    opts = dict(split="group", n_clusters=3, max_per_image=80, max_samples=120)
    model = habitat.fit_cohort(frame, **opts)
    assert model.training["observations"] == 120 and model.training["samples"] == 2
    cohort = list(habitat.batch(frame, model))
    assert len(cohort) == 3
    for item in cohort:
        np.testing.assert_array_equal(item.labels > 0, item.sample.mask.array == 1)
    frame.loc[2, "image"] = tmp_path / "unavailable.nii"
    changed = habitat.fit_cohort(frame.iloc[::-1], **opts)
    assert changed.to_dict() == model.to_dict()
    with pytest.raises(ValueError, match="mixed cohort"):
        habitat.fit_cohort(frame)
    frame.loc[2, "patient_id"] = "person0"
    with pytest.raises(ValueError, match="both training and evaluation"):
        habitat.fit_cohort(frame, **opts)


def test_absent_habitats_preserve_structure_and_empty_qc():
    foreground = rad.datasets.phantom()
    model = habitat.analyze(foreground, features=("intensity",)).model
    constant = rad.image.from_array(
        np.full(foreground.image.array.shape, -10.0),
        affine=foreground.image.affine,
        spatial_unit="mm",
    )
    sample = rad.ImageSample(foreground.metadata, constant, foreground.mask)
    assigned = habitat.apply(sample, model)
    assert assigned.heterogeneity()["n_habitats"] == 1
    assert (assigned.summary.voxels == 0).sum() == 2
    regions = assigned.extract_features()
    assert set(regions.features.region) == {"habitat-1", "habitat-2", "habitat-3"}
    assert (regions.qc.status == "empty").sum() == 2
    assert regions.wide().shape == (1, 2 + 3 * 107)
    with pytest.raises(ValueError, match="No usable"):
        habitat.analyze(sample, features=("intensity",), n_clusters="auto")


def test_ith_components_agree_with_independent_labeling():
    scipy = pytest.importorskip("scipy.ndimage")
    values = np.random.default_rng(500).integers(0, 4, size=(7, 9, 12))
    for order, links in enumerate((6, 18, 26), start=1):
        weight = 0
        for label in (1, 2, 3):
            cc, count = scipy.label(values == label, scipy.generate_binary_structure(3, order))
            weight += np.bincount(cc.ravel())[1:].max() / count
        expected = 1 - weight / (values > 0).sum()
        assert habitat.ith_score(values, connectivity=links) == pytest.approx(expected, abs=1e-14)


def test_csv_split_keeps_padded_patient_ids_and_does_not_read_heldout_files(tmp_path):
    from pathlib import Path

    phantom = Path(__file__).resolve().parents[1] / "golden" / "ibsi_digital_v1"
    path = tmp_path / "cohort.csv"
    manifest = pd.DataFrame(
        {
            "sample_id": ["001", "002", "003"],
            "patient_id": ["01", "02", "03"],
            "group": ["train", "train", "val"],
            "image": [str(phantom / "image.nii.gz")] * 2 + ["missing.nii.gz"],
            "mask": [str(phantom / "mask.nii.gz")] * 2 + ["unread.nii.gz"],
        }
    )
    manifest.to_csv(path, index=False)
    with pytest.raises(ValueError, match="mixed cohort"):
        habitat.fit_cohort(path)
    model = habitat.fit_cohort(path, split="group", n_clusters=2)
    assert model.training["samples"] == 2
    assert model.training["observations"] == 148
    manifest.loc[2, "patient_id"] = "02"
    manifest.to_csv(path, index=False)
    with pytest.raises(ValueError, match="both training and evaluation"):
        habitat.fit_cohort(path, split="group")
