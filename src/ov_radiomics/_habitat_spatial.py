"""Reproducible regional maps from trained voxel and supervoxel models."""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import mask, regions, voxel
from ._backend import resolve_backend
from ._region_io import (
    array3,
    checked_label,
    new_directory,
    positive,
    samples_from,
    spacing_mm,
    write_json,
    write_volume,
)
from ._types import ImageSample, MaskVolume
from ._validation import verified_index
from .filters import _discretization

_SCHEMA = "ov-radiomics.spatial-habitat.v1"


def _components(labels, connectivity):
    if isinstance(labels, MaskVolume):
        labels = labels.array
    array = np.asarray(labels)
    if (
        array.ndim not in (2, 3)
        or array.dtype.kind not in "biuf"
        or not np.isfinite(array).all()
        or np.any(array < 0)
        or np.any(array > np.iinfo(np.uint32).max)
        or not np.equal(array, np.floor(array)).all()
    ):
        raise ValueError("Supply a 2D or 3D nonnegative integer label map.")
    allowed = (4, 8) if array.ndim == 2 else (6, 18, 26)
    connectivity = allowed[0] if connectivity is None else connectivity
    if connectivity not in allowed:
        raise ValueError(f"Choose connectivity from {allowed} for a {array.ndim}D image.")
    raw = resolve_backend("rust").habitat_components(
        array3(array.astype(np.uint32, copy=False)), connectivity
    )
    return {int(key): val for key, val in json.loads(raw).items()}, connectivity


def _indices(components, connectivity):
    total = sum(c["voxels"] for c in components.values())
    weights = np.array([c["voxels"] / total for c in components.values()])
    entropy = float(-np.dot(weights, np.log2(weights)))
    largest = sum(c["largest_component"] / c["components"] for c in components.values())
    return dict(
        ith_score=1.0 - largest / total,
        entropy=entropy,
        normalized_entropy=float(entropy / np.log2(len(weights))) if len(weights) > 1 else 0.0,
        simpson=float(1.0 - np.dot(weights, weights)),
        n_habitats=len(weights),
        voxels=total,
        connectivity=connectivity,
    )


def ith_score(labels, *, connectivity=None):
    """Return 1 − sum(largest connected size / component count) / foreground size.

    Zero is background. Default face connectivity is four in 2D and six in 3D.
    """
    return _indices(*_components(labels, connectivity))["ith_score"]


def _pairwise(x, y):
    """Use direct distances to retain exact zeros on a repeated observation."""
    distances = np.zeros((len(x), len(y)), dtype=float)
    for a, b in zip(x.T, y.T):
        distances += (a[:, None] - b) ** 2
    return np.sqrt(distances, out=distances)


def cluster_scores(data, labels, *, sample_size=2048, random_state=0):
    """Silhouette, Calinski–Harabasz and Davies–Bouldin in the supplied feature space.

    When needed only silhouette uses a reproducible stratified subset. All other
    scores use the entire supplied matrix. A singleton has silhouette zero.
    """
    if (
        isinstance(data, pd.DataFrame)
        and isinstance(labels, pd.Series)
        and not data.index.equals(labels.index)
    ):
        raise ValueError("Feature and label rows must align.")
    if np.iscomplexobj(data):
        raise ValueError("Clustering scores require finite real values.")
    values = np.asarray(data, dtype=float)
    groups = np.asarray(labels)
    if (
        values.ndim != 2
        or not values.shape[1]
        or groups.shape != (len(values),)
        or not np.isfinite(values).all()
        or pd.isna(groups).any()
    ):
        raise ValueError("Use a complete numeric matrix and one label per row.")
    _, codes = np.unique(groups, return_inverse=True)
    codes = codes.ravel()
    n = len(codes)
    k = int(codes.max() + 1) if n else 0
    if k < 2 or k >= n:
        raise ValueError("Cluster scores require 2 <= occupied clusters < observations.")
    size = positive(sample_size, "sample_size")
    if size <= k:
        raise ValueError("The silhouette sample size must exceed the number of clusters.")
    subsets = [np.flatnonzero(codes == c) for c in range(k)]
    means = np.array([values[ids].mean(axis=0) for ids in subsets])
    residuals = np.square(values - means[codes]).sum(axis=1)
    within = residuals.sum()
    overall = values.mean(axis=0)
    between = sum(
        len(index) * np.square(center - overall).sum() for index, center in zip(subsets, means)
    )
    ch = 1.0 if within == 0 else between * (n - k) / (within * (k - 1))
    scatter = np.array([np.sqrt(residuals[ids]).mean() for ids in subsets])
    # Chunk center comparisons as well; a large k should not allocate a k² matrix.
    largest = []
    for start in range(0, k, 128):
        sl = slice(start, start + 128)
        distance = _pairwise(means[sl], means)
        distance[distance == 0] = np.inf
        largest.extend(((scatter[sl, None] + scatter) / distance).max(axis=1))
    db = float(np.mean(largest))
    if n > size:
        rng = np.random.default_rng(random_state)
        anchors = [rng.choice(ids) for ids in subsets]
        candidates = np.setdiff1d(np.arange(n), anchors)
        kept = np.sort(np.r_[anchors, rng.choice(candidates, size - k, replace=False)])
        values = values[kept]
        codes = codes[kept]
        subsets = [np.flatnonzero(codes == c) for c in range(k)]
    sizes = np.array([len(ids) for ids in subsets])
    silhouettes = []
    for start in range(0, len(values), 128):
        sl = slice(start, start + 128)
        distances = _pairwise(values[sl], values)
        totals = np.column_stack([distances[:, idx].sum(axis=1) for idx in subsets])
        rows = np.arange(len(totals))
        own = codes[sl]
        a = totals[rows, own] / np.maximum(1, sizes[own] - 1)
        totals[rows, own] = np.inf
        b = (totals / sizes).min(axis=1)
        high = np.maximum(a, b)
        silhouettes.extend(
            np.divide(b - a, high, out=np.zeros_like(a), where=(high > 0) & (sizes[own] > 1))
        )
    result = dict(
        silhouette=float(np.mean(silhouettes)),
        silhouette_n=len(values),
        calinski_harabasz=float(ch),
        davies_bouldin=db,
    )
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Cluster scores overflowed. Check measurement scales.")
    return result


def _summarize(sample, labels, k, connectivity):
    stats, connectivity = _components(labels, connectivity)
    metrics = _indices(stats, connectivity)
    spacing = spacing_mm(sample.image.geometry)
    unit = f"mm{labels.ndim}"
    values = sample.image.array
    output = []
    for label in range(1, k + 1):
        counts = stats.get(label, dict(voxels=0, components=0, largest_component=0))
        n = counts["voxels"]
        output.append(
            dict(
                ID=sample.metadata["sample_id"],
                patient_id=sample.metadata["patient_id"],
                habitat=label,
                **counts,
                fraction=n / metrics["voxels"],
                measure=float(n * np.prod(spacing)),
                unit=unit,
                mean_intensity=float(values[labels == label].mean()) if n else np.nan,
            )
        )
    return pd.DataFrame(output), metrics


def _representation(local, method, n_segments, compactness, *, standardize_slic=True):
    if not np.isfinite(local.data.to_numpy()).all():
        raise ValueError(
            "Habitat assignment requires finite measurements. Check pair_count and "
            "increase radius or omit homogeneity for isolated voxels."
        )
    """Return clustering observations, voxel-to-observation indices and SLIC label map."""
    if method != "slic":
        return local.data, None, None
    try:
        from skimage.segmentation import slic
    except ImportError as exc:
        raise ImportError("SLIC requires scikit-image. Install ov-radiomics[habitat].") from exc
    positions = local.coordinates
    lo = positions.min(axis=0)
    shape = tuple(positions.max(axis=0) - lo + 1)
    index = tuple((positions - lo).T)
    foreground = np.zeros(shape, dtype=bool)
    foreground[index] = True
    data = local.data.to_numpy()
    values = np.zeros((*shape, data.shape[1]), dtype=float)
    if standardize_slic:
        # Normalize channel ranges within this ROI for supervoxel construction.
        # Group features remain in native units for the stored cohort scaler.
        scale = data.std(axis=0)
        scale[scale == 0] = 1.0
        data = (data - data.mean(axis=0)) / scale
        if not np.isfinite(data).all():
            raise ValueError("SLIC feature standardization overflowed.")
    values[index] = data
    segments = slic(
        values,
        mask=foreground,
        n_segments=min(n_segments, len(data)),
        compactness=compactness,
        start_label=1,
        spacing=spacing_mm(local.geometry)[::-1].copy(),
        channel_axis=-1,
        convert2lab=False,
        enforce_connectivity=True,
    )
    ids = segments[index]
    if np.any(ids <= 0):
        raise ValueError("SLIC failed to assign every foreground voxel. Check the segment count.")
    _, inverse = np.unique(ids, return_inverse=True)
    inverse = inverse.ravel()
    labels = np.zeros(local.shape, dtype=np.uint32)
    labels.flat[local.data.index.to_numpy()] = inverse + 1
    means = local.data.groupby(inverse, sort=True).mean()
    return means, inverse, labels


def _settings(local):
    bins = local.config["discretization"]
    return dict(
        features=local.config["features"],
        radii=local.config["radii"],
        plane="2d" if local.config["in_plane"] else "3d",
        roi_label=local.config["label"],
        bin_count=bins.get("count"),
        bin_width=bins.get("width"),
    )


def _labels(x, centers, variance=None, weights=None):
    """Fixed prediction, including a complete diagonal-GMM log density."""
    labels = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), 8192):
        sl = slice(start, start + 8192)
        if variance is None:
            distances = _pairwise(x[sl], centers)
        else:
            distances = np.column_stack(
                [
                    (np.square(x[sl] - mean) / var).sum(axis=1)
                    + np.log(var).sum()
                    - 2 * np.log(weight)
                    for mean, var, weight in zip(centers, variance, weights)
                ]
            )
        if not np.isfinite(distances).all():
            raise ValueError("Habitat distance overflow. Verify image units.")
        labels[sl] = distances.argmin(axis=1) + 1
    return labels


@dataclass
class SpatialModel:
    """A frozen habitat transform. The serialized payload contains no per-voxel training rows."""

    method: str
    settings: dict
    columns: list[str]
    center: np.ndarray
    scale: np.ndarray
    means: np.ndarray
    variances: Optional[np.ndarray]
    weights: Optional[np.ndarray]
    n_segments: int
    compactness: float
    scores: pd.DataFrame
    training: dict

    @property
    def n_clusters(self) -> int:
        return len(self.means)

    @property
    def centers_(self):
        return pd.DataFrame(
            self.means * self.scale + self.center,
            columns=self.columns,
            index=pd.RangeIndex(1, self.n_clusters + 1, name="habitat"),
        )

    def _validate(self):
        protocol = self.settings
        expected = {"features", "radii", "plane", "roi_label", "bin_count", "bin_width"}
        if not isinstance(protocol, dict) or set(protocol) != expected:
            raise ValueError("Unknown spatial model measurement schema.")
        features, radii = protocol["features"], protocol["radii"]
        if (
            not isinstance(features, list)
            or not all(isinstance(f, str) for f in features)
            or len(features) != len(set(features))
            or not set(features) <= set(voxel.FEATURES)
            or not isinstance(radii, list)
            or not radii
            or any(type(r) is not int or r < 1 for r in radii)
            or len(set(radii)) != len(radii)
            or protocol["plane"] not in ("2d", "3d")
            or list(voxel._channels(features, radii)) != self.columns
        ):
            raise ValueError("Spatial model measurement columns or parameters disagree.")
        checked_label(protocol["roi_label"])
        _discretization(protocol["bin_width"], protocol["bin_count"])
        if not isinstance(self.training, dict) or self.training.get("slic_scaling", "raw") not in (
            "raw",
            "roi_zscore",
        ):
            raise ValueError("Unknown supervoxel scaling protocol.")
        p = len(self.columns)
        if (
            self.method not in ("kmeans", "slic", "gmm")
            or not p
            or len(set(self.columns)) != p
            or self.center.shape != (p,)
            or self.scale.shape != (p,)
            or self.means.ndim != 2
            or self.means.shape[1] != p
            or len(self.means) < 2
            or not np.isfinite(self.center).all()
            or not np.isfinite(self.means).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
            or not np.isfinite(self.compactness)
            or self.compactness <= 0
            or not isinstance(self.n_segments, int)
            or self.n_segments < 1
        ):
            raise ValueError("Invalid spatial model method, dimensions or scaling.")
        if self.method == "gmm":
            if (
                self.variances is None
                or self.weights is None
                or self.variances.shape != self.means.shape
                or self.weights.shape != (len(self.means),)
                or not np.isfinite(self.variances).all()
                or np.any(self.variances <= 0)
                or not np.isfinite(self.weights).all()
                or np.any(self.weights <= 0)
                or not np.isclose(self.weights.sum(), 1.0)
            ):
                raise ValueError("Invalid diagonal Gaussian mixture state.")
        elif self.variances is not None or self.weights is not None:
            raise ValueError("Unexpected Gaussian mixture state.")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """Predict positive integer habitat labels for a named feature DataFrame."""
        self._validate()
        if (
            not isinstance(data, pd.DataFrame)
            or not data.columns.is_unique
            or set(data) != set(self.columns)
            or np.iscomplexobj(data)
        ):
            raise ValueError("Habitat feature columns must match the fitted named schema.")
        x = data[self.columns].to_numpy(dtype=float)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Habitat observations must be complete and finite.")
        groups = _labels((x - self.center) / self.scale, self.means, self.variances, self.weights)
        return pd.Series(groups, index=data.index, name="habitat")

    def to_dict(self):
        self._validate()
        return dict(
            schema=_SCHEMA,
            method=self.method,
            settings=deepcopy(self.settings),
            columns=list(self.columns),
            center=self.center.tolist(),
            scale=self.scale.tolist(),
            means=self.means.tolist(),
            variances=None if self.variances is None else self.variances.tolist(),
            weights=None if self.weights is None else self.weights.tolist(),
            n_segments=self.n_segments,
            compactness=self.compactness,
            scores=json.loads(self.scores.to_json(orient="records", double_precision=15)),
            training=deepcopy(self.training),
        )

    def save(self, path):
        data = self.to_dict()
        data["sha256"] = sha256(voxel._canonical(data).encode("utf8")).hexdigest()
        content = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
        with Path(path).open("x", encoding="utf8") as file:
            file.write(content)

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected a spatial habitat model object.")
        checksum = payload.pop("sha256", None)
        if checksum != sha256(voxel._canonical(payload).encode("utf8")).hexdigest():
            raise ValueError("Saved spatial model checksum differs.")
        if payload.pop("schema", None) != _SCHEMA:
            raise ValueError("Unknown spatial habitat schema.")
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError("Spatial model fields are missing or unknown.")
        for key in ("center", "scale", "means", "variances", "weights"):
            if payload[key] is not None:
                payload[key] = np.asarray(payload[key], dtype=float)
        payload["scores"] = pd.DataFrame(payload["scores"])
        model = cls(**payload)
        model._validate()
        return model


def _fit_candidate(x, k, method, seed):
    if method == "gmm":
        try:
            from sklearn.mixture import GaussianMixture
        except ImportError as exc:
            raise ImportError("GMM requires scikit-learn. Install ov-radiomics[habitat].") from exc
        mixture = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            random_state=seed,
            n_init=3,
            reg_covar=1e-6,
            max_iter=300,
        ).fit(x)
        if not mixture.converged_:
            raise ValueError("Gaussian mixture did not converge.")
        means, var, weights = mixture.means_, mixture.covariances_, mixture.weights_
    else:
        from .habitat import fit

        # The native fitter canonicalizes input order before its deterministic seed draw.
        fitted = fit(
            x,
            ids=[f"{i:012d}" for i in range(len(x))],
            feature_names=[f"f{i}" for i in range(x.shape[1])],
            clusters=k,
            scaling="none",
            random_state=seed,
        )
        means = fitted.centers_.to_numpy()
        var, weights = None, None
    order = np.lexsort(means.T[::-1])
    return (
        means[order],
        None if var is None else var[order],
        None if weights is None else weights[order],
    )


def _fit(
    features,
    settings,
    training,
    method,
    n_clusters,
    candidates,
    random_state,
    n_segments,
    compactness,
    score_size,
):
    data = features.to_numpy(dtype=float)
    center = data.mean(axis=0)
    scale = data.std(axis=0)
    scale[scale == 0] = 1.0
    x = (data - center) / scale
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite training values or feature scaling overflow.")
    auto = n_clusters == "auto"
    choices = (
        sorted({positive(k, "k") for k in candidates})
        if auto
        else [positive(n_clusters, "n_clusters")]
    )
    if not choices or choices[0] < 2:
        raise ValueError("Specify at least two habitats.")
    best = None
    results = []
    for k in choices:
        row = dict(
            k=k,
            selected=False,
            status="ok",
            silhouette=None,
            calinski_harabasz=None,
            davies_bouldin=None,
            silhouette_n=0,
        )
        try:
            if k >= len(data):
                raise ValueError("Too few observations for the requested number of habitats.")
            params = _fit_candidate(x, k, method, random_state)
            labels = _labels(x, *params)
            if len(np.unique(labels)) != k:
                raise ValueError("The fitted model has an unoccupied habitat.")
            row.update(cluster_scores(x, labels, sample_size=score_size, random_state=random_state))
            ranking = (row["silhouette"], row["calinski_harabasz"], -row["davies_bouldin"], -k)
            if best is None or ranking > best[0]:
                best = (ranking, k, params)
        except ValueError as exc:
            if not auto:
                raise
            row["status"] = str(exc)
        results.append(row)
    if best is None:
        raise ValueError("No usable habitat count: " + "; ".join(r["status"] for r in results))
    _, k, (means, var, weights) = best
    scores = pd.DataFrame(results)
    scores.loc[scores.k == k, "selected"] = True
    if method == "slic":
        training["slic_scaling"] = "roi_zscore"
    training.update(
        random_state=int(random_state), score_size=int(score_size), observations=len(data)
    )
    model = SpatialModel(
        method,
        settings,
        list(features),
        center,
        scale,
        means,
        var,
        weights,
        n_segments,
        compactness,
        scores,
        training,
    )
    model._validate()
    return model


@dataclass
class HabitatResult:
    """Aligned map, cluster QC and one row for every fitted habitat."""

    sample: ImageSample
    labels: np.ndarray
    model: SpatialModel
    summary: pd.DataFrame
    scores: pd.DataFrame
    supervoxels: object
    local: voxel.VoxelMaps
    _metrics: dict

    def heterogeneity(self):
        """ITH and occupancy diversity with the selected component connectivity."""
        return dict(self._metrics)

    def extract_features(self, **kwargs):
        """Measure each habitat independently using the original image and current label grid."""
        volume = self.sample.image
        assigned = mask.from_array(self.labels, geometry=volume.geometry)
        sample = ImageSample(self.sample.metadata, volume, assigned)
        return regions.extract(
            sample, labels=range(1, self.model.n_clusters + 1), _prefix="habitat", **kwargs
        )

    def plot(self, *, index=None, ax=None, alpha=0.60):
        """Overlay habitat assignments on an actual source slice."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        from .plot_style import CATEGORICAL

        values = self.sample.image.array
        labels = self.labels
        if labels.ndim == 3:
            if index is None:
                index = int((labels > 0).sum(axis=(1, 2)).argmax())
            labels = labels[index]
            values = values[index]
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        count = self.model.n_clusters
        palette = (
            list(CATEGORICAL[:count])
            if count <= len(CATEGORICAL)
            else list(plt.get_cmap("turbo")(np.linspace(0.07, 0.93, count)))
        )
        dx, dy = spacing_mm(self.sample.image.geometry)[:2]
        ax.imshow(values, cmap="gray", origin="lower", aspect=dy / dx, interpolation="nearest")
        ax.imshow(
            np.ma.masked_equal(labels, 0),
            cmap=ListedColormap(palette),
            origin="lower",
            aspect=dy / dx,
            alpha=alpha,
            vmin=0.5,
            vmax=count + 0.5,
            interpolation="nearest",
        )
        ax.legend(
            handles=[Patch(color=palette[i - 1], label=f"H{i}") for i in np.unique(labels) if i],
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False,
        )
        ax.set(
            xlabel="Voxel x",
            ylabel="Voxel y",
            title="Habitat map" if index is None else f"Habitat map · axial slice {index}",
        )
        return ax

    def save(self, output, *, nifti=False, features=False):
        """Save a new study folder with typed model, label map, per-region masks and QC."""
        import matplotlib.pyplot as plt

        with new_directory(output) as stage:
            self.model.save(stage / "model.json")
            self.summary.to_csv(stage / "habitats.csv", index=False)
            self.scores.to_csv(stage / "cluster-scores.csv", index=False)
            write_json(stage / "heterogeneity.json", self.heterogeneity())
            write_json(stage / "measurement.json", self.local._header())
            np.save(stage / "labels.npy", self.labels, allow_pickle=False)
            if self.supervoxels is not None:
                np.save(stage / "supervoxels.npy", self.supervoxels, allow_pickle=False)
            if nifti:
                write_volume(stage / "labels.nii.gz", self.labels, self.local.geometry)
                if self.supervoxels is not None:
                    write_volume(
                        stage / "supervoxels.nii.gz", self.supervoxels, self.local.geometry
                    )
            (stage / "masks").mkdir()
            for label in range(1, self.model.n_clusters + 1):
                selected = self.labels == label
                if nifti:
                    write_volume(
                        stage / "masks" / f"habitat-{label}.nii.gz", selected, self.local.geometry
                    )
                else:
                    np.save(stage / "masks" / f"habitat-{label}.npy", selected, allow_pickle=False)
            ax = self.plot()
            try:
                for suffix in ("png", "pdf"):
                    ax.figure.savefig(stage / f"overlay.{suffix}", bbox_inches="tight", dpi=160)
            finally:
                plt.close(ax.figure)
            if features:
                self.extract_features().save(stage / "measurements")
        return Path(output)


def _parameters(method, n_segments, compactness, random_state):
    if method not in ("kmeans", "gmm", "slic"):
        raise ValueError("Use kmeans, gmm or slic.")
    segments = positive(n_segments, "n_segments")
    if not np.isfinite(compactness) or compactness <= 0:
        raise ValueError("SLIC compactness must be positive and finite.")
    if type(random_state) is not int or not 0 <= random_state < 2**32:
        raise ValueError("random_state must be a uint32 seed.")
    return segments, float(compactness)


def _result(sample, model, local, representation, connectivity):
    data, inverse, supervoxels = representation
    groups = model.predict(data).to_numpy()
    labels = np.zeros(local.shape, dtype=np.uint32)
    labels.flat[local.data.index.to_numpy()] = groups if inverse is None else groups[inverse]
    summary, metrics = _summarize(sample, labels, model.n_clusters, connectivity)
    return HabitatResult(
        sample, labels, model, summary, model.scores.copy(), supervoxels, local, metrics
    )


def analyze(
    sample,
    *,
    n_clusters=3,
    method="kmeans",
    candidates=(2, 3, 4, 5),
    random_state=0,
    n_segments=100,
    compactness=0.1,
    score_size=2048,
    connectivity=None,
    **map_options,
):
    """Fit a within-scan habitat analysis. Labels have meaning only within this fit.

    Use fit_cohort and apply for a shared reference. 'slic' groups local features
    into contiguous supervoxels, then clusters their means with native KMeans.
    Set n_clusters='auto' to maximize the training silhouette over candidates.
    """
    n_segments, compactness = _parameters(method, n_segments, compactness, random_state)
    local = voxel.maps(sample, **map_options)
    representation = _representation(local, method, n_segments, compactness)
    training = dict(scope="single_sample", samples=1, fingerprint=local.fingerprint)
    model = _fit(
        representation[0],
        _settings(local),
        training,
        method,
        n_clusters,
        candidates,
        random_state,
        n_segments,
        compactness,
        score_size,
    )
    return _result(sample, model, local, representation, connectivity)


def fit_cohort(
    samples,
    *,
    split=None,
    train_label="train",
    n_clusters=3,
    method="kmeans",
    candidates=(2, 3, 4, 5),
    random_state=0,
    n_segments=100,
    compactness=0.1,
    score_size=2048,
    max_samples=16384,
    max_per_image=2048,
    roi_label=1,
    max_header_drift_mm=0.0,
    **map_options,
):
    """Fit shared centers from development images only, with deterministic bounded sampling.

    Give a training-only iterable or CSV. For a mixed DataFrame set split to
    the cohort column. No supplied validation scan is read during fitting.
    """
    n_segments, compactness = _parameters(method, n_segments, compactness, random_state)
    maximum = positive(max_samples, "max_samples")
    per_image = positive(max_per_image, "max_per_image")
    if isinstance(samples, (str, Path)):
        from .image import read_cohort

        path = Path(samples)
        samples = read_cohort(path)
        roles = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            usecols=lambda name: name in {"sample_id", "group", "split", "cohort", split},
        )
        if set(roles.sample_id) != set(samples.ID):
            raise ValueError("Cohort identifiers changed while reading split assignments.")
        roles = verified_index(roles, "sample_id")
        for key in roles:
            if key in samples:
                raise ValueError("The split field must be separate from image roles.")
            samples[key] = samples.ID.map(roles[key])
    if split is not None:
        if (
            not isinstance(samples, pd.DataFrame)
            or split not in samples
            or samples[split].isna().any()
            or samples[split].astype(str).str.strip().eq("").any()
        ):
            raise ValueError("A split requires a cohort DataFrame with complete group labels.")
        members = samples[split] == train_label
        if not members.any():
            raise ValueError("No training images for the selected split.")
        for name in ("ID", "patient_id"):
            if name not in samples or samples[name].isna().any():
                raise ValueError("Require sample and patient IDs for training-only fitting.")
            if set(samples.loc[members, name].astype(str)) & set(
                samples.loc[~members, name].astype(str)
            ):
                raise ValueError("A patient or sample occurs in both training and evaluation.")
        samples = samples.loc[members]
    elif isinstance(samples, pd.DataFrame):
        for key in ("group", "split", "cohort"):
            if key in samples and not samples[key].eq(train_label).all():
                raise ValueError("Pass split explicitly for a mixed cohort.")
    pooled = None
    priorities = np.empty(0)
    training_hashes = []
    settings = None
    for sample, label, _ in samples_from(samples, roi_label, max_header_drift_mm):
        local = voxel.maps(sample, roi_label=label, **map_options)
        if settings is None:
            settings = _settings(local)
        if settings != _settings(local):
            raise ValueError(
                "Pooling requires identical ROI labels and local measurement settings."
            )
        rows, _, _ = _representation(local, method, n_segments, compactness)
        # Assign independent priorities per image; retaining the smallest priorities
        # is invariant to input order, including when the global cap binds.
        identity = sample.metadata["sample_id"]
        seed = int.from_bytes(sha256(f"{random_state}:{identity}".encode()).digest()[:8], "big")
        priorities_i = np.random.default_rng(seed).random(len(rows))
        take = np.argsort(priorities_i, kind="stable")[:per_image]
        priorities = np.r_[priorities, priorities_i[take]]
        retained = rows.iloc[take]
        pooled = retained if pooled is None else pd.concat([pooled, retained], ignore_index=True)
        keep = np.argsort(priorities, kind="stable")[:maximum]
        pooled = pooled.iloc[keep]
        priorities = priorities[keep]
        training_hashes.append(local.fingerprint)
    training = dict(
        scope="shared_training",
        samples=len(training_hashes),
        max_samples=maximum,
        max_per_image=per_image,
        fingerprint=sha256("".join(sorted(training_hashes)).encode()).hexdigest(),
    )
    return _fit(
        pooled,
        settings,
        training,
        method,
        n_clusters,
        candidates,
        random_state,
        n_segments,
        compactness,
        score_size,
    )


def apply(sample, model, *, connectivity=None, n_jobs=1, cache=None, device="cpu"):
    """Assign a new scan using saved features, scaling and ordered centers, without refitting."""
    if isinstance(model, (str, Path)):
        model = SpatialModel.load(model)
    if not isinstance(model, SpatialModel):
        raise TypeError("Supply a SpatialModel or a saved model.json path.")
    model._validate()
    local = voxel.maps(sample, n_jobs=n_jobs, cache=cache, device=device, **model.settings)
    # Models saved before channel standardization retain their original SLIC rule.
    representation = _representation(
        local,
        model.method,
        model.n_segments,
        model.compactness,
        standardize_slic=model.training.get("slic_scaling", "raw") == "roi_zscore",
    )
    return _result(sample, model, local, representation, connectivity)


def batch(samples, model, *, max_header_drift_mm=0.0, **options):
    """Stream cohort results under one fitted transform, with stable habitat identities."""
    if isinstance(model, (str, Path)):
        model = SpatialModel.load(model)
    for sample, label, audit in samples_from(
        samples, model.settings["roi_label"], max_header_drift_mm
    ):
        if label != model.settings["roi_label"]:
            raise ValueError("Input label differs from the fitted habitat ROI protocol.")
        result = apply(sample, model, **options)
        result.local.config["source"] = audit
        yield result
