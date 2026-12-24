"""Multi-scale local maps on the selected ROI, stored as an indexed sparse table."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from ._backend import resolve_backend
from ._native_common import encode_json
from ._region_io import (
    array3,
    checked_label,
    new_directory,
    positive,
    samples_from,
    write_json,
    write_volume,
)
from ._types import ImageSample
from .filters import _discretization

FEATURES = (
    "intensity",
    "gray",
    "count",
    "mean",
    "variance",
    "std",
    "minimum",
    "maximum",
    "range",
    "energy",
    "rms",
    "entropy",
    "uniformity",
    "pair_count",
    "contrast",
    "dissimilarity",
    "homogeneity",
)
DEFAULT_FEATURES = ("intensity", "mean", "entropy", "contrast")
_SCHEMA = "ov-radiomics.voxel.v1"


def _canonical(config):
    return json.dumps(
        config, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )


def _digest(config, *arrays):
    checksum = hashlib.sha256(_canonical(config).encode("utf-8"))
    for item in arrays:
        a = np.ascontiguousarray(item)
        checksum.update(repr((a.shape, a.dtype.str)).encode())
        checksum.update(memoryview(a).cast("B"))
    return checksum.hexdigest()


def _channels(features, radii):
    """Keep one copy of the raw/gray values even when multiple radii are requested."""
    return {
        (feature if len(radii) == 1 or feature in ("intensity", "gray") else f"{feature}_r{r}"): j
        * len(features)
        + i
        for j, r in enumerate(radii)
        for i, feature in enumerate(features)
        if j == 0 or feature not in ("intensity", "gray")
    }


@dataclass
class VoxelMaps:
    """Values at foreground centers in C-order, without background rows."""

    data: pd.DataFrame
    geometry: dict
    metadata: dict
    config: dict
    fingerprint: str
    cache_hit: bool = False

    @property
    def shape(self):
        return tuple(reversed(self.geometry["shape"][: self.geometry["ndim"]]))

    @property
    def coordinates(self):
        """Integer y,x or z,y,x positions corresponding to the data rows."""
        return np.column_stack(np.unravel_index(self.data.index.to_numpy(), self.shape))

    def dense(self, name, *, fill=np.nan):
        """Reconstitute a map with the exact input shape; background is missing by default."""
        result = np.full(self.shape, fill, dtype=float)
        result.flat[self.data.index.to_numpy()] = self.data[name].to_numpy()
        return result

    def plot(self, name, *, index=None, ax=None):
        """Display the requested map on a chosen axial plane or the largest ROI plane."""
        import matplotlib.pyplot as plt

        from .plot_style import SEQUENTIAL

        data = self.dense(name)
        if data.ndim == 3:
            if index is None:
                index = int(np.isfinite(data).sum(axis=(1, 2)).argmax())
            data = data[index]
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
        image = ax.imshow(data, cmap=SEQUENTIAL, interpolation="nearest", origin="lower")
        ax.set(title=name, xlabel="Voxel x", ylabel="Voxel y")
        ax.figure.colorbar(image, ax=ax)
        return ax

    def _header(self):
        return dict(
            schema=_SCHEMA,
            geometry=self.geometry,
            metadata=self.metadata,
            config=self.config,
            fingerprint=self.fingerprint,
            columns=list(self.data.columns),
        )

    def _store(self, path):
        positions = self.data.index.to_numpy(dtype=np.int64)
        values = self.data.to_numpy(dtype=np.float64)
        header = self._header()
        checksum = _digest(header, positions, values)
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as file:
            temporary = Path(file.name)
        try:
            with temporary.open("wb") as file:
                np.savez_compressed(
                    file,
                    positions=positions,
                    values=values,
                    header=_canonical(header),
                    checksum=checksum,
                )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def save(self, output, *, nifti=False):
        """Save reusable maps and an identified table. Optional NIfTI maps retain the affine."""
        with new_directory(output) as stage:
            self._store(stage / "maps.npz")
            write_json(stage / "protocol.json", self._header())
            xyz = pd.DataFrame(
                self.coordinates, columns=list("zyx"[-len(self.shape) :]), index=self.data.index
            )
            pd.concat([xyz, self.data], axis=1).to_csv(stage / "voxels.csv", index=True)
            if nifti:
                for name in self.data:
                    write_volume(stage / f"{name}.nii.gz", self.dense(name), self.geometry)
        return Path(output)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_dir():
            path = path / "maps.npz"
        with np.load(path, allow_pickle=False) as archive:
            header = json.loads(str(archive["header"].item()))
            positions = archive["positions"]
            values = archive["values"]
            checksum = archive["checksum"].item()
        if (
            header["schema"] != _SCHEMA
            or checksum != _digest(header, positions, values)
            or positions.dtype != np.int64
            or positions.ndim != 1
            or not len(positions)
            or positions[0] < 0
            or not (np.diff(positions) > 0).all()
            or positions[-1] >= np.prod(header["geometry"]["shape"])
            or values.shape != (len(positions), len(header["columns"]))
            or values.dtype != np.float64
            or np.isinf(values).any()
        ):
            raise ValueError("Inconsistent or damaged voxel-map archive.")
        columns = header["columns"]
        config = header["config"]
        if tuple(columns) != tuple(_channels(config["features"], config["radii"])) or not set(
            config["features"]
        ) <= set(FEATURES):
            raise ValueError("Voxel-map columns do not match the measurement specification.")
        for j, name in enumerate(columns):
            empty = np.isnan(values[:, j])
            if name == "homogeneity" or name.startswith("homogeneity_r"):
                count = name.replace("homogeneity", "pair_count")
                if config.get("empty_pair_homogeneity") == "nan":
                    if count in columns and not np.array_equal(
                        empty, values[:, columns.index(count)] == 0
                    ):
                        raise ValueError("Inconsistent empty homogeneity windows.")
                    continue
            if empty.any():
                raise ValueError("Unexpected missing values in voxel-map archive.")
        frame = pd.DataFrame(values, columns=columns, index=pd.Index(positions, name="voxel_index"))
        return cls(frame, header["geometry"], header["metadata"], config, header["fingerprint"])


def maps(
    sample,
    *,
    features=DEFAULT_FEATURES,
    radii=(1,),
    bin_count=None,
    bin_width=None,
    plane=None,
    roi_label=1,
    n_jobs=1,
    cache=None,
    device="cpu",
):
    """Measure local features at ROI voxels, masking outside neighbors and clipping at edges.

    Radius r means a window of side 2*r+1 voxels. Gray levels are fixed over the
    entire selected ROI. Pair measurements pool undirected distance-one pairs
    within each masked window. Empty pair sets have undefined homogeneity
    (NaN), zero pair counts and legacy zero contrast and dissimilarity.
    """
    if not isinstance(sample, ImageSample):
        raise TypeError("Supply an ImageSample or use voxel.batch for cohort input.")
    geometry = sample.image.geometry
    if plane is None:
        plane = "2d" if geometry["ndim"] == 2 else "3d"
    if plane not in ("2d", "3d") or (geometry["ndim"] == 2 and plane != "2d"):
        raise ValueError("Choose plane='2d' or '3d' compatible with the image.")
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose device='cpu' or device='cuda'.")
    radii = [positive(r, "Kernel radius") for r in radii]
    features = list(features)
    if not radii or len(set(radii)) != len(radii):
        raise ValueError("Choose distinct, nonempty kernel radii.")
    if not features or len(set(features)) != len(features) or not set(features) <= set(FEATURES):
        raise ValueError(f"Choose distinct features from {FEATURES}.")
    if bin_count is None and bin_width is None:
        bin_count = 16
    config = dict(
        features=features,
        radii=radii,
        in_plane=plane == "2d",
        label=checked_label(roi_label),
        discretization=_discretization(bin_width, bin_count),
    )
    native = resolve_backend("rust")
    values = array3(sample.image.array)
    labels = array3(sample.mask.array)
    positions = np.flatnonzero(labels.ravel() == config["label"])
    if not len(positions):
        raise ValueError("The selected ROI is empty.")
    n_jobs = positive(n_jobs, "n_jobs")
    settings = dict(
        config,
        device=device,
        implementation=native.IMPLEMENTATION_SHA256,
        empty_pair_homogeneity="nan",
    )
    fingerprint = _digest(
        dict(schema=_SCHEMA, settings=settings, geometry=geometry, metadata=sample.metadata),
        values,
        labels,
    )
    if cache is not None:
        path = Path(cache) / (fingerprint + ".npz")
        if path.is_file():
            try:
                saved = VoxelMaps.load(path)
                if saved.fingerprint == fingerprint and np.array_equal(positions, saved.data.index):
                    saved.cache_hit = True
                    return saved
            except (ValueError, KeyError, EOFError, BadZipFile, OSError):
                # Truncated/corrupt entries are recomputed and atomically republished.
                pass

    def native_maps(params):
        return native.local_maps(
            values, labels, encode_json(geometry), encode_json(dict(params, n_jobs=n_jobs))
        )

    if device == "cpu":
        result = native_maps(config)
    else:
        from ._voxel_cuda import cuda_maps

        bins = native_maps(dict(config, features=["gray"], radii=[1]))[:, 0]
        result = cuda_maps(values, positions, bins, config)
    channels = _channels(features, radii)
    frame = pd.DataFrame(
        result[:, list(channels.values())],
        columns=list(channels),
        index=pd.Index(positions, name="voxel_index"),
    )
    saved = VoxelMaps(frame, geometry, sample.metadata, settings, fingerprint)
    if cache is not None:
        saved._store(path)
    return saved


def batch(samples, *, roi_label=1, max_header_drift_mm=0.0, **kwargs):
    """Stream a cohort one sample at a time. A manifest's per-row ROI label takes precedence."""
    for sample, label, audit in samples_from(samples, roi_label, max_header_drift_mm):
        result = maps(sample, roi_label=label, **kwargs)
        result.config["source"] = audit
        yield result
