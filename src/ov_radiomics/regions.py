"""Measure explicitly labelled lesions, physical annuli and planar texture profiles."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np
import pandas as pd

from . import mask
from ._backend import resolve_backend
from ._native_common import array_features_typed_or_json, encode_json
from ._region_io import (
    array3,
    checked_label,
    new_directory,
    samples_from,
    spacing_mm,
    write_json,
    write_volume,
)
from ._types import ImageSample, ImageVolume, MaskVolume
from ._validation import verified_index
from .filters import _discretization, _roi_crop


def _boundary(selected):
    return any(
        np.take(selected, [0, selected.shape[axis] - 1], axis=axis).any()
        for axis in range(selected.ndim)
    )


def _section(
    volume: ImageVolume, selected: np.ndarray, axis: int, index: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Use the selected slice's in-plane affine and original world origin."""
    geometry = volume.geometry
    transform = volume.affine.copy()
    normal = 2 - axis  # caller axes follow NumPy z,y,x
    axes = [j for j in range(3) if j != normal] + [normal]
    transform[:3, 3] += transform[:3, normal] * index
    transform[:, :3] = transform[:, axes]
    section = np.take(selected, index, axis=axis)
    geometry.update(ndim=2, shape=[*section.shape[::-1], 1], affine=transform.tolist())
    return np.take(volume.array, index, axis=axis), section, geometry


def _planar(values, selected, geometry, config):
    return resolve_backend("rust").planar_features(
        array3(values),
        array3(selected.astype(np.uint32)),
        encode_json(geometry),
        1,
        encode_json(config),
    )


def _measure(sample, selected, mode, axis, slices, config):
    volume = sample.image
    if mode == "3d":
        crop, geometry = _roi_crop(selected, volume)
        values = array_features_typed_or_json(
            np.ascontiguousarray(volume.array[crop]),
            np.ascontiguousarray(selected[crop], dtype=np.uint32),
            image_geometry=geometry,
            mask_geometry=geometry,
            config=config,
            roi_label=1,
        )
        return {name: float(value) for name, value in values.items()}, None, []
    if selected.ndim == 2:
        return _planar(volume.array, selected, volume.geometry, config), None, []
    if mode == "2.5d":
        geometry = volume.geometry
        normal = 2 - axis
        order = [i for i in range(3) if i != normal] + [normal]
        affine = volume.affine.copy()
        affine[:, :3] = affine[:, order]
        data = np.moveaxis(volume.array, axis, 0)
        geometry.update(shape=list(data.shape[::-1]), affine=affine.tolist())
        return _planar(data, np.moveaxis(selected, axis, 0), geometry, config), None, []
    counts = np.moveaxis(selected, axis, 0).reshape(selected.shape[axis], -1).sum(axis=1)
    if slices == "largest":
        indices = [int(counts.argmax())]
    else:
        indices = np.flatnonzero(counts).tolist()
    rows = [
        dict(
            slice=i, pixels=int(counts[i]), **_planar(*_section(volume, selected, axis, i), config)
        )
        for i in indices
    ]
    frame = pd.DataFrame(rows)
    numeric = frame.drop(columns=["slice", "pixels"])
    if slices == "weighted":
        weights = frame.pixels
        means = numeric.multiply(weights, axis=0).sum(axis=0) / numeric.notna().multiply(
            weights, axis=0
        ).sum(axis=0)
    else:
        means = numeric.mean(axis=0)
    return means.to_dict(), indices[0] if slices == "largest" else None, rows


@dataclass
class RegionResult:
    """One row per requested region. Empty regions stay visible in features and QC."""

    features: pd.DataFrame
    qc: pd.DataFrame
    slices: pd.DataFrame
    masks: dict
    geometry: dict
    config: dict

    def wide(self):
        """Return one record per sample, using a distinct region prefix per column."""
        frame = verified_index(self.features, ["ID", "patient_id", "region"])
        if frame.shape[1] == 0:
            return self.features[["ID", "patient_id"]].drop_duplicates().reset_index(drop=True)
        pieces = []
        for region in self.features.region.unique():
            part = frame.xs(region, level="region")
            pieces.append(part.add_prefix(f"{region}::"))
        return pd.concat(pieces, axis=1).reset_index()

    def save(self, output, *, nifti=False):
        """Write feature/QC tables, measurement settings and spatially aligned masks."""
        with new_directory(output) as stage:
            self.features.to_csv(stage / "regions.csv", index=False)
            self.wide().to_csv(stage / "features.csv", index=False)
            self.qc.to_csv(stage / "quality.csv", index=False)
            if not self.slices.empty:
                self.slices.to_csv(stage / "slices.csv", index=False)
            write_json(stage / "protocol.json", dict(geometry=self.geometry, config=self.config))
            np.savez_compressed(stage / "masks.npz", **self.masks)
            if nifti:
                for name, data in self.masks.items():
                    write_volume(stage / f"{name}.nii.gz", data, self.geometry)
        return Path(output)


def _regions(sample, labels, rings_mm, organ_mask, names):
    values = sample.mask.array
    for label in labels:
        selected = values == label
        yield names[label], selected
        if not rings_mm:
            continue
        source = mask.from_array(selected, geometry=sample.image.geometry)
        inner = 0.0
        for outer in rings_mm:
            if selected.any():
                ring = mask.peritumoral_ring(
                    source, inner_mm=inner, outer_mm=outer, organ_mask=organ_mask
                )
                region = (ring.array > 0) & (values == 0)
            else:
                region = np.zeros_like(selected)
            yield f"ring-{label}-{inner:g}-{outer:g}mm", region
            inner = outer


def extract(
    sample: ImageSample,
    *,
    labels: Iterable[int] = (1,),
    rings_mm: Iterable[float] = (),
    organ_mask: Optional[MaskVolume] = None,
    mode: Optional[str] = None,
    slice_axis: int = 0,
    slice_aggregation: str = "largest",
    aggregation: str = "direction_mean",
    bin_count: Optional[int] = None,
    bin_width: Optional[float] = None,
    on_empty: str = "record",
    _prefix: str = "roi",
) -> RegionResult:
    """Extract a labelled 2D image, independent 2D slices, pooled 2.5D or 3D measurements.

    Rings use consecutive physical outer edges in mm and exclude all nonzero
    source labels. The default is one 3D measurement per region for a 3D scan,
    and 102 planar features for a true 2D input. Slice axes are NumPy z,y,x.
    """
    if not isinstance(sample, ImageSample):
        raise TypeError("Use an ImageSample, or regions.batch for a cohort.")
    geometry = sample.image.geometry
    ndim = geometry["ndim"]
    mode = ("2d" if ndim == 2 else "3d") if mode is None else str(mode).lower()
    if mode not in ("2d", "2.5d", "3d") or (ndim == 2 and mode != "2d"):
        raise ValueError("Choose 2d for planar inputs or 2d / 2.5d / 3d for a volume.")
    if type(slice_axis) is not int or slice_axis not in (0, 1, 2):
        raise ValueError("slice_axis must be 0, 1 or 2 (z, y or x).")
    if slice_aggregation not in ("largest", "mean", "weighted"):
        raise ValueError("Use largest, mean or weighted for 2D slice aggregation.")
    if mode != "2d" and slice_aggregation != "largest":
        raise ValueError("Slice averaging is only defined for mode='2d'.")
    if aggregation not in ("direction_mean", "merge_matrices"):
        raise ValueError("Choose direction_mean or merge_matrices.")
    if on_empty not in ("raise", "record"):
        raise ValueError("on_empty must be raise or record.")
    if _prefix not in ("habitat", "roi"):
        raise ValueError("Invalid region label prefix.")
    labels = tuple(checked_label(v) for v in labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Specify distinct, nonempty ROI labels.")
    rings = tuple(float(v) for v in rings_mm)
    if any(not np.isfinite(b) or b <= a for a, b in zip((0.0, *rings), rings)):
        raise ValueError("Ring outer edges must be finite, positive and strictly increasing.")
    if len({f"{v:g}" for v in rings}) != len(rings):
        raise ValueError("Ring values have ambiguous six-significant-digit region names.")
    if organ_mask is not None:
        if not isinstance(organ_mask, MaskVolume) or not rings:
            raise ValueError("Provide a MaskVolume as organ_mask with nonempty rings_mm.")
        ImageSample(sample.metadata, sample.image, organ_mask)
    if bin_count is None and bin_width is None:
        bin_count = 32
    spacing = spacing_mm(geometry)
    measure = float(np.prod(spacing))
    config = dict(
        profile="python_original_v1" if mode == "3d" else "python_original93_v1",
        discretization=_discretization(bin_width, bin_count),
        aggregation=aggregation,
        gldm_alpha=0,
        voxel_array_shift=0.0,
    )
    identity = dict(ID=sample.metadata["sample_id"], patient_id=sample.metadata["patient_id"])
    names = {v: f"{_prefix}-{v}" for v in labels}
    values, checks, masks = [], [], {}
    sections: list[dict[str, object]] = []
    for region, selected in _regions(sample, labels, rings, organ_mask, names):
        base = dict(**identity, region=region)
        voxels = int(selected.sum())
        features, index, rows = {}, None, []
        if not voxels:
            if on_empty == "raise":
                raise ValueError(f"Requested region is empty: {region}.")
        else:
            features, index, rows = _measure(
                sample, selected, mode, slice_axis, slice_aggregation, config
            )
        values.append({**base, **features})
        checks.append(
            dict(
                **base,
                voxels=voxels,
                measure=voxels * measure,
                unit=f"mm{ndim}",
                touches_edge=_boundary(selected),
                selected_slice=index,
                status="ok" if voxels else "empty",
                reason="" if voxels else "no_selected_voxels",
                undefined=sum(not np.isfinite(v) for v in features.values()),
            )
        )
        sections.extend({**base, **row} for row in rows)
        masks[region] = selected
    protocol = dict(
        mode=mode,
        labels=labels,
        rings_mm=rings,
        organ_restricted=organ_mask is not None,
        slice_axis=slice_axis,
        slice_aggregation=slice_aggregation if mode == "2d" else None,
        extraction=config,
    )
    return RegionResult(
        pd.DataFrame(values),
        pd.DataFrame(checks),
        pd.DataFrame(sections),
        masks,
        geometry,
        protocol,
    )


def batch(samples, *, max_header_drift_mm: float = 0.0, **kwargs: Any) -> Iterator[RegionResult]:
    """Yield one RegionResult at a time. Explicit labels override manifest defaults."""
    for sample, label, audit in samples_from(samples, max_header_drift_mm=max_header_drift_mm):
        options = dict(kwargs)
        options.setdefault("labels", (label,))
        result = extract(sample, **options)
        result.config["source"] = audit
        yield result
