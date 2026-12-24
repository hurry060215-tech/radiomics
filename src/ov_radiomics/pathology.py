"""Lightweight decoded patches, native QC/features, hierarchy and tile overlays.

Coordinates are level-0 pixel edges; mpp is optional and never inferred from DPI
or magnification. Native iterators retain one decoded image and one current patch
or overlay block. No optional WSI/container/reference package is imported here.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ._backend import resolve_backend
from ._native_common import encode_json
from ._types import FeatureTable, PredictionTable, TileTable
from ._wsi_buffers import (
    prediction_buffer,
    raster_input,
    raster_record,
    restore_summary,
    score_buffer,
    table_handle,
)


def _dumps(value):
    return encode_json(value)


def _call(operation, **kwargs):
    return json.loads(
        resolve_backend("rust").pathology_json(_dumps(dict(operation=operation, **kwargs)))
    )


class RasterImage:
    """Detached decoded pixels with explicit list export for interchange."""

    _handle = None

    def __init__(self, value):
        native = resolve_backend("rust")
        if hasattr(native, "pathology_raster_typed"):
            source = raster_record(value)
            if source is not None:
                self._handle = native.pathology_raster_typed(**source)
                return
        self._payload = _call("validate_image", image=value)

    @classmethod
    def _from_native(cls, value):
        instance = cls.__new__(cls)
        if isinstance(value, dict):
            instance._payload = value
        else:
            instance._handle = value
        return instance

    def to_dict(self):
        if self._handle is None:
            return deepcopy(self._payload)
        array = self.array
        kind, _ = raster_input(array)
        return dict(
            width=array.shape[1],
            height=array.shape[0],
            pixels={kind: array.ravel().tolist()},
        )

    def __reduce__(self):
        return type(self), (self.to_dict(),)

    @property
    def array(self):
        if self._handle is not None:
            return self._handle.array()
        kind, values = next(iter(self._payload["pixels"].items()))
        shape = (self._payload["height"], self._payload["width"]) + ((3,) if kind == "Rgb8" else ())
        return np.asarray(values, dtype=np.uint16 if kind == "Gray16" else np.uint8).reshape(shape)


def from_array(array):
    kind, source = raster_input(array)
    native = resolve_backend("rust")
    if hasattr(native, "pathology_raster_typed"):
        return RasterImage._from_native(native.pathology_raster_typed(**source))
    values = next(iter(source.values()))
    return RasterImage(
        dict(
            width=values.shape[1],
            height=values.shape[0],
            pixels={kind: values.ravel(order="C").tolist()},
        )
    )


def read_image(path):
    native = resolve_backend("rust")
    if hasattr(native, "pathology_raster_typed"):
        return RasterImage._from_native(native.pathology_raster_typed(path=str(path)))
    return RasterImage._from_native(_call("read_image", path=str(path)))


class Patch:
    _handle = None

    def __init__(self, payload, qc=None):
        if isinstance(payload, dict) and set(payload) == {"image", "record"}:
            native = resolve_backend("rust")
            if hasattr(native, "pathology_patch_typed"):
                source = raster_record(payload["image"])
                if source is not None:
                    self._handle = native.pathology_raster_typed(**source)
                    payload = dict(record=payload["record"])
        self._payload = deepcopy(payload)
        self._qc = deepcopy(qc)

    @classmethod
    def _from_buffer(cls, record, handle, qc=None):
        instance = cls.__new__(cls)
        instance._payload = dict(record=record)
        instance._qc = qc
        instance._handle = handle
        return instance

    def to_dict(self):
        if self._handle is not None:
            return dict(record=self.record, image=self.image.to_dict())
        return deepcopy(self._payload)

    def __reduce__(self):
        return type(self), (self.to_dict(), self.qc)

    @property
    def record(self):
        return deepcopy(self._payload["record"])

    @property
    def image(self):
        if self._handle is not None:
            return RasterImage._from_native(self._handle)
        return RasterImage._from_native(deepcopy(self._payload["image"]))

    @property
    def qc(self):
        if isinstance(self._qc, dict) and isinstance(self._qc.get("tissue_mask"), np.ndarray):
            metadata = {k: deepcopy(v) for k, v in self._qc.items() if k != "tissue_mask"}
            return dict(metadata, tissue_mask=self._qc["tissue_mask"].tolist())
        return deepcopy(self._qc)


class PatchStream:
    def __init__(self, iterator):
        self._iterator = iterator

    def __iter__(self):
        return self

    def __next__(self):
        patch = next(self._iterator)
        if isinstance(patch, str):
            return Patch(json.loads(patch))
        metadata, raster = patch
        return Patch._from_buffer(json.loads(metadata), raster)


def tile_image(
    image,
    *,
    patient_id,
    slide_id,
    source=None,
    patch_size=(256, 256),
    stride=None,
    edge="drop",
    pad_value=0,
    origin0=(0.0, 0.0),
    pixel_size0=(1.0, 1.0),
    mpp_x_um=None,
    mpp_y_um=None,
):
    """Stream patches; sizes/stride are (width,height) in decoded patch pixels."""
    native = resolve_backend("rust")
    typed = getattr(native, "pathology_tiles_typed", None)
    if isinstance(image, (str, Path)):
        source = str(image) if source is None else source
        if typed is not None:
            buffers = dict(path=str(image))
        else:
            image = read_image(image)
    elif typed is not None:
        if isinstance(image, RasterImage):
            if image._handle is None:
                _, buffers = raster_input(image.array)
            else:
                buffers = dict(raster=image._handle)
        else:
            _, buffers = raster_input(image)
    elif not isinstance(image, RasterImage):
        image = from_array(image)
    if source is None:
        raise ValueError("Provide explicit provenance source for an already decoded image.")
    payload = dict(
        spec=dict(
            patch_size=list(patch_size),
            stride=list(stride or patch_size),
            edge=edge,
            pad_value=pad_value,
        ),
        metadata=dict(
            patient_id=patient_id,
            slide_id=slide_id,
            source=source,
            origin0=list(origin0),
            pixel_size0=list(pixel_size0),
            mpp_x_um=mpp_x_um,
            mpp_y_um=mpp_y_um,
        ),
    )
    if typed is not None:
        return PatchStream(typed(_dumps(payload), **buffers))
    return PatchStream(native.pathology_tiles(_dumps(dict(payload, image=image.to_dict()))))


_QC_DEFAULTS = dict(
    white_threshold=240.0,
    low_saturation_threshold=0.1,
    black_threshold=15.0,
    border_band_px=1,
    tissue_s_min=0.1,
    tissue_v_min=0.05,
    tissue_v_max=0.95,
    max_white_fraction=None,
    max_low_saturation_fraction=None,
    max_black_border_fraction=None,
    min_tissue_fraction=None,
    min_laplacian_variance=None,
)


def qc_patches(patches, *, config=None):
    """Yield every patch with raw QC and exclusion reasons; never delete files."""
    effective = {**_QC_DEFAULTS, **(config or {})}
    for patch in patches:
        if getattr(patch, "_handle", None) is not None:
            payload = _dumps(dict(operation="qc", record=patch.record, config=effective))
            metadata, tissue = resolve_backend("rust").pathology_patch_typed(patch._handle, payload)
            record, qc = json.loads(metadata)
            qc["tissue_mask"] = tissue
            yield Patch._from_buffer(record, patch._handle, qc)
            continue
        output = _call("qc", patch=patch.to_dict(), config=effective)
        yield Patch(dict(record=output["record"], image=patch.to_dict()["image"]), output["qc"])


def color_features(patch, *, config, tissue_mask=None):
    """sRGB/D65 fixed-bin statistics. Hue is circular; no linear mean of angles."""
    return _measurement("color", patch, config, tissue_mask)


def texture_features(patch, *, config, tissue_mask=None):
    """Explicit Gray8/Gray16; reuse the same radiomics feature engine."""
    values = _measurement("texture", patch, config, tissue_mask)
    return {name: float(value) for name, value in values.items()}


def _measurement(operation, patch, config, mask):
    tissue = _tissue_mask(patch, mask)
    if getattr(patch, "_handle", None) is not None:
        metadata = _dumps(dict(operation=operation, record=patch.record, config=config))
        result, _ = resolve_backend("rust").pathology_patch_typed(patch._handle, metadata, tissue)
        return json.loads(result)
    return _call(
        operation,
        patch=patch.to_dict(),
        config=config,
        tissue_mask=None if tissue is None else tissue.ravel().tolist(),
    )


def _tissue_mask(patch, mask):
    if mask is None:
        return None
    values = np.asarray(mask)
    record = patch.record
    shape = (record["patch_height"], record["patch_width"])
    if values.shape not in (shape, (shape[0] * shape[1],)):
        raise ValueError(
            "Tissue mask shape/axes must match the decoded patch, or be an explicit x-fastest flat"
            " buffer."
        )
    if (
        values.dtype.kind not in "bifu"
        or not np.isfinite(values).all()
        or not np.isin(values, [0, 1]).all()
    ):
        raise ValueError(
            "Tissue masks require finite Boolean or explicit binary 0/1 values; NaN is not tissue."
        )
    return np.require(values, dtype=bool, requirements=["C", "A"]).reshape(shape)


def _mask(labels):
    array = np.asarray(labels)
    if (
        array.ndim != 2
        or array.dtype.kind not in "iu"
        or (array < 0).any()
        or (array > 2**32 - 1).any()
    ):
        raise ValueError(
            "Masks must be 2D nonnegative integer labels in uint32 range, without truncation."
        )
    return array


def _mask_measurement(operation, array, **params):
    native = resolve_backend("rust")
    if hasattr(native, "pathology_masks_typed"):
        labels = np.require(array, dtype=np.uint32, requirements=["C", "A"])
        return json.loads(
            native.pathology_masks_typed(_dumps(dict(operation=operation, **params)), labels)
        )
    if operation != "objects_for_tile":
        params["height"], params["width"] = array.shape
    return _call(operation, labels=array.ravel().tolist(), **params)


def annotation_coverage(labels, *, classes, valid_pixels=None):
    array = _mask(labels)
    height, width = array.shape
    return _mask_measurement(
        "annotation",
        array,
        rect=list(valid_pixels or (0, 0, width, height)),
        classes=list(classes),
    )


def object_features(
    labels,
    *,
    kind,
    connectivity,
    valid_pixels=None,
    patch_mpp_um=None,
    overlapping_tiles=False,
    tile=None,
):
    """Patch-local instance/semantic statistics. Overlap counts are never summed."""
    array = _mask(labels)
    height, width = array.shape
    connectivity = {4: "four", 8: "eight"}.get(connectivity, connectivity)
    if tile is not None:
        if valid_pixels is not None or patch_mpp_um is not None:
            raise ValueError(
                "TileRecord supplies valid pixels and physical scale; do not supply conflicting"
                " overrides."
            )
        record = tile.record if isinstance(tile, Patch) else tile
        if [width, height] != [record["patch_width"], record["patch_height"]]:
            raise ValueError("Mask dimensions differ from TileRecord.")
        return _mask_measurement(
            "objects_for_tile",
            array,
            record=record,
            kind=kind,
            connectivity=connectivity,
            overlapping_tiles=overlapping_tiles,
        )
    return _mask_measurement(
        "objects",
        array,
        rect=list(valid_pixels or (0, 0, width, height)),
        kind=kind,
        connectivity=connectivity,
        patch_mpp_um=patch_mpp_um,
        overlapping_tiles=overlapping_tiles,
    )


@dataclass
class AggregationResult:
    report: dict
    slide_features: FeatureTable
    patient_features: FeatureTable

    @property
    def slides(self):
        return pd.DataFrame(self.report["slides"])

    @property
    def patients(self):
        return pd.DataFrame(self.report["patients"])


class _SummaryTable(FeatureTable):
    """Expose copies to callers and retain the native zero-plus-missing convention."""

    def __init__(self, metadata, arrays):
        self._payload = metadata
        self._values, self._missing = arrays[:2]

    def _copy_payload(self):
        result = deepcopy(self._payload)
        result["data"].update(
            values=self._values.ravel().tolist(),
            missing=self._missing.ravel().tolist(),
        )
        return result

    @property
    def features(self):
        data = self._values.copy()
        data[self._missing] = np.nan
        frame = pd.DataFrame(data, columns=[f["name"] for f in self._payload["features"]])
        frame.insert(0, "ID", [s["sample_id"] for s in self._payload["samples"]])
        return frame


class _TypedAggregation(AggregationResult):
    """Avoid constructing per-feature dictionaries until a report is requested."""

    def __init__(self, header, slides, patients):
        metadata = json.loads(header)
        self.slide_features = _SummaryTable(metadata["slide_features"], slides)
        self.patient_features = _SummaryTable(metadata["patient_features"], patients)
        self._report = metadata["report"]
        self._summaries: Optional[tuple] = (slides, patients)

    @property
    def report(self):
        if self._summaries is not None:
            for key, arrays in zip(("slide", "patient"), self._summaries):
                restore_summary(
                    self._report[key + "s"], self._report[key + "_feature_names"], arrays
                )
            self._summaries = None
        return self._report

    @report.setter
    def report(self, value):
        self._report = value
        self._summaries = None


def aggregate(
    table,
    *,
    tile_weight="equal",
    patient_weight="equal",
    patient_stats=("mean", "std", "max", "q25", "q50", "q75"),
):
    """Six tile→slide summaries, then declared slide→patient summaries; equal slides by default."""
    native = resolve_backend("rust")
    config = dict(
        tile_weight=tile_weight,
        patient_weight=patient_weight,
        patient_stats=list(patient_stats),
    )
    if hasattr(native, "pathology_aggregate_typed"):
        return _TypedAggregation(
            *native.pathology_aggregate_typed(table_handle(table), _dumps(config))
        )
    payload = _call(
        "aggregate",
        table=table.to_dict() if isinstance(table, TileTable) else table,
        config=config,
    )
    return AggregationResult(
        payload["report"],
        FeatureTable._from_native(payload["slide_features"]),
        FeatureTable._from_native(payload["patient_features"]),
    )


class OverlayStream:
    def __init__(self, iterator, canvas, provenance):
        self._iterator = iterator
        self._canvas = deepcopy(canvas)
        self._provenance = deepcopy(provenance)

    @property
    def canvas(self):
        return deepcopy(self._canvas)

    def __iter__(self):
        return self

    def __next__(self):
        output = next(self._iterator)
        if not isinstance(output, str):
            x, y, origin, spacing, values, coverage, missing, alpha = output
            return dict(
                x=x,
                y=y,
                width=values.shape[1],
                height=values.shape[0],
                origin0=list(origin),
                pixel_size0=list(spacing),
                values=values,
                coverage=coverage,
                missing=missing,
                alpha=alpha,
            )
        block = json.loads(output)
        shape = (block["height"], block["width"])
        block["values"] = np.asarray([float(v) for v in block["values"]]).reshape(shape)
        for key, dtype in [("coverage", np.uint64), ("missing", bool), ("alpha", np.uint8)]:
            block[key] = np.asarray(block[key], dtype=dtype).reshape(shape)
        return block

    def save(self, directory, *, overwrite=False):
        """Save one compressed NumPy block at a time and original global canvas metadata."""
        path = Path(directory)
        if path.exists() and any(path.iterdir()) and not overwrite:
            raise FileExistsError(
                "Overlay output is nonempty; choose a new directory or pass overwrite=True."
            )
        path.mkdir(parents=True, exist_ok=True)
        blocks = []
        for block in self:
            name = f"block-{block['y']:012}-{block['x']:012}.npz"
            np.savez_compressed(
                path / name, **{k: block[k] for k in ("values", "coverage", "missing", "alpha")}
            )
            blocks.append(
                {
                    k: v
                    for k, v in block.items()
                    if k not in ("values", "coverage", "missing", "alpha")
                }
                | dict(path=name)
            )
        manifest = dict(
            schema="radiomics.overlay.v1",
            coordinate_space="level0_pixel_edges",
            canvas=self.canvas,
            blocks=blocks,
            algorithm=(
                "native global-index pixel-center sampling; half-open rectangles; overlap mean"
            ),
            provenance=self._provenance,
        )
        (path / "manifest.json").write_text(_dumps(manifest), encoding="utf-8")
        return manifest


def rasterize_predictions(
    table,
    predictions=None,
    *,
    slide_id=None,
    class_name=None,
    canvas,
    block_size=(512, 512),
    feature=None,
    tile_ids=None,
    scores=None,
    prediction_unit="tile",
    clip=False,
):
    """Actual tile scores/features only; patient probability broadcasting is an error."""
    native = resolve_backend("rust")
    typed = getattr(native, "pathology_overlay_typed", None)
    matrix = None
    common = {}
    if typed is None:
        common["table"] = table.to_dict() if isinstance(table, TileTable) else table
    common.update(canvas=canvas, block_size=list(block_size))
    if predictions is not None:
        if feature is not None or scores is not None or tile_ids is not None:
            raise ValueError(
                "Select one overlay source: predictions, feature, or explicit tile scores."
            )
        if isinstance(predictions, PredictionTable):
            # The adapter builds fresh metadata rows without mutating the score source.
            predictions = (
                predictions._payload
                if typed is not None and type(predictions) is PredictionTable
                else predictions.to_dict()
            )
        if typed is not None:
            predictions, matrix = prediction_buffer(predictions)
        payload = dict(
            operation="predictions",
            predictions=predictions,
            slide_id=slide_id,
            **{"class": class_name},
            clip=clip,
            **common,
        )
    elif feature is not None:
        if scores is not None or tile_ids is not None:
            raise ValueError("Feature and explicit tile scores cannot be mixed.")
        payload = dict(
            operation="features", slide_id=slide_id, feature=feature, clip=clip, **common
        )
    else:
        if tile_ids is None or scores is None:
            raise ValueError("Supply explicit tile IDs and real tile-level scores.")
        payload = dict(
            operation="scores",
            ids=list(tile_ids),
            **({"scores": list(scores)} if typed is None else {}),
            config=dict(prediction_unit=prediction_unit, clip=clip),
            **common,
        )
        if typed is not None:
            matrix = score_buffer(scores)
    if typed is not None:
        iterator, digest = typed(table_handle(table), _dumps(payload), matrix)
    else:
        serialized = _dumps(payload)
        iterator = native.pathology_overlay(serialized)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    provenance = dict(
        input_configuration_sha256=digest,
        source=payload["operation"],
        slide_id=slide_id,
        feature=feature,
        class_name=class_name,
        package_version=native.CORE_VERSION,
    )
    if typed is not None:
        provenance["digest_format"] = "radiomics.overlay.typed.v1"
    return OverlayStream(iterator, canvas, provenance)
