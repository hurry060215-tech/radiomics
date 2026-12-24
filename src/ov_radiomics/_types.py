"""Owned Python views of canonical native data objects; numerical work stays Rust."""

import json
from copy import deepcopy
from typing import Any, Callable, Optional

from ._backend import resolve_backend


class TileTable:
    """Validated patient→slide→tile metadata and optional numeric features.

    The native snapshot owns the embedding. The features property returns an
    independent matrix with NaN for missing entries. Use to_dict to export
    the canonical list-based interchange schema.
    """

    _handle: Any = None
    _table: Optional[dict[str, Any]]

    def __init__(self, table, provenance=None):
        if isinstance(table, TileTable):
            self._provenance = table.provenance if provenance is None else deepcopy(provenance)
            self._handle = table._handle
            self._table = None if self._handle is not None else table.to_dict()
            return
        native = resolve_backend("rust")
        if hasattr(native, "validate_tile_table_typed"):
            from ._wsi_buffers import validate_table

            self._handle = validate_table(native, table)
            self._table = None
        else:
            if not hasattr(native, "validate_tile_table"):
                raise ImportError("Rebuild the current native extension for TileTable support.")
            self._table = json.loads(native.validate_tile_table(json.dumps(table, allow_nan=False)))
        self._provenance = deepcopy(provenance or {})

    def _metadata(self):
        if self._table is None:
            if self._handle is None:
                raise RuntimeError("Missing native tile table.")
            self._table = json.loads(self._handle.metadata())
        return self._table

    def _feature_dict(self):
        if self._handle is None:
            return deepcopy(self._metadata()["features"])
        buffers = self._handle.arrays()
        if buffers is None:
            return None
        values, missing = buffers
        return dict(
            rows=values.shape[0],
            cols=values.shape[1],
            values=values.ravel().tolist(),
            missing=missing.ravel().tolist(),
        )

    def to_dict(self) -> dict[str, Any]:
        header = deepcopy(self._metadata())
        if self._handle is not None:
            return dict(tiles=header.pop("tiles"), features=self._feature_dict(), **header)
        return header

    def __reduce__(self):
        return type(self), (self.to_dict(), self.provenance)

    @classmethod
    def _from_native(cls, table: Any, provenance: Optional[dict[str, Any]] = None) -> "TileTable":
        instance = cls.__new__(cls)
        instance._table = table if isinstance(table, dict) else None
        instance._handle = table if instance._table is None else None
        instance._provenance = deepcopy(provenance or {})
        return instance

    @property
    def table(self):
        return self.to_dict()

    @property
    def provenance(self):
        return deepcopy(self._provenance)

    @property
    def tiles(self):
        return deepcopy(self._metadata()["tiles"])

    @property
    def feature_names(self):
        return list(self._metadata()["feature_names"])

    @property
    def slide_status(self):
        return dict(self._metadata()["slide_status"])

    @property
    def slide_patients(self):
        return dict(self._metadata()["slide_patients"])

    @property
    def features(self):
        import numpy as np

        if self._handle is not None:
            buffers = self._handle.arrays()
            if buffers is None:
                return None
            values, missing = buffers
            values[missing] = np.nan
            return values
        data = self._metadata()["features"]
        if data is None:
            return None
        shape = (data["rows"], data["cols"])
        values = np.asarray(data["values"], dtype=float).reshape(shape)
        values[np.asarray(data["missing"], dtype=bool).reshape(shape)] = np.nan
        return values

    def __getitem__(self, key):
        if key == "features":
            return self._feature_dict()
        return deepcopy(self._metadata()[key])

    def __len__(self):
        return len(self._metadata()["tiles"]) if self._handle is None else len(self._handle)


class _NativeObject:
    _operation: str
    _argument: str

    def __init__(self, value):
        from ._native_common import request

        self._payload = request(self._operation, **{self._argument: value})

    def to_dict(self):
        return self._copy_payload()

    def _copy_payload(self):
        return deepcopy(self._payload)

    @classmethod
    def _from_native(cls, payload):
        instance = cls.__new__(cls)
        instance._payload = payload
        return instance


_CANONICAL_VOLUME_TO_DICT = _NativeObject.to_dict


class ImageVolume(_NativeObject):
    """Scalar 2D/3D x-fastest buffer with complete native-unit RAS geometry."""

    _operation, _argument = "validate_image", "image"
    _buffer_name, _dtype = "values", "float64"

    @classmethod
    def _from_array(cls, array, geometry):
        import numpy as np

        from ._native_common import encode_json

        validate = getattr(resolve_backend("rust"), "validate_array_geometry", None)
        if validate is None:
            return cls(
                {
                    "geometry": geometry,
                    cls._buffer_name: np.asarray(array, dtype=cls._dtype).ravel().tolist(),
                }
            )
        header = json.loads(validate(encode_json(geometry), array.shape))
        # Volume construction must detach even an already contiguous input.
        buffer = np.array(array, dtype=cls._dtype, order="C", copy=True).ravel()
        return cls._from_native({"geometry": header, cls._buffer_name: buffer})

    def _copy_payload(self):
        import numpy as np

        buffer = self._payload[self._buffer_name]
        if not isinstance(buffer, np.ndarray):
            return super()._copy_payload()
        values = buffer.tolist()
        if buffer.dtype.kind == "f":
            for index in np.flatnonzero(~np.isfinite(buffer)):
                value = buffer[index]
                values[index] = "NaN" if np.isnan(value) else ("Inf" if value > 0 else "-Inf")
        return {"geometry": self.geometry, self._buffer_name: values}

    @property
    def geometry(self):
        return deepcopy(self._payload["geometry"])

    @property
    def array(self):
        import numpy as np

        geometry = self._payload["geometry"]
        shape = tuple(reversed(geometry["shape"][: geometry["ndim"]]))
        # The public array remains an independently writable value snapshot.
        return np.array(self._payload[self._buffer_name], dtype=self._dtype, copy=True).reshape(
            shape
        )

    @property
    def affine(self):
        import numpy as np

        return np.asarray(self._payload["geometry"]["affine"], dtype=float)


class MaskVolume(ImageVolume):
    _operation, _argument = "validate_mask", "mask"
    _buffer_name, _dtype = "labels", "uint32"


def _standard_volume(value, volume_type):
    """Honor explicit to_dict overrides on instances, classes and subclasses."""
    serializer: Callable[..., Any]
    if type(value) is volume_type:
        serializer = _CANONICAL_VOLUME_TO_DICT
    elif type(value) is (_SharedSampleMask if volume_type is MaskVolume else _SharedSampleVolume):
        serializer = _SHARED_VOLUME_TO_DICT
    else:
        return False
    return "to_dict" not in vars(value) and type(value).to_dict is serializer


def _sample_volume_payload(value, volume_type):
    if _standard_volume(value, volume_type):
        if type(value) is volume_type:
            return value._payload
        # A read-only view pins its Rust owner during the synchronous call.
        return {"geometry": value.geometry, volume_type._buffer_name: value.array.reshape(-1)}
    return value.to_dict() if hasattr(value, "to_dict") else value


def _volume_buffer(value, volume_type):
    """Return a typed x-fastest input, or None for a legacy dictionary/serializer."""
    import numpy as np

    if not _standard_volume(value, volume_type):
        return None
    payload = _sample_volume_payload(value, volume_type)
    key = volume_type._buffer_name
    if not isinstance(payload, dict) or set(payload) != {"geometry", key}:
        return None
    raw = payload[key]
    if not (
        isinstance(raw, np.ndarray)
        and raw.dtype == np.dtype(volume_type._dtype)
        and raw.flags.c_contiguous
        and raw.flags.aligned
    ):
        return None
    return payload["geometry"], raw.reshape(tuple(reversed(payload["geometry"]["shape"])))


class ImageSample(_NativeObject):
    _operation, _argument = "validate_image_sample", "sample"

    @classmethod
    def _from_nifti(cls, metadata, image_path, mask_path, max_header_drift_mm):
        """Load a typed sample with an explicit, audited header-rounding limit."""
        from ._native_common import encode_json

        owner, drift, corrected = resolve_backend("rust").OwnedArraySample.from_nifti(
            encode_json(metadata), str(image_path), str(mask_path), max_header_drift_mm
        )
        sample = cls.__new__(cls)
        sample._owned_arrays = owner
        return sample, drift, corrected

    def __init__(self, metadata, image=None, mask=None):
        canonical_wrappers = _standard_volume(image, ImageVolume) and _standard_volume(
            mask, MaskVolume
        )
        if image is None and mask is None:
            payload = metadata
        else:
            payload = dict(
                metadata=metadata,
                image=_sample_volume_payload(image, ImageVolume),
                mask=_sample_volume_payload(mask, MaskVolume),
            )
        self._owned_arrays = None
        native = resolve_backend("rust")
        # Canonicalize once at construction. The Rust owner detaches both
        # buffers; subsequent extraction borrows the immutable Arc storage.
        if (
            canonical_wrappers
            and hasattr(native, "OwnedArraySample")
            and isinstance(payload, dict)
            and set(payload) == {"metadata", "image", "mask"}
            and set(payload["image"]) == {"geometry", "values"}
            and set(payload["mask"]) == {"geometry", "labels"}
        ):
            mask_payload = payload["mask"]
            import numpy as np

            raw_labels = np.asarray(mask_payload["labels"])
            if (
                raw_labels.dtype.kind not in "ui"
                or np.any(raw_labels < 0)
                or np.any(raw_labels > np.iinfo(np.uint32).max)
            ):
                from ._native_common import request

                self._json_payload = request(self._operation, **{self._argument: payload})
                self._normalize_owned(native, self._json_payload)
                return
            self._normalize_owned(native, payload)
        else:
            from ._native_common import request

            self._json_payload = request(self._operation, **{self._argument: payload})
            if hasattr(native, "OwnedArraySample"):
                self._normalize_owned(native, self._json_payload)

    def _normalize_owned(self, native, payload):
        import numpy as np

        from ._native_common import encode_json

        image_payload, mask_payload = payload["image"], payload["mask"]
        image_shape = tuple(reversed(image_payload["geometry"]["shape"]))
        mask_shape = tuple(reversed(mask_payload["geometry"]["shape"]))
        # Explicit, timed ownership normalization copies. Neither dtype/layout
        # repair nor conversion is hidden outside the construction clock.
        values = np.asarray(image_payload["values"], dtype=np.float64).reshape(image_shape)
        labels = np.asarray(mask_payload["labels"], dtype=np.uint32).reshape(mask_shape)
        header = dict(
            metadata=payload["metadata"],
            image_geometry=image_payload["geometry"],
            mask_geometry=mask_payload["geometry"],
        )
        self._owned_arrays = native.OwnedArraySample(values, labels, encode_json(header))
        self.__dict__.pop("_json_payload", None)

    @property
    def _payload(self):
        # Compatibility for explicit dictionary consumers; normal access and
        # extraction below retain the shared owner instead of materializing it.
        return self.to_dict() if self._owned_arrays is not None else self._json_payload

    def to_dict(self):
        if self._owned_arrays is None:
            return deepcopy(self._json_payload)
        return dict(
            metadata=self.metadata,
            image=json.loads(self._owned_arrays.image_json()),
            mask=json.loads(self._owned_arrays.mask_json()),
        )

    @property
    def metadata(self):
        if self._owned_arrays is not None:
            return json.loads(self._owned_arrays.metadata_json())
        return deepcopy(self._json_payload["metadata"])

    @property
    def image(self):
        if self._owned_arrays is not None:
            return _SharedSampleVolume(self._owned_arrays, is_mask=False)
        return ImageVolume(self._json_payload["image"])

    @property
    def mask(self):
        if self._owned_arrays is not None:
            return _SharedSampleMask(self._owned_arrays, is_mask=True)
        return MaskVolume(self._json_payload["mask"])

    def extract(self, config, *, roi_label=1, intensity_mask=None, families=None, threads=1):
        """Extract a prepared sample; threads selects a bounded local native pool."""
        import numpy as np

        from ._native_common import request

        extra = _volume_buffer(intensity_mask, MaskVolume)
        typed = (
            extra is not None
            and self._owned_arrays is not None
            and hasattr(resolve_backend("rust"), "image_operation_typed")
        )
        if intensity_mask is None or typed:
            intensity = None
        else:
            intensity = (
                intensity_mask.to_dict() if hasattr(intensity_mask, "to_dict") else intensity_mask
            )
        parameters = dict(
            config=config,
            roi_label=roi_label,
            families=families,
            intensity_mask=intensity,
            threads=threads,
        )
        if self._owned_arrays is not None:
            from ._native_common import encode_json

            args = (extra[1], encode_json(extra[0])) if typed else ()
            output = json.loads(self._owned_arrays.extract(encode_json(parameters), *args))
        else:
            output = request(
                "array_features",
                image=self._json_payload["image"],
                morphology_mask=self._json_payload["mask"],
                **parameters,
            )
        names = list(output)
        values = np.asarray([output[name] for name in names], dtype=float)
        missing = ~np.isfinite(values)
        quality = [
            dict(
                code="undefined_feature",
                message=f"{name}: {output[name]}",
                severity="warning",
                sample_id=self.metadata["sample_id"],
            )
            for name, invalid in zip(names, missing)
            if invalid
        ]
        table = dict(
            data=dict(
                rows=1,
                cols=len(names),
                values=np.where(missing, 0.0, values).tolist(),
                missing=missing.tolist(),
            ),
            samples=[self.metadata],
            features=[
                dict(
                    name=name,
                    definition=(
                        f"{config['profile']} explicit Original subset; see features-native.md"
                    ),
                    unit=(
                        name.rsplit("_", 1)[-1]
                        if name.rsplit("_", 1)[-1]
                        in ("mm", "mm2", "mm3", "native", "native2", "native3", "index", "voxels")
                        else None
                    ),
                )
                for name in names
            ],
            effective_parameters=dict(extraction=config, roi_label=roi_label, families=families),
            quality=quality,
        )
        return FeatureTable(table)


class _SharedSampleVolume(ImageVolume):
    """Read-only volume view retaining its native sample's immutable buffers."""

    def __init__(self, owner, *, is_mask):
        self._owner = owner
        self._is_mask = is_mask

    @property
    def _payload(self):
        return self.to_dict()

    def to_dict(self):
        return json.loads(self._owner.mask_json() if self._is_mask else self._owner.image_json())

    @property
    def geometry(self):
        return json.loads(
            self._owner.mask_geometry_json() if self._is_mask else self._owner.image_geometry_json()
        )

    @property
    def array(self):
        array = self._owner.mask_array() if self._is_mask else self._owner.image_array()
        return array if self.geometry["ndim"] == 3 else array[0]

    @property
    def affine(self):
        import numpy as np

        return np.asarray(self.geometry["affine"], dtype=float)


class _SharedSampleMask(_SharedSampleVolume, MaskVolume):
    pass


_SHARED_VOLUME_TO_DICT = _SharedSampleVolume.to_dict


class FeatureTable(_NativeObject):
    _operation, _argument = "validate_feature_table", "table"

    @classmethod
    def read(cls, path, *, manifest=None):
        """Read a native CSV/Parquet feature table and its schema/provenance."""
        from ._native_common import request

        return cls._from_native(
            request(
                "read_feature_table",
                path=str(path),
                manifest=None if manifest is None else str(manifest),
            )
        )

    @property
    def features(self):
        import pandas as pd

        from ._native_common import buffer_array

        frame = pd.DataFrame(
            buffer_array(self._payload["data"]),
            columns=[f["name"] for f in self._payload["features"]],
        )
        frame.insert(0, "ID", [s["sample_id"] for s in self._payload["samples"]])
        return frame

    @property
    def metadata(self):
        import pandas as pd

        return pd.DataFrame(deepcopy(self._payload["samples"]))

    @property
    def definitions(self):
        return deepcopy(self._payload["features"])

    @property
    def input_protocol(self):
        """Derive the same per-column contract used by the native file reader."""
        from ._native_common import request

        manifest = dict(
            format="radiomics.feature-table",
            schema_version=1,
            samples=[],
            quality=[],
            features=self.definitions,
            effective_parameters=self.effective_parameters,
        )
        return request("feature_protocol_from_manifest", manifest=manifest)

    @property
    def effective_parameters(self):
        return deepcopy(self._payload["effective_parameters"])

    def save(self, path, *, overwrite=False, null_value=""):
        from ._native_common import request

        return request(
            "write_feature_table",
            table=self.to_dict(),
            path=str(path),
            overwrite=overwrite,
            null_value=null_value,
        )


class PredictionTable(_NativeObject):
    input_protocol_report: Optional[dict] = None
    _operation, _argument = "validate_prediction_table", "table"

    @property
    def dataframe(self):
        from ._native_common import prediction_frame

        return prediction_frame(self._payload)

    @property
    def prediction_unit(self):
        return self._payload["unit"]

    def aggregate_patients(self):
        """Native equal-sample mean; tiles first average within slide, then equal slides."""
        from ._native_common import request

        return PredictionTable._from_native(
            request("aggregate_patient_predictions", predictions=self.to_dict())
        )


class ModelBundle:
    """Portable typed native `.rad` model; loading never executes serialized code."""

    def __init__(self, value):
        from ._native_common import request

        kind = value.get("manifest", {}).get("training_configuration", {}).get("model_kind")
        if kind not in ("pipeline", "fusion"):
            raise ValueError(
                "Unknown native model type; expected a typed pipeline or fusion .rad container."
            )
        self._kind = kind
        self._payload = request("validate_" + kind, model=value)

    @classmethod
    def load(cls, path):
        from pathlib import Path

        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return deepcopy(self._payload)

    @property
    def manifest(self):
        return deepcopy(self._payload["manifest"])

    @property
    def classes_(self):
        import numpy as np

        return np.asarray(self._payload["manifest"]["classes"])

    def save(self, path, *, overwrite=False):
        from ._native_common import request

        return request(
            "save_" + self._kind, model=self.to_dict(), path=str(path), overwrite=overwrite
        )

    def check_input_protocol(self, protocol=None):
        """Compare named measurement protocols; fusion takes a map keyed by component name."""
        from ._native_common import request

        if self._kind == "fusion":
            protocols = {} if protocol is None else protocol
            return {
                component["name"]: request(
                    "check_input_protocol",
                    manifest=component["model"]["manifest"],
                    protocol=protocols.get(component["name"]),
                )
                for component in self._payload["fitted"]["components"]
            }
        return request("check_input_protocol", manifest=self.manifest, protocol=protocol)

    def export_inference(self, path):
        """Export a supported fitted logistic/fusion package to a new inference-only file."""
        from ._native_common import request

        return request("export_inference", model=self.to_dict(), path=str(path))

    def predict_study(self, study):
        """Predict a canonical StudyData (or named fusion studies) without outcomes."""
        from ._native_common import request

        key = "studies" if self._kind == "fusion" else "study"
        result = PredictionTable(
            request("predict_" + self._kind, model=self.to_dict(), **{key: study})
        )
        protocol = (
            {name: item.get("input_protocol") for name, item in study.items()}
            if self._kind == "fusion"
            else study.get("input_protocol")
        )
        result.input_protocol_report = self.check_input_protocol(protocol)
        return result

    def predict(
        self,
        data,
        *,
        id_col="ID",
        patient_id=None,
        split="group",
        cohort="external",
        input_protocol=None,
    ):
        """Predict an identified DataFrame with no outcome column or refitting."""
        from ._native_common import study

        if self._kind != "pipeline":
            raise ValueError(
                "Fusion loading requires named component studies through predict_study; retain each"
                " component identity."
            )
        if (
            patient_id is None
            and "patient_id" not in data
            and any(
                sample != patient
                for sample, patient in self._payload["fitted"]["training_samples"].items()
            )
        ):
            raise ValueError(
                "This model has distinct sample/patient identities; supply a patient_id column or"
                " explicit patient_id parameter instead of inventing patients from new sample IDs."
            )
        fitted = self._payload["fitted"]["preprocessing"]
        numeric = [state["name"] for state in fitted["numeric"]]
        categorical = [state["name"] for state in fitted["categorical"]]
        converted, _ = study(
            data,
            None,
            numeric + categorical,
            task=self.manifest["task"],
            classes=self.manifest["classes"],
            categorical=categorical,
            split=split,
            id_col=id_col,
            patient_id=patient_id,
            default_cohort=cohort,
            typed=True,
            input_protocol=input_protocol,
        )
        return self.predict_study(converted)

    def predict_proba(self, data, *, input_protocol=None):
        from ._native_common import buffer_array, measurement_protocol, request, tabular

        if self._kind != "pipeline":
            raise ValueError(
                "Fusion probability prediction requires named component studies with identity"
                " metadata."
            )
        fitted = self._payload["fitted"]["preprocessing"]
        numeric = [s["name"] for s in fitted["numeric"]]
        categorical = [s["name"] for s in fitted["categorical"]]
        result = request(
            "predict_matrix",
            model=self.to_dict(),
            features=tabular(data, numeric + categorical, categorical, typed=True),
            input_protocol=input_protocol
            if input_protocol is not None
            else measurement_protocol(data),
        )
        if result["task"] != "classification":
            raise ValueError("This model predicts regression values, not probabilities.")
        return buffer_array(result["probabilities"])


def load_model(path):
    return ModelBundle.load(path)
