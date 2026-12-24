"""Cohort views and local, portable storage. No optional import at package load."""

import hashlib
import json
from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

_FORMAT = "ov-radiomics.cohort.v1"
_H5 = "ov-radiomics.anndata.v1"


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def table_record(frame):
    """Keep string identifiers and float precision, including when a column is all empty."""
    if not frame.columns.is_unique or not all(isinstance(k, str) for k in frame):
        raise ValueError("Use unique string column names.")
    return {
        "columns": list(frame),
        "values": frame.astype(object).where(pd.notna(frame), None).values.tolist(),
        "dtypes": [str(v) for v in frame.dtypes],
        "object_nan": {
            key: [
                int(i)
                for i, v in enumerate(frame[key])
                if isinstance(v, (float, np.floating)) and np.isnan(v)
            ]
            for key, dtype in frame.dtypes.items()
            if pd.api.types.is_object_dtype(dtype)
        },
    }


def table_from(record):
    frame = pd.DataFrame(record["values"], columns=record["columns"], dtype=object)
    for col, dtype in zip(frame, record.get("dtypes", ())):
        if dtype == "str":
            frame[col] = pd.Series(
                frame[col].tolist(),
                index=frame.index,
                dtype="str" if int(pd.__version__.split(".")[0]) >= 3 else "string",
            )
        elif dtype in {
            "bool",
            "boolean",
            "float32",
            "float64",
            "int64",
            "int32",
            "Int64",
            "Int32",
            "category",
            "string",
            "object",
        }:
            frame[col] = frame[col].astype(dtype)
    for column, positions in record.get("object_nan", {}).items():
        if positions:
            frame.loc[positions, column] = np.nan
    return frame


def _numeric(matrix):
    if hasattr(matrix, "toarray") or hasattr(matrix, "file"):
        raise ValueError("Use an in-memory dense matrix for a radiomics view.")
    arr = np.asarray(matrix)
    if np.iscomplexobj(arr) or arr.ndim != 2:
        raise ValueError("A two-dimensional real matrix is required.")
    arr = arr.astype(float, copy=True)
    if np.isinf(arr).any():
        raise ValueError("Infinite values cannot be stored in a cohort view.")
    return arr


def _aligned(obj, table, layer):
    if isinstance(table, pd.DataFrame):
        ids = obj.obs.index
        if not table.index.is_unique or set(table.index) != set(ids) or not table.columns.is_unique:
            raise ValueError("Each sample must be present once in this keyed matrix.")
        table = table.loc[ids]
        if layer:
            if set(table) != set(obj.features):
                raise ValueError("Layers require the original feature names.")
            table = table[list(obj.features)]
    arr = _numeric(table)
    if (
        len(arr) != len(obj._data)
        or not arr.shape[1]
        or (layer and arr.shape[1] != len(obj.features))
    ):
        raise ValueError("Matrix dimensions do not agree with this cohort.")
    return arr


def _safe_name(name):
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in (".", "..")
        or any(c in name for c in ("/", "\\", "\x00"))
    ):
        raise ValueError("Use a nonempty matrix name without path separators.")


def _fingerprints(folder, exclude):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Links cannot be included in a research archive.")
        if path.is_file() and path != folder / exclude:
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
            files[path.relative_to(folder).as_posix()] = digest.hexdigest()
    return files


def verify(folder, manifest, expected=None):
    root = Path(folder).resolve()
    file = root / manifest
    if file.is_symlink() or not file.is_file():
        raise ValueError("Missing research manifest.")
    raw = file.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("The independent manifest digest does not match.")
    meta = json.loads(raw)
    if meta.get("files") != _fingerprints(root, manifest):
        raise ValueError("Research directory has missing, additional or changed files.")
    return meta


class CohortViews(ABC):
    """Storage backed by the original sample-keyed study table."""

    features: tuple[str, ...]
    sample: str
    patient: str
    _data: pd.DataFrame

    @abstractmethod
    def __init__(self, data, *, features, patient="patient_id", sample=None):
        """Validate the roles and populate the underlying sample table."""

    @property
    def input_protocol(self) -> Optional[dict[str, Any]]:
        """Return the full detached per-feature contract, or None for undeclared inputs."""
        from ._native_common import measurement_protocol

        return deepcopy(measurement_protocol(self._data))

    def _init_views(self):
        self._layers = {}
        self._obsm = {}
        self._history = []
        self._models = {}
        self._record("input", {"n_features": len(self.features)})

    def _record(self, operation, params):
        from . import __version__

        self._history.append(
            dict(
                name=operation, version=__version__, n_obs=len(self._data), params=deepcopy(params)
            )
        )

    def _remember(self, name, fit, parameters):
        key = name
        count = 1
        while key in self._models:
            count += 1
            key = f"{name}-{count}"
        self._models[key] = fit
        # Record analysis controls only. Never copy a patient table, model or path here.
        params: dict[str, Any] = {
            k: v
            for k, v in parameters.items()
            if isinstance(v, (int, str, float, bool))
            and k
            in {
                "seed",
                "cv",
                "folds",
                "inner_cv",
                "repeats",
                "task",
                "method",
                "selection",
                "top_k",
                "endpoint",
                "unit",
                "threshold",
                "scale",
                "random_state",
                "backend",
            }
        }
        params["result"] = key
        if isinstance(parameters.get("models"), (tuple, list)):
            params["models"] = [m for m in parameters["models"] if isinstance(m, str)]
        self._record(name, params)
        return fit

    @property
    def X(self) -> np.ndarray:
        """Detached sample-by-predictor matrix in the declared order."""
        return self._data[list(self.features)].to_numpy(copy=True)

    @property
    def obs(self) -> pd.DataFrame:
        """Sample-indexed metadata. Patient identifiers may repeat across lesions."""
        return (
            self._data.drop(columns=list(self.features)).set_index(self.sample, drop=False).copy()
        )

    @property
    def var(self) -> pd.DataFrame:
        """Per-feature units, region, measurement settings and protocol definitions."""
        protocol = (self.input_protocol or {}).get("features", {})
        rows = []
        for name in self.features:
            term = protocol.get(name, {})
            parts = name.split("::")[-1].rsplit("_", 2)
            family = (
                parts[-2]
                if len(parts) == 3
                and parts[-2]
                in {"firstorder", "shape", "shape2D", "glcm", "glrlm", "glszm", "gldm", "ngtdm"}
                else ""
            )
            rows.append(
                dict(
                    feature=name,
                    family=family,
                    filter=parts[0] if family else "",
                    unit=term.get("unit") or "",
                    roi_json=_json(term.get("roi")),
                    discretization_json=_json(term.get("discretization")),
                    protocol_json=_json(term if name in protocol else None),
                )
            )
        return pd.DataFrame(rows).set_index("feature")

    @property
    def uns(self) -> dict[str, Any]:
        """Detached cohort identity, computational history and measurement protocol."""
        return {
            "sample": self.sample,
            "patient": self.patient,
            "protocol": self.input_protocol,
            "synthetic": self._data.attrs.get("ov_radiomics_synthetic") is True,
            "history": self.history,
            "model_keys": list(self._models),
        }

    @property
    def history(self) -> list[dict[str, Any]]:
        return deepcopy(self._history)

    @property
    def models(self) -> dict[str, Any]:
        """Named fitted analyses. Each value exposes predict or the stored model API."""
        return dict(self._models)

    @property
    def layers(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._layers.items()}

    @property
    def obsm(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._obsm.items()}

    def add_layer(self, name, table):
        """Attach a numeric feature layer. Keyed DataFrames are aligned by both axes."""
        _safe_name(name)
        if name in self._layers:
            raise ValueError("Layer already exists.")
        self._layers[name] = _aligned(self, table, True)
        self._record("layer", {"key": name})
        return self

    def add_embedding(self, name, table):
        """Attach sample-aligned coordinates without adding them as predictors."""
        _safe_name(name)
        if name in self._obsm:
            raise ValueError("Embedding already exists.")
        self._obsm[name] = _aligned(self, table, False)
        self._record("embedding", {"key": name})
        return self

    def to_anndata(self):
        """Return a dense, numeric AnnData measurement view, without fitted models."""
        try:
            from anndata import AnnData
        except ImportError as exc:
            raise ImportError("Install anndata for a radiomics H5AD view.") from exc
        values = self._data[list(self.features)].to_numpy(dtype=float, na_value=np.nan)
        data = AnnData(
            X=_numeric(values), obs=self.obs, var=self.var, layers=self.layers, obsm=self.obsm
        )
        data.uns["radiomics"] = {
            "schema": _H5,
            "sample": self.sample,
            "patient": self.patient,
            "protocol_json": _json(self.input_protocol),
            "history_json": _json(self.history),
            "synthetic": self.uns["synthetic"],
            "model_keys_json": _json(list(self.models)),
        }
        # OV reads a dict of entries sorted by key. Avoid fabricated runnable
        # calls for operations that took images, not an AnnData argument.
        data.uns["_ov_provenance"] = {
            f"{i:06d}": dict(
                name="radiomics_" + h["name"],
                function="",
                backend="ov-radiomics",
                version=h["version"],
                params={"settings": _json(h["params"])},
                n_obs_after=h["n_obs"],
                viz="[]",
            )
            for i, h in enumerate(self._history)
        }
        return data

    @classmethod
    def from_anndata(cls, adata, *, sample=None, patient=None):
        """Restore a numeric imaging cohort, including named layers and embeddings.

        External AnnData without radiomics metadata needs an explicit patient
        column. The separate interop.from_anndata entry handles pathology tiles.
        """
        if getattr(adata, "isbacked", False):
            raise ValueError("Materialize the radiomics view in memory first.")
        meta = adata.uns.get("radiomics", {})
        if meta.get("schema") not in (None, _H5):
            raise ValueError("Unknown AnnData radiomics schema.")
        for key, requested in (("patient", patient), ("sample", sample)):
            if requested and meta.get(key) and requested != meta[key]:
                raise ValueError("The requested identifier conflicts with the stored role.")
        patient = patient or meta.get("patient")
        sample = sample or meta.get("sample") or "sample_id"
        obs = adata.obs.copy()
        identifiers = obs.index.astype(str)
        features = list(adata.var_names)
        if (
            not patient
            or not identifiers.is_unique
            or not features
            or len(features) != len(set(features))
            or set(features).intersection({*obs.columns, sample, patient})
        ):
            raise ValueError("Supply distinct feature and observation names and a patient role.")
        if sample in obs and not np.array_equal(obs[sample].astype(str).to_numpy(), identifiers):
            raise ValueError("Sample column differs from observation identifiers.")
        obs[sample] = identifiers
        if patient not in obs:
            raise ValueError("The patient identity column is missing.")
        frame = pd.concat(
            [obs.reset_index(drop=True), pd.DataFrame(_numeric(adata.X), columns=features)], axis=1
        )
        protocol = json.loads(meta.get("protocol_json", "null"))
        if protocol is not None:
            terms = protocol["features"]
            if "protocol_json" in adata.var:
                for key, value in zip(features, adata.var["protocol_json"]):
                    if json.loads(value) != terms.get(key):
                        raise ValueError(
                            "Feature protocol differs from the stored column metadata."
                        )
            protocol["features"] = {k: terms[k] for k in features if k in terms}
            frame.attrs["ov_radiomics_protocol_json"] = _json(protocol)
        frame.attrs["ov_radiomics_synthetic"] = bool(meta.get("synthetic", False))
        obj = cls(frame, features=features, sample=sample, patient=patient)
        for key, block in adata.layers.items():
            obj.add_layer(key, block)
        for key, block in adata.obsm.items():
            obj.add_embedding(key, block)
        if "history_json" in meta:
            obj._history = json.loads(meta["history_json"])
        obj._record("from_anndata", {"n_features": len(features)})
        return obj

    def save(self, output):
        """Save a new local study directory with measurements, fitted analyses and checksums."""
        from ._cohort_store import save_cohort

        return save_cohort(self, output)
