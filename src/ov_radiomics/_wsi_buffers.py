"""Canonical tile dictionary import and typed feature-table views."""

import json
from typing import Any

import numpy as np


def validate_table(native, table):
    """Keep malformed payloads on the strict serde path, without coercing flags."""
    payload = table.get("features") if isinstance(table, dict) else None
    if isinstance(payload, dict) and set(payload) == {"rows", "cols", "values", "missing"}:
        shape = payload["rows"], payload["cols"]
        raw, flags = payload["values"], payload["missing"]
        if (
            all(type(n) is int and 0 <= n <= np.iinfo(np.intp).max for n in shape)
            and isinstance(raw, (list, tuple))
            and isinstance(flags, (list, tuple))
            and len(raw) == len(flags) == shape[0] * shape[1]
            and all(type(v) in (int, float) for v in raw)
            and all(type(v) is bool for v in flags)
        ):
            return native.validate_tile_table_typed(
                json.dumps(dict(table, features=None), allow_nan=False),
                np.asarray(raw, dtype=np.float64).reshape(shape),
                np.asarray(flags, dtype=bool).reshape(shape),
            )
    return native.validate_tile_table_typed(json.dumps(table, allow_nan=False))


def table_handle(table: Any) -> Any:
    from ._types import TileTable

    if isinstance(table, TileTable):
        if table._handle is not None:
            return table._handle
        table = table.to_dict()
    elif not isinstance(table, dict):
        raise TypeError("tiles must be a TileTable or its canonical native dictionary.")
    return TileTable(table)._handle


def raster_input(values):
    """Validate a decoded image and normalize storage without converting bit depths."""
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[2] == 3 and values.dtype == np.uint8:
        kind = "Rgb8"
    elif values.ndim == 2 and values.dtype in (np.dtype("uint8"), np.dtype("uint16")):
        kind = "Gray8" if values.dtype == np.uint8 else "Gray16"
    else:
        raise ValueError(
            "Decoded pathology input must be RGB8 or 2D Gray8/Gray16; no implicit color or"
            " bit-depth conversion."
        )
    key = "gray16" if kind == "Gray16" else "image"
    return kind, {key: np.require(values, requirements=["C", "A"])}


def raster_record(value):
    """Decode an explicitly supplied legacy dictionary only if it is canonical."""
    if not isinstance(value, dict) or set(value) != {"width", "height", "pixels"}:
        return None
    pixels = value["pixels"]
    width, height = value["width"], value["height"]
    if (
        not isinstance(pixels, dict)
        or len(pixels) != 1
        or any(type(v) is not int or v <= 0 for v in (width, height))
    ):
        return None
    kind, data = next(iter(pixels.items()))
    if kind not in ("Gray8", "Gray16", "Rgb8") or not isinstance(data, (tuple, list)):
        return None
    shape = (height, width, 3) if kind == "Rgb8" else (height, width)
    dtype = np.uint16 if kind == "Gray16" else np.uint8
    limit = int(np.iinfo(dtype).max)
    if len(data) != width * height * (3 if kind == "Rgb8" else 1) or any(
        type(v) is not int or not 0 <= v <= limit for v in data
    ):
        return None
    return raster_input(np.asarray(data, dtype=dtype).reshape(shape))[1]


def score_buffer(scores):
    """A vector of real scores, with no implicit string or Boolean conversion."""
    if not isinstance(scores, np.ndarray):
        scores = list(scores)
        if any(isinstance(v, (bool, np.bool_)) for v in scores):
            raise ValueError("Tile scores must be a real numeric vector.")
    values = np.asarray(scores)
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError("Tile scores must be a real numeric vector.")
    return np.require(values, dtype=np.float64, requirements=["C", "A"]).reshape(-1, 1)


def prediction_buffer(payload):
    """Move all class probabilities or regression values, retaining row identities."""
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        return payload, None
    regression = payload.get("task") == "regression"
    rows, matrix = [], []
    for row in payload["rows"]:
        if not isinstance(row, dict):
            return payload, None
        if regression:
            if not isinstance(row.get("probabilities"), list) or row["probabilities"]:
                return payload, None
            values = [row.get("value")]
        else:
            probabilities = row.get("probabilities")
            if not isinstance(probabilities, list) or row.get("value") is not None:
                return payload, None
            values = probabilities
        if any(type(v) not in (int, float) for v in values):
            # Malformed custom input must still hit strict native validation.
            return payload, None
        rows.append(dict(row, probabilities=[], value=None))
        matrix.append(values)
    if not matrix or any(len(v) != len(matrix[0]) for v in matrix):
        return payload, None
    return dict(payload, rows=rows), np.asarray(matrix, dtype=np.float64, order="C")


def restore_summary(rows, names, arrays):
    """Materialize legacy per-feature dictionaries only for explicit report access."""
    values, missing, counts, weights = arrays
    for row, numeric, flags, observations, sums in zip(rows, values, missing, counts, weights):
        row["features"] = {
            key: None if flag else value
            for key, value, flag in zip(names, numeric.tolist(), flags.tolist())
        }
        row["observed"] = {
            key: {"count": n, "weight_sum": total}
            for key, n, total in zip(names, observations.tolist(), sums.tolist())
        }
