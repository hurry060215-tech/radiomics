"""Separate rectangular numeric buffers from small, versioned request headers."""

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from .errors import InvalidInputError

_TABLE_OPS = frozenset(
    {
        "preprocess_fit",
        "preprocess_transform",
        "selector_fit",
        "selector_transform",
        "baseline",
        "clinical_logistic",
    }
)
_ARRAY_OPS = frozenset(
    {"predict_fitted", "lasso_path", "rank_features", "habitat_fit", "habitat_predict", "icc"}
)
_COMBAT_OPS = frozenset({"combat_fit", "combat_transform", "combat_extend"})
_Input = tuple[str, NDArray[np.float64], NDArray[np.bool_]]


def _paths(operation: str, request: dict[str, Any]) -> list[tuple[str, ...]]:
    if operation in _ARRAY_OPS:
        return [("data",)]
    if operation in _TABLE_OPS:
        return [("data", "numeric")]
    if operation in _COMBAT_OPS:
        return [("data",), ("design",)]
    if operation == "fit_predict":
        return [("data",), ("evaluation",)]
    if operation in ("train", "predict_pipeline"):
        return [("study", "features", "numeric")]
    if operation == "predict_matrix":
        return [("features", "numeric")]
    if operation in ("predict_inference", "predict_fusion"):
        studies = request.get("studies")
        if isinstance(studies, dict) and all(isinstance(key, str) for key in studies):
            return [("studies", key, "features", "numeric") for key in studies]
    return []


def _input(name: str, data: Any) -> Optional[_Input]:
    """Support canonical list input without accepting strings, booleans or ragged rows."""
    if not isinstance(data, dict) or set(data) != {"rows", "cols", "values", "missing"}:
        return None
    rows, cols = data["rows"], data["cols"]
    if any(type(n) is not int or n < 0 or n > np.iinfo(np.intp).max for n in (rows, cols)):
        return None
    raw, flags = data["values"], data["missing"]
    if isinstance(raw, np.ndarray) and isinstance(flags, np.ndarray):
        if raw.dtype != np.float64 or flags.dtype != np.bool_:
            raise TypeError("Typed matrices require float64 data and Boolean missing flags.")
    elif isinstance(raw, (list, tuple)) and isinstance(flags, (list, tuple)):
        # Preserve strict native decoding of invalid external dictionaries.
        if not all(type(v) in (float, int) for v in raw) or not all(type(v) is bool for v in flags):
            return None
        raw, flags = np.asarray(raw, dtype=np.float64), np.asarray(flags, dtype=bool)
    else:
        return None
    if raw.ndim != 1 or flags.ndim != 1 or raw.size != flags.size or raw.size != rows * cols:
        raise InvalidInputError("Numeric buffer dimensions and missing flags disagree.")
    return (
        name,
        np.require(raw, requirements=["C", "A"]).reshape(rows, cols),
        np.require(flags, requirements=["C", "A"]).reshape(rows, cols),
    )


def split_matrices(
    operation: str, request: dict[str, Any]
) -> Optional[tuple[dict[str, Any], list[_Input]]]:
    """Copy only dictionaries containing arrays. Never mutate a caller's audit data."""
    paths = _paths(operation, request)
    if not paths:
        return None
    header = request.copy()
    buffers = []
    for path in paths:
        parent = header
        for key in path[:-1]:
            child = parent.get(key)
            if not isinstance(child, dict):
                return None
            # Multiple studies share a parent. Re-copying their small name
            # directory also preserves all replacements made so far.
            parent[key] = child.copy()
            parent = parent[key]
        name = path[1] if path[0] == "studies" else path[0]
        value = parent.get(path[-1])
        if not isinstance(value, dict):
            return None
        pair = _input(name, value)
        if pair is None:
            return None
        buffers.append(pair)
        parent[path[-1]] = dict(value, values=[], missing=[])
    return header, buffers
