"""Selector construction with lazy, explicit reference dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from ._native_selection import _Matrix, _Vector


def rank_features(
    X: _Matrix,
    y: _Vector,
    *,
    method: str = "mrmr",
    top_k: int = 8,
    task: str = "binary",
    positive_label: object = 1,
) -> pd.DataFrame:
    """Rank complete, preprocessed training columns by mRMR or recursive elimination.

    Use a native FeatureSelector inside train_models to fit ranking separately
    within each patient fold. This direct call uses exactly the supplied rows.
    """
    import pandas as pd

    from ._native_common import model_target, numeric_buffer, request

    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    if isinstance(y, pd.Series) and not frame.index.equals(y.index):
        raise ValueError("Feature and target indices must have identical labels and order.")
    if not frame.columns.is_unique:
        raise ValueError("Feature names must be unique.")
    if method not in ("mrmr", "rfe") or type(top_k) is not int or top_k < 1:
        raise ValueError("Choose mrmr or rfe with a positive integer top_k.")
    target, _ = model_target(y, task, positive_label=positive_label)
    rows = request(
        "rank_features",
        data=numeric_buffer(frame, typed=True),
        target=target,
        config=dict(method=method, top_k=top_k),
    )
    result = pd.DataFrame(rows)
    result.insert(0, "feature", frame.columns[result.feature_index].tolist())
    return result


def _resolve_positive(positive_label: object, selector: object) -> object:
    """Ensure that a selector and its enclosing pipeline agree on the positive class."""
    from ._native_common import string_value

    chosen = getattr(selector, "positive_label", None)
    if chosen is None:
        return positive_label
    if positive_label is not None and string_value(chosen) != string_value(positive_label):
        raise ValueError("Selector and model positive_label must agree.")
    return chosen


class FeatureSelector:
    """Build a train-fitted selector for the declared backend and task.

    Rust is the default. It learns median imputation within each training fold.
    A fixed alpha is available for direct fitting on development rows. Use
    backend='python' for the optional independent-row LassoCV implementation.
    Pass positive_label for nonstandard binary outcomes on either backend.
    """

    def __new__(cls, *args, backend="rust", **kwargs):
        if backend == "python":
            try:
                from ._reference_selection import FeatureSelector as ReferenceSelector
            except ModuleNotFoundError as exc:
                raise ImportError("Install ov-radiomics[reference] for Python selection.") from exc

            return ReferenceSelector(*args, **kwargs)
        if backend not in ("auto", "rust"):
            raise ValueError("backend must be python, rust, or auto.")
        from ._native_selection import NativeFeatureSelector

        kwargs["backend"] = backend
        return NativeFeatureSelector(*args, **kwargs)


def __getattr__(name):
    if name == "_Filter":
        from ._reference_selection import _Filter

        return _Filter
    raise AttributeError(name)
