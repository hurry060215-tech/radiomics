"""Public training routes; reference estimators are loaded only on request."""

from importlib import import_module

from ._backend import resolve_backend


def _implementation(backend):
    if backend == "python":
        try:
            return import_module("._reference_modeling", __package__)
        except ModuleNotFoundError as exc:
            raise ImportError("Install ov-radiomics[reference] for Python modeling.") from exc
    # auto selects verified native capabilities, without an estimator fallback.
    resolve_backend("rust" if backend == "auto" else backend)
    return import_module("._native_learning", __package__)


def _training_roles(data, target, features, split, id_col, patient_id, classes):
    """Apply the same role checks before either engine reads outcomes or fits a fold."""
    if not data.columns.is_unique or isinstance(features, str) or isinstance(classes, str):
        raise ValueError("Use distinct columns, a feature sequence and ordered class names.")
    features = list(features)
    identifiers = {
        id_col,
        patient_id,
        "patient_id",
        "slide_id",
        "tile_id",
        "lesion_id",
    }
    if (
        target in identifiers
        or split in identifiers
        or target == split
        or target not in data
        or split not in data
    ):
        raise ValueError("Supply distinct outcome, identifier and cohort columns.")
    if (
        not features
        or len(set(features)) != len(features)
        or set(features) & (identifiers | {target, split})
        or not set(features).issubset(data.columns)
    ):
        raise ValueError("Select unique features that exclude IDs, cohorts and outcomes.")
    return features


def train_models(*args, backend="rust", **kwargs):
    """Fit an identified patient-grouped pipeline with the native core.

    Native fitting supports binary, multiclass and regression tasks with
    typed .rad models. Pass backend="python" for the optional independent-row
    sklearn workflow with its own predictor and persistence contracts.
    """
    return _implementation(backend).train_models(*args, **kwargs)


def evaluate(predictions, *args, backend=None, **kwargs):
    from ._native_learning import NativeFusionResult, NativeTrainingResult
    from ._types import PredictionTable

    native = isinstance(predictions, (NativeTrainingResult, NativeFusionResult, PredictionTable))
    backend = ("rust" if native else "python") if backend is None else backend
    if native:
        if backend == "python":
            raise ValueError(
                "Native results are evaluated by the native core; use a reference prediction table"
                " for the Python reference."
            )
        return _implementation(backend).evaluate(predictions, *args, **kwargs)
    if backend in ("rust", "auto"):
        raise TypeError(
            "Native evaluation requires an identified PredictionTable or native TrainingResult, not"
            " an unverified score frame."
        )
    return _implementation("python").evaluate(predictions, *args, backend=backend, **kwargs)


def fusion_data(results, *args, backend=None, **kwargs):
    from ._native_learning import NativeTrainingResult

    native = bool(results) and all(isinstance(r, NativeTrainingResult) for r in results.values())
    if (
        bool(results)
        and not native
        and any(isinstance(r, NativeTrainingResult) for r in results.values())
    ):
        raise TypeError("Fusion cannot mix native and external/reference training results.")
    chosen = ("rust" if native else "python") if backend is None else backend
    if native and chosen == "python" or not native and chosen in ("auto", "rust"):
        raise TypeError(
            "Fusion backend and typed results differ; mixed/unverified tables cannot become native"
            " provenance."
        )
    return _implementation(chosen).fusion_data(results, *args, **kwargs)


def fit_fusion(inputs, *args, backend=None, **kwargs):
    from ._native_learning import NativeFusionData, NativeTrainingResult

    native = (
        isinstance(inputs, NativeFusionData)
        or isinstance(inputs, dict)
        and bool(inputs)
        and all(isinstance(r, NativeTrainingResult) for r in inputs.values())
    )
    if (
        isinstance(inputs, dict)
        and not native
        and any(isinstance(r, NativeTrainingResult) for r in inputs.values())
    ):
        raise TypeError("Fusion cannot mix native and external/reference training results.")
    chosen = ("rust" if native else "python") if backend is None else backend
    if native and chosen == "python" or not native and chosen in ("auto", "rust"):
        raise TypeError(
            "Fusion backend and typed results differ; mixed/unverified tables cannot become native"
            " provenance."
        )
    return _implementation(chosen).fit_fusion(inputs, *args, **kwargs)


def split_data(*args, backend=None, **kwargs):
    """Legacy random holdout. Specify backend="python" for this optional helper."""
    backend = _python_helper(backend, "split_data")
    if backend != "python":
        raise ValueError(
            "Use SplitPlan.from_data with explicit patient-level cohorts for native training."
        )
    return _implementation(backend).split_data(*args, **kwargs)


def _python_helper(backend, name):
    if backend is None:
        import warnings

        warnings.warn(
            f"{name} is a Python-only helper. Omitting backend='python' is deprecated.",
            FutureWarning,
            stacklevel=3,
        )
        return "python"
    return backend


def make_classifier(*args, backend=None, **kwargs):
    """Optional external estimator. Native model specs go to train_models."""
    backend = _python_helper(backend, "make_classifier")
    if backend != "python":
        raise ValueError(
            "Native models use train_models(model_params=...) and typed ModelBundle states."
        )
    return _implementation(backend).make_classifier(*args, **kwargs)


def __getattr__(name):
    # Preserve old imports and joblib paths without eager reference dependencies.
    if name in ("TrainingResult", "FusionResult"):
        return getattr(_implementation("python"), name)
    raise AttributeError(name)
