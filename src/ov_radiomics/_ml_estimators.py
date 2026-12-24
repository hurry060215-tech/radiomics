"""Model registry and fitted inputs shared by comparison, prediction and explanation."""

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from inspect import signature
from os import PathLike
from typing import Protocol, Union

import numpy as np
import pandas as pd

from ._native_common import (
    buffer_array,
    measurement_protocol,
    model_target,
    numeric_buffer,
    request,
    tabular,
)
from ._native_learning import _model_spec
from ._native_selection import NativeFeatureSelector
from .study import _labels, _numeric, _read

_InputTable = Union[pd.DataFrame, str, PathLike[str]]

# Each entry maps an estimator name to (package, classifier, regressor).
_REGISTRY = {
    "LR": ("sklearn.linear_model", "LogisticRegression", None),
    "Linear": ("sklearn.linear_model", None, "LinearRegression"),
    "Ridge": ("sklearn.linear_model", None, "Ridge"),
    "KNN": ("sklearn.neighbors", "KNeighborsClassifier", "KNeighborsRegressor"),
    "GaussianNB": ("sklearn.naive_bayes", "GaussianNB", None),
    "RandomForest": ("sklearn.ensemble", "RandomForestClassifier", "RandomForestRegressor"),
    "ExtraTrees": ("sklearn.ensemble", "ExtraTreesClassifier", "ExtraTreesRegressor"),
    "SVM": ("sklearn.svm", "SVC", "SVR"),
    "DecisionTree": ("sklearn.tree", "DecisionTreeClassifier", "DecisionTreeRegressor"),
    "MLP": ("sklearn.neural_network", "MLPClassifier", "MLPRegressor"),
    "LDA": ("sklearn.discriminant_analysis", "LinearDiscriminantAnalysis", None),
    "QDA": ("sklearn.discriminant_analysis", "QuadraticDiscriminantAnalysis", None),
    "ElasticNet": ("sklearn.linear_model", "LogisticRegression", "ElasticNet"),
    "AdaBoost": ("sklearn.ensemble", "AdaBoostClassifier", "AdaBoostRegressor"),
    "GradientBoosting": (
        "sklearn.ensemble",
        "GradientBoostingClassifier",
        "GradientBoostingRegressor",
    ),
    "XGBoost": ("xgboost", "XGBClassifier", "XGBRegressor"),
    "LightGBM": ("lightgbm", "LGBMClassifier", "LGBMRegressor"),
    "CatBoost": ("catboost", "CatBoostClassifier", "CatBoostRegressor"),
}
_NATIVE = {"LR", "Linear", "Ridge", "KNN", "GaussianNB", "RandomForest"}
_BOOST = {"XGBoost", "LightGBM", "CatBoost"}


def registry(task):
    if task not in ("binary", "multiclass", "regression"):
        raise ValueError("Choose binary, multiclass or regression.")
    return {
        name: (entry[0], entry[2] if task == "regression" else entry[1])
        for name, entry in _REGISTRY.items()
        if entry[2 if task == "regression" else 1] is not None
    }


def optional(name, extra):
    try:
        return import_module(name)
    except (ImportError, OSError) as error:
        raise ImportError(
            f"Unable to load {name}. Install ov-radiomics[{extra}] and check its dependencies."
        ) from error


def choose_backend(name, backend, class_weight):
    if backend not in ("auto", "rust", "python"):
        raise ValueError("Choose backend='auto', 'rust' or 'python'.")
    if backend == "rust" and (name not in _NATIVE or class_weight is not None):
        raise ValueError(f"{name} with these options needs backend='python'.")
    if backend == "auto":
        return "rust" if name in _NATIVE and class_weight is None else "python"
    return backend


def models(task: str = "binary") -> pd.DataFrame:
    """List available model names and their native and optional implementations."""
    return pd.DataFrame(
        [
            dict(
                name=name,
                native=name in _NATIVE,
                python=f"{module}.{cls}",
                python_available=find_spec(module.partition(".")[0]) is not None,
                extra="boost" if name in _BOOST else "ml",
            )
            for name, (module, cls) in registry(task).items()
        ]
    )


def _estimator(name, task, params, seed):
    module, cls = registry(task)[name]
    factory = getattr(optional(module, "boost" if name in _BOOST else "ml"), cls)
    options = {}
    supports = signature(factory).parameters
    if "random_state" in supports or name in _BOOST:
        options["random_state"] = seed
    if "n_jobs" in supports or name in ("XGBoost", "LightGBM"):
        options["n_jobs"] = 1
    if name == "LR":
        options["max_iter"] = 2000
    elif name == "MLP":
        options.update(hidden_layer_sizes=(32,), max_iter=1000)
    elif name == "Ridge":
        options.update(solver="svd")
    elif name == "LDA":
        options.update(solver="lsqr", shrinkage="auto")
    elif name == "QDA":
        options.update(reg_param=0.1)
    elif name == "SVM" and task != "regression":
        if "probability" in params or params.get("decision_function_shape", "ovr") != "ovr":
            raise ValueError("Classification SVM uses grouped OOF margin calibration.")
    elif name == "ElasticNet":
        options.update(l1_ratio=0.5, max_iter=5000)
        if task != "regression":
            options["solver"] = "saga"
            if "penalty" in supports and supports["penalty"].default != "deprecated":
                options["penalty"] = "elasticnet"
    elif name == "CatBoost":
        options.update(verbose=False, thread_count=1, allow_writing_files=False)
        if not set(params).intersection(
            {"iterations", "n_estimators", "num_boost_round", "num_trees"}
        ):
            options["iterations"] = 100
        if "random_seed" in params:
            options.pop("random_state", None)
    elif name == "LightGBM":
        options.update(verbosity=-1)
    elif name == "XGBoost":
        options.update(n_estimators=100, max_depth=3)
    if "class_weight" in params:
        raise ValueError("Set class_weight on compare() for fold-specific training weights.")
    if name == "CatBoost" and params.get("allow_writing_files"):
        raise ValueError("Use result.save() for explicit model output.")
    estimator = factory(**{**options, **params})
    if task != "regression" and name != "SVM" and not hasattr(estimator, "predict_proba"):
        raise ValueError(f"{name} requires probability prediction for classification.")
    return estimator


def numeric_table(frame, features, categorical):
    """Work on a new frame so a transformation never modifies the caller's data."""
    if not set(features).issubset(frame):
        raise ValueError(f"Missing predictors: {sorted(set(features) - set(frame))}")
    values = {}
    for name in features:
        values[name] = _labels(frame[name]) if name in categorical else _numeric(frame[name])
    return pd.DataFrame(values, index=frame.index)


def _target(y, config):
    classes = list(range(len(config["classes"]))) if config["classes"] else None
    return model_target(y, config["task"], classes=classes)[0]


def fit_transformer(x, y, config):
    selection = config["selection"]
    ranking = selection if selection in ("mrmr", "rfe") else None
    task = config["task"]
    selector = NativeFeatureSelector(
        univariate=None,
        task=task,
        scale=config["scale"],
        variance_threshold=config["variance"],
        corr_threshold=config["correlation"],
        lasso=selection == "lasso",
        sparse_method="l1_logistic" if selection == "lasso" and task == "binary" else None,
        alpha=config["alpha"],
        ranking=ranking,
        top_k=config["top_k"] if ranking else None,
        all_missing="drop",
    )
    preprocessing, filters = selector.configurations()
    target = _target(y, config)
    return request(
        "selector_fit",
        data=tabular(x, categorical=config["categorical"], typed=True),
        target=target,
        preprocessing=preprocessing,
        selection=filters[0],
    )


def design(state, frame, *, fold_audit=None):
    """Use the frozen vocabulary. Only internal CV may supply a fallback audit."""
    prep = state["preprocessing"]
    numeric = [item["name"] for item in prep["numeric"]]
    categories = [item["name"] for item in prep["categorical"]]
    selected = state["selection"]
    x = frame[numeric + categories].copy()
    active = set(selected_sources(state))
    for item in prep["categorical"]:
        name = item["name"]
        novel = x[name].notna() & ~x[name].isin(item["categories"])
        if novel.any() and fold_audit is not None:
            fold_audit.append(
                dict(
                    feature=name,
                    training_levels=len(item["categories"]),
                    reference=item["mode"],
                    novel_in_evaluation=int(novel.sum()),
                    evaluated_rows=len(x),
                    action="training_mode" if name in active else "unused",
                )
            )
        if name not in active:
            # The native transform keeps a full training vocabulary. Omitted
            # design columns must not block an otherwise applicable model.
            x[name] = item["mode"]
            continue
        if novel.any():
            if fold_audit is None:
                raise ValueError(f"Unseen category in {name!r}. Review the declared encoding.")
            # Reuse the mode of this training subset. Never add a held-out level
            # to the learned vocabulary or inspect outcomes to choose a level.
            x.loc[novel, name] = item["mode"]
    inputs = tabular(x, categorical=categories, typed=True)
    if selected is None:
        result = request("preprocess_transform", state=prep, data=inputs)
        names = prep["output_names"]
    else:
        result = request("selector_transform", state=state, data=inputs)
        names = [selected["feature_names"][i] for i in selected["selected"]]
    return pd.DataFrame(buffer_array(result), columns=names, index=x.index)


def selected_sources(state):
    """Map one-hot coefficients back to the exact source column, including '=' in names."""
    prep = state["preprocessing"]
    selection = state["selection"]
    raw = [s["name"] for s in prep["numeric"]]
    for column in prep["categorical"]:
        raw.extend([column["name"]] * len(column["categories"]))
    positions = selection["selected"] if selection is not None else range(len(raw))
    return list(dict.fromkeys(raw[i] for i in positions))


def resample(x, y, seed):
    oversampling = optional("imblearn.over_sampling", "smote")
    count = int(np.bincount(y).min())
    if count < 2:
        raise ValueError("SMOTE needs at least two observations per class within every fit.")
    sampler = oversampling.SMOTE(random_state=seed, k_neighbors=min(5, count - 1))
    return sampler.fit_resample(x, y)


def _output(prediction, task):
    if task == "regression":
        return np.asarray(prediction["values"], dtype=float)
    return buffer_array(prediction["probabilities"])


def _python_output(estimator, design, task):
    matrix = design.to_numpy(dtype=float)
    if task == "regression":
        return np.asarray(estimator.predict(matrix), dtype=float).reshape(-1)
    if not np.array_equal(estimator.classes_, np.arange(len(estimator.classes_))):
        raise ValueError("Unexpected estimator class order.")
    return np.asarray(estimator.predict_proba(matrix), dtype=float)


def validate_output(scores, n, classes):
    expected = (n, len(classes)) if classes else (n,)
    if scores.shape != expected or not np.isfinite(scores).all():
        raise ValueError("Estimator returned invalid prediction dimensions or nonfinite scores.")
    if classes and (
        (scores < 0).any()
        or (scores > 1).any()
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Estimator returned invalid class probabilities.")
    return scores


class _MarginEstimator(Protocol):
    def decision_function(self, X: np.ndarray, /) -> np.ndarray: ...


class _ProbabilityCalibrator(Protocol):
    @property
    def classes_(self) -> np.ndarray: ...

    def predict_proba(self, X: np.ndarray, /) -> np.ndarray: ...


@dataclass
class _CalibratedSVM:
    estimator: _MarginEstimator
    calibrator: _ProbabilityCalibrator

    @property
    def classes_(self) -> np.ndarray:
        return self.calibrator.classes_

    def predict_proba(self, matrix: np.ndarray) -> np.ndarray:
        scores = self.estimator.decision_function(matrix).reshape(len(matrix), -1)
        return self.calibrator.predict_proba(scores)


def _fit_python(name, x, y, config, params, seed):
    model = _estimator(name, config["task"], params, seed)
    kwargs = {}
    if config["class_weight"] == "balanced":
        if "sample_weight" not in signature(model.fit).parameters:
            raise ValueError(f"{name} does not support balanced training weights.")
        counts = np.bincount(y)
        kwargs["sample_weight"] = len(y) / (len(counts) * counts[y])
    return model.fit(x.to_numpy(dtype=float), y, **kwargs)


def _calibrate(model, calibration, config, params, seed):
    """Map patient-disjoint SVM margins to probabilities on unresampled labels."""
    scores, truth = [], []
    for subset, observed in calibration:
        fit = _fit_python("SVM", subset.x, subset.y, config, params, seed)
        margins = fit.decision_function(subset.evaluation.to_numpy(dtype=float))
        scores.append(margins.reshape(len(observed), -1))
        truth.append(observed)
    calibrator = _estimator("LR", config["task"], {}, seed)
    calibrator.fit(np.concatenate(scores), np.concatenate(truth))
    return _CalibratedSVM(model, calibrator)


def train_one(name, backend, x, y, evaluation, config, params, seed, keep, calibration):
    """Fit one estimator on a training-only design, with no hidden backend fallback."""
    task = config["task"]
    if backend == "rust":
        prediction, model = request(
            "fit_predict",
            data=numeric_buffer(x, typed=True),
            evaluation=numeric_buffer(evaluation, typed=True),
            target=_target(y, config),
            spec=_model_spec(name, task, params, seed),
            include_fit=keep,
        )
        output = _output(prediction, task)
    else:
        model = _fit_python(name, x, y, config, params, seed)
        if name == "SVM" and task != "regression":
            model = _calibrate(model, calibration, config, params, seed)
        output = _python_output(model, evaluation, task)
    return validate_output(output, len(evaluation), config["classes"]), model if keep else None


@dataclass
class FittedModel:
    """A frozen numerical transformation and estimator for use on future measurements."""

    name: str
    backend: str
    task: str
    classes: list[str]
    transformer: dict
    estimator: object
    protocol: object

    @property
    def features(self) -> list[str]:
        return selected_sources(self.transformer)

    def check_input_protocol(self, supplied=None):
        return request(
            "compare_protocols", names=self.features, expected=self.protocol, supplied=supplied
        )

    def transform(self, data: _InputTable) -> pd.DataFrame:
        report = self.check_input_protocol(measurement_protocol(data))
        if report["conflicts"]:
            raise ValueError(f"Measurement protocol conflict: {report['conflicts']}")
        frame = _read(data)
        prep = self.transformer["preprocessing"]
        numeric = [s["name"] for s in prep["numeric"]]
        categories = [s["name"] for s in prep["categorical"]]
        values = numeric_table(frame, self.features, categories)
        # The stored transformer still has the full fitted vocabulary. Dropped
        # inputs are immaterial to the selected design, even if omitted by a site.
        values = values.reindex(columns=numeric + categories)
        return design(self.transformer, values)

    def _apply(self, x: pd.DataFrame) -> np.ndarray:
        if self.backend == "rust":
            prediction = request(
                "predict_fitted", model=self.estimator, data=numeric_buffer(x, typed=True)
            )
            output = _output(prediction, self.task)
        else:
            output = _python_output(self.estimator, x, self.task)
        return validate_output(output, len(x), self.classes)

    def predict_proba(self, data: _InputTable) -> np.ndarray:
        """Per-observation probabilities, in the saved class order."""
        if self.task == "regression":
            raise ValueError("Regression returns continuous predictions.")
        return self._apply(self.transform(data))

    def predict(self, data: _InputTable) -> np.ndarray:
        """Per-observation predictions preserving input row order."""
        return self._apply(self.transform(data))
