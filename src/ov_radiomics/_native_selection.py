"""Native selector configuration and thin fit/transform views."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._native_common import buffer_array, model_target, numeric_buffer, request, tabular
from .split import training_folds

_Matrix = Union[pd.DataFrame, np.ndarray, Sequence[Sequence[float]]]
_Vector = Union[pd.Series, np.ndarray, Sequence[object]]


class NativeFeatureSelector:
    """Train-fitted native screening; alpha grids are tuned with whole pipelines.

    A fixed alpha can be fitted directly. Pass an explicit ``alphas`` grid to
    ``train_models`` for patient-grouped joint pipeline selection. Standalone
    legacy LassoCV remains available with the explicit Python backend.
    """

    def __init__(
        self,
        scale: Optional[str] = "standard",
        missing: str = "median",
        univariate: Optional[str] = "auto",
        p_threshold: float = 0.05,
        p_adjust: Optional[str] = None,
        corr_method: str = "pearson",
        corr_threshold: Optional[float] = 0.9,
        lasso: bool = True,
        alpha: Union[float, Literal["cv"]] = 0.01,
        cv: int = 5,
        coef_threshold: float = 1e-6,
        random_state: int = 0,
        alphas: Optional[Sequence[float]] = None,
        task: str = "binary",
        sparse_method: Optional[str] = None,
        variance_threshold: float = 0.0,
        all_missing: str = "error",
        backend: str = "rust",
        ranking: Optional[str] = None,
        top_k: Optional[int] = None,
        positive_label: object = None,
    ) -> None:
        self.scale = scale
        self.missing = missing
        self.univariate = univariate
        self.p_threshold = p_threshold
        self.p_adjust = p_adjust
        self.corr_method = corr_method
        self.corr_threshold = corr_threshold
        self.lasso = lasso
        self.alpha = alpha
        self.cv = cv
        self.coef_threshold = coef_threshold
        self.random_state = random_state
        self.alphas = alphas
        self.task = task
        self.sparse_method = sparse_method
        self.variance_threshold = variance_threshold
        self.all_missing = all_missing
        self.backend = backend
        self.ranking = ranking
        self.top_k = top_k
        self.positive_label = positive_label

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        names = (
            "scale",
            "missing",
            "univariate",
            "p_threshold",
            "p_adjust",
            "corr_method",
            "corr_threshold",
            "lasso",
            "alpha",
            "cv",
            "coef_threshold",
            "random_state",
            "alphas",
            "task",
            "sparse_method",
            "variance_threshold",
            "all_missing",
            "backend",
            "ranking",
            "top_k",
            "positive_label",
        )
        return {name: getattr(self, name) for name in names}

    def set_params(self, **params: Any) -> NativeFeatureSelector:
        for key, value in params.items():
            if key not in self.get_params():
                raise ValueError("Unknown selector parameter: " + key)
            setattr(self, key, value)
        return self

    def configurations(
        self, task: Optional[str] = None
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        task = task or self.task
        if task not in ("binary", "multiclass", "regression") or self.task not in (
            "binary",
            "multiclass",
            "regression",
        ):
            raise ValueError("task must be binary, multiclass, or regression.")
        if self.backend not in ("rust", "auto") or self.missing != "median":
            raise ValueError(
                "Native selection uses median imputation; all_missing=drop explicitly deletes"
                " wholly missing columns. Use backend=python for legacy missing=drop semantics."
            )
        if self.corr_method != "pearson" or self.p_adjust not in (None, "fdr_bh", "bh"):
            raise ValueError(
                "Native correlation is Pearson and optional adjustment is BH; choose an explicit"
                " external backend for other methods."
            )
        method = {None: "none", "mannwhitney": "mann_whitney", "kruskal": "kruskal_wallis"}.get(
            self.univariate, self.univariate
        )
        preprocessing = dict(scaling=self.scale or "none", all_missing=self.all_missing)
        sparse = self.sparse_method
        if sparse is None and self.lasso:
            sparse = {
                "binary": "binary_l1_logistic",
                "multiclass": "ovr_l1_logistic",
                "regression": "squared_lasso",
            }[task]
        if self.ranking is not None or self.top_k is not None:
            if sparse is not None:
                raise ValueError("Use lasso=False when ranking by mRMR or RFE.")
            if self.ranking not in ("mrmr", "rfe") or type(self.top_k) is not int or self.top_k < 1:
                raise ValueError("Choose ranking='mrmr' or 'rfe' with a positive integer top_k.")
        if sparse is not None:
            sparse = {"lasso": "squared_lasso", "l1_logistic": "binary_l1_logistic"}.get(
                sparse, sparse
            )
        if task == "multiclass" and sparse == "squared_lasso":
            raise ValueError(
                "Multiclass labels cannot be treated as a continuous squared-loss LASSO target."
            )
        alphas: list[Optional[float]]
        if sparse is None:
            alphas = [None]
        elif self.alphas is not None:
            alphas = list(self.alphas)
        elif self.alpha == "cv":
            alphas = np.logspace(-4, -0.5, 16).tolist()
        else:
            alphas = [float(self.alpha)]
        if not alphas:
            raise ValueError("Sparse alpha grid is empty.")
        configurations: list[dict[str, Any]] = []
        for alpha in alphas:
            state = (
                None
                if sparse is None
                else dict(method=sparse, alpha=alpha, tolerance=1e-8, max_iterations=10000)
            )
            configurations.append(
                dict(
                    variance_threshold=self.variance_threshold,
                    corr_threshold=self.corr_threshold,
                    univariate=method,
                    p_threshold=self.p_threshold,
                    adjust_bh=self.p_adjust is not None,
                    sparse=state,
                    ranking=(dict(method=self.ranking, top_k=self.top_k) if self.ranking else None),
                    coefficient_threshold=self.coef_threshold,
                )
            )
        return preprocessing, configurations

    def fit(
        self, X: _Matrix, y: _Vector, *, positive_label: object = None, **kwargs: Any
    ) -> NativeFeatureSelector:
        if kwargs:
            raise ValueError(
                "Use train_models with SplitPlan for grouped alpha tuning; direct fixed-alpha fit"
                " takes X and y only."
            )
        preprocessing, configurations = self.configurations()
        if len(configurations) != 1:
            raise ValueError(
                "An alpha grid must be fitted inside patient-grouped train_models, not on a"
                " standalone pooled selector."
            )
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if isinstance(y, (pd.Series, pd.DataFrame)) and not frame.index.equals(y.index):
            raise ValueError("Feature and target indices must have identical labels and order.")
        from .selection import _resolve_positive

        positive = _resolve_positive(positive_label, self)
        if self.task != "binary" and positive is not None:
            raise ValueError("positive_label is only defined for binary selectors.")
        target, self.classes_ = model_target(
            y, self.task, positive_label=1 if positive is None else positive
        )
        self._state = request(
            "selector_fit",
            data=tabular(frame, typed=True),
            target=target,
            preprocessing=preprocessing,
            selection=configurations[0],
        )
        self._adopt(self._state)
        return self

    def _adopt(self, state: dict[str, Any]) -> None:
        self._state = deepcopy(state)
        selector = state["selection"]
        self.feature_names_in_: list[str] = list(selector["feature_names"])
        self.selected_features_ = [self.feature_names_in_[i] for i in selector["selected"]]
        self.univariate_results_ = pd.DataFrame(
            [
                dict(
                    feature=self.feature_names_in_[r["feature_index"]],
                    p_value=r["p_value"],
                    adjusted_p_value=r["adjusted_p_value"],
                )
                for r in selector["univariate_results"]
            ]
        )
        spec = selector["sparse"]["spec"] if selector["sparse"] is not None else {}
        self.alpha_ = spec.get("alpha")
        self.sparse_method_ = spec.get("method")
        self.ranking_ = pd.DataFrame(
            [
                dict(feature=self.feature_names_in_[item["feature_index"]], score=item["score"])
                for item in selector.get("ranking", [])
            ],
            columns=["feature", "score"],
        )
        self.lasso_path_: Optional[dict[str, Any]] = None
        self.lasso_cv_results_ = pd.DataFrame()
        self.coefficients_: Optional[Union[pd.Series, pd.DataFrame]] = None
        self.intercept_: Optional[Union[float, pd.Series]] = None
        if selector["sparse"] is not None:
            fitted = selector["sparse"]
            names = [self.feature_names_in_[i] for i in selector["after_correlation"]]
            weights = buffer_array(fitted["coefficients"])
            if len(weights) == 1:
                self.coefficients_ = pd.Series(weights[0], index=names, name="coefficient")
                self.intercept_ = fitted["intercepts"][0]
            else:
                self.coefficients_ = pd.DataFrame(weights.T, index=names, columns=self.classes_)
                self.intercept_ = pd.Series(fitted["intercepts"], index=self.classes_)

    def linear_score(self, X: _Matrix) -> Union[pd.Series, pd.DataFrame]:
        """Intercept plus retained scaled contributions. For OvR, one score per class."""
        coefficients = getattr(self, "coefficients_", None)
        if coefficients is None:
            raise ValueError("No fitted sparse model.")
        transformed = self.transform(X)
        return transformed.dot(coefficients.loc[self.selected_features_]) + self.intercept_

    def transform(self, X: _Matrix) -> pd.DataFrame:
        if not hasattr(self, "_state"):
            raise ValueError("The selector is not fitted.")
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        output = request("selector_transform", state=self._state, data=tabular(frame, typed=True))
        return pd.DataFrame(
            buffer_array(output), index=frame.index, columns=self.selected_features_
        )

    def fit_transform(self, X: _Matrix, y: _Vector, **kwargs: Any) -> pd.DataFrame:
        return self.fit(X, y, **kwargs).transform(X)

    def fit_path(
        self, X: _Matrix, y: _Vector, *, patients: _Vector, alphas: Sequence[float]
    ) -> NativeFeatureSelector:
        """Fit a squared-loss LASSO path on development rows only.

        Each fold independently learns imputation, scaling and screening. Use
        train_models for nested performance estimation of the complete model.
        """
        if (
            self.task not in ("binary", "regression")
            or self.sparse_method not in (None, "lasso", "squared_lasso")
            or self.ranking is not None
            or not self.lasso
        ):
            raise ValueError("A coefficient path requires binary or regression squared LASSO.")
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for vector in (y, patients):
            if isinstance(vector, pd.Series) and not frame.index.equals(vector.index):
                raise ValueError("Feature, patient and outcome indices must be aligned.")
        if len(frame) != len(y) or len(y) != len(patients):
            raise ValueError("Expected one target and patient identifier per row.")
        grid = np.asarray(alphas, dtype=float)
        if (
            grid.ndim != 1
            or len(grid) < 2
            or not np.isfinite(grid).all()
            or np.any(grid <= 0)
            or len(np.unique(grid)) != len(grid)
        ):
            raise ValueError("Provide at least two distinct positive finite alpha values.")
        grid = np.sort(grid)[::-1]
        positive = 1 if self.positive_label is None else self.positive_label
        target, _ = model_target(y, self.task, positive_label=positive)
        response = np.asarray(target.get("labels", target.get("values")))
        folds = training_folds(
            patients, y, cv=self.cv, seed=self.random_state, task=self.task, positive_label=positive
        )
        params = dict(
            self.get_params(), alphas=None, lasso=False, sparse_method=None, positive_label=None
        )

        def path(positions):
            screen = NativeFeatureSelector(**params)
            transformed = screen.fit_transform(frame.iloc[positions], response[positions])
            fits = request(
                "lasso_path",
                data=numeric_buffer(transformed, typed=True),
                target=model_target(response[positions], self.task)[0],
                alphas=grid,
            )
            weights = np.array([fit["coefficients"]["values"] for fit in fits]).T
            intercepts = np.array([fit["intercepts"][0] for fit in fits])
            return screen, weights, intercepts

        losses = []
        for train, valid in folds:
            screen, weights, intercepts = path(train)
            scores = screen.transform(frame.iloc[valid]).to_numpy() @ weights + intercepts
            losses.append(np.mean((scores - response[valid, None]) ** 2, axis=0))
        mean = np.mean(losses, axis=0)
        if not np.isfinite(mean).all():
            raise ValueError("Non-finite CV loss. Check feature and target scales.")
        chosen = float(grid[mean.argmin()])
        screen, weights, _ = path(np.arange(len(frame)))
        # This explicit path is always squared loss. Refit the chosen point
        # under exactly the same objective even for binary response vectors.
        fitted = NativeFeatureSelector(
            **dict(self.get_params(), alpha=chosen, alphas=None, sparse_method="squared_lasso")
        )
        fitted.fit(frame, y)
        self._adopt(fitted._state)
        self.classes_ = fitted.classes_
        self.lasso_path_ = dict(
            alphas=grid, coefficients=weights, features=screen.selected_features_
        )
        self.lasso_cv_results_ = pd.DataFrame(
            dict(alpha=grid, mean_mse=mean, std_mse=np.std(losses, axis=0))
        )
        self.fold_indices_ = folds
        return self

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        return np.asarray(self.selected_features_, dtype=object)
