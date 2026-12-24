"""Analysis entry points for a declared, sample-keyed Radiomics cohort."""

from typing import Any

from .clinical import baseline_table, icc, multivariable_logistic, univariate_logistic
from .cohort import Radiomics
from .selection import rank_features

__all__ = [
    "baseline_table",
    "icc",
    "multivariable_logistic",
    "univariate_logistic",
    "rank_features",
    "compare",
    "study",
    "survival",
    "train",
]


def compare(data: Radiomics, **options: Any) -> Any:
    """Compare named estimators on common patient folds."""
    return data.compare(workflow="ml", **options)


def study(data: Radiomics, **options: Any) -> Any:
    """Run the binary clinical study, including baseline and validation tables."""
    return data.compare(workflow="study", **options)


def survival(data: Radiomics, **options: Any) -> Any:
    """Fit Cox or compare survival models."""
    return data.survival(**options)


def train(data: Radiomics, **options: Any) -> Any:
    """Train native estimators with exportable models."""
    return data.train(**options)
