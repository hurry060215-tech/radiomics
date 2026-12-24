"""One study object for independent radiomics and the optional OmicVerse adapter."""

import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ._cohort_state import CohortViews
from ._native_common import string_value
from ._validation import unique_ids


def _frame(data):
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        path = Path(data)
        with path.open(encoding="utf-8-sig", newline="") as source:
            names = next(csv.reader(source), [])
        if not names or len(set(names)) != len(names) or any(not c.strip() for c in names):
            raise ValueError("CSV needs unique, nonempty headers.")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        frame = frame.replace("", np.nan)
    if not frame.columns.is_unique or frame.empty:
        raise ValueError("Supply nonempty data with distinct column names.")
    return frame


def _ids(frame, column):
    if column not in frame:
        raise ValueError(f"Missing identifier column: {column}.")
    values = frame[column].map(string_value)
    if any(not v or not v.strip() or v != v.strip() for v in values):
        raise ValueError(f"Missing or whitespace-padded identifier in {column}.")
    return values


class Radiomics(CohortViews):
    """Connect measured features, clinical records and patient-grouped model fitting.

    Each join returns a new cohort. Feature names remain explicit, so clinical
    outcomes and additional identifiers cannot enter a model by position.
    """

    def __init__(self, data, *, features, patient="patient_id", sample=None):
        frame = _frame(data)
        sample = sample or patient
        frame[patient] = _ids(frame, patient)
        if sample != patient:
            frame[sample] = _ids(frame, sample)
        unique_ids(frame, sample)
        if isinstance(features, str):
            raise ValueError("Supply a sequence of feature names.")
        names = list(features)
        if not names or len(names) != len(set(names)) or not set(names).issubset(frame):
            raise ValueError("Select distinct, existing features.")
        if {sample, patient}.intersection(names):
            raise ValueError("Sample and patient IDs cannot be predictors.")
        self._data = frame
        self.features = tuple(names)
        self.patient = patient
        self.sample = sample
        self.extraction = None
        self._init_views()

    @classmethod
    def from_images(
        cls,
        samples: Any,
        *,
        profile: str = "original",
        bin_count: Optional[int] = None,
        bin_width: Optional[float] = None,
        **kwargs: Any,
    ) -> "Radiomics":
        """Extract a 3D sample or cohort manifest; use 32 bins unless a width/count is given."""
        from .filters import extract

        if bin_count is None and bin_width is None:
            bin_count = 32
        result = extract(
            samples, profile=profile, bin_count=bin_count, bin_width=bin_width, **kwargs
        )
        if not result.diagnostics.ok.all():
            raise ValueError("Resolve failed extractions with filters.extract before modeling.")
        study = cls.from_features(result.feature_table)
        study.extraction = result
        study._record("extract", dict(profile=profile, bin_width=bin_width, bin_count=bin_count))
        return study

    @classmethod
    def from_features(cls, table):
        """Load a native FeatureTable or its CSV/Parquet file with measurement metadata."""
        from ._types import FeatureTable

        if not isinstance(table, FeatureTable):
            table = FeatureTable.read(table)
        data = table.features
        names = list(data.columns[1:])
        metadata = table.metadata.rename(columns={"sample_id": "ID"}).dropna(axis=1, how="all")
        if set(names).intersection(metadata):
            raise ValueError("Measurement names collide with sample metadata.")
        data = metadata.merge(data, on="ID", how="left", validate="one_to_one", sort=False)
        # Pandas deep-copies attrs on each column access. Sharing an immutable
        # string keeps common operations linear in the width of the table.
        data.attrs["ov_radiomics_protocol_json"] = json.dumps(
            table.input_protocol, ensure_ascii=False, separators=(",", ":")
        )
        return cls(data, features=names, sample="ID")

    @property
    def data(self):
        """Return a detached table, retaining named measurement protocols."""
        data = self._data.copy()
        data.attrs = deepcopy(self._data.attrs)
        return data

    def join(self, other, *, on=None, key=None, predictors=()):
        """Attach a complete table keyed by sample or by patient, never dropping unmatched rows."""
        on = self.sample if on is None else on
        key = key or on
        if on not in (self.sample, self.patient):
            raise ValueError("Join on the declared sample or patient field.")
        right = _frame(other)
        right[key] = _ids(right, key)
        unique_ids(right, key)
        left = self.data
        if set(left[on]) != set(right[key]):
            raise ValueError("ID sets differ. Resolve missing or unexpected records first.")
        if on != key and on in right:
            raise ValueError("The right table contains both join-key names.")
        right = right.rename(columns={key: on})
        if isinstance(predictors, str):
            raise ValueError("Name new predictors as a sequence of columns.")
        predictors = list(predictors)
        if not set(predictors).issubset(set(right) - {on}):
            raise ValueError("Name new predictor columns in the joined table explicitly.")
        if on == self.sample and self.patient != on and self.patient in right:
            check = right.set_index(on)[self.patient].map(string_value)
            if not left[on].map(check).eq(left[self.patient]).all():
                raise ValueError("Sample-to-patient assignments differ.")
            right = right.drop(columns=self.patient)
        overlap = set(left).intersection(right) - {on}
        if overlap:
            raise ValueError(f"Resolve overlapping columns before joining: {sorted(overlap)}")
        data = left.merge(right, on=on, how="left", validate="many_to_one", sort=False)
        data.attrs = deepcopy(left.attrs)
        if right.attrs.get("ov_radiomics_synthetic") is True:
            data.attrs["ov_radiomics_synthetic"] = True
        joined = Radiomics(
            data, features=[*self.features, *predictors], sample=self.sample, patient=self.patient
        )
        joined.extraction = self.extraction
        if predictors and self._layers:
            raise ValueError("Join additional predictors before creating full feature layers.")
        joined._history = self.history
        joined._layers = self.layers
        joined._obsm = self.obsm
        joined._record("join", dict(on=on, predictors=predictors))
        return joined

    def train(
        self,
        *,
        target: str = "outcome",
        split: str = "split",
        task: str = "binary",
        features: Optional[Sequence[str]] = None,
        train_label: Any = "train",
        validation_label: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fit portable native models. Map a named validation group to the test cohort."""
        from .modeling import train_models

        data = self.data
        if split not in data or target not in data:
            raise ValueError("Supply the split and outcome columns.")
        groups = data[split].map(string_value)
        training = string_value(train_label)
        validation = string_value(validation_label)
        if not training or training not in set(groups) or groups.isna().any():
            raise ValueError("Missing training label or incomplete split assignments.")
        if validation is not None and (validation == training or validation not in set(groups)):
            raise ValueError("Choose a distinct, observed validation label.")
        mapping = {training: "train"}
        if validation is not None:
            mapping[validation] = "test"
        if (set(groups) - set(mapping)).intersection(mapping.values()):
            raise ValueError("Ambiguous remapping of the reserved train/test cohorts.")
        data[split] = groups.replace(mapping)
        chosen = list(self.features if features is None else features)
        if not chosen or not set(chosen).issubset(self.features):
            raise ValueError("Use only declared predictors.")
        kwargs.setdefault("scale", "standard")
        result = train_models(
            data,
            target,
            chosen,
            backend="rust",
            task=task,
            id_col=self.sample,
            patient_id=self.patient,
            split=split,
            **kwargs,
        )

        return self._remember("train", result, dict(kwargs, task=task))

    def compare(
        self,
        *,
        categorical: Sequence[str] = (),
        models: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
        workflow: Optional[str] = None,
        cv: Optional[int] = None,
        folds: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Compare models on declared patients with one explicit fold-count contract.

        The default binary study includes clinical analysis. Setting models,
        task or ML controls requests the estimator comparison. Explicitly use
        workflow="study" or "ml" to prevent implicit switching. Use either cv
        or its legacy spelling folds. Neither spelling selects an algorithm.
        """
        if workflow not in (None, "study", "ml"):
            raise ValueError("workflow must be 'study' or 'ml'.")
        if cv is not None and folds is not None and cv != folds:
            raise ValueError("Conflicting cv and folds values. Supply a single fold count.")
        count = cv if cv is not None else folds
        from .study import analyze_study

        if not set(categorical).issubset(self.features):
            raise ValueError("Categorical columns must be declared predictors.")
        ml_options = {
            "tuning",
            "param_grid",
            "model_params",
            "n_trials",
            "repeats",
            "cv_unknown",
            "scale",
            "classes",
            "inner_cv",
            "selection",
            "split_plan",
            "backend",
            "class_weight",
            "smote",
            "learning_sizes",
        }
        advanced = models is not None or task is not None or bool(ml_options.intersection(kwargs))
        if workflow == "study" and advanced:
            raise ValueError("The study workflow uses fixed binary models. Choose workflow='ml'.")
        if workflow == "ml" or advanced:
            from .ml import compare

            if models is None:
                models = (
                    ("Ridge", "RandomForest") if task == "regression" else ("LR", "RandomForest")
                )
            if count is not None:
                kwargs["cv"] = count
            if "method" in kwargs:
                if "selection" in kwargs:
                    raise ValueError("Choose method or selection.")
                kwargs["selection"] = kwargs.pop("method")
            result = compare(
                self.data,
                features=self.features,
                patient=self.patient,
                sample=self.sample,
                models=models,
                task=task or "binary",
                categorical=categorical,
                **kwargs,
            )
            return self._remember(
                "compare", result, dict(kwargs, task=task or "binary", models=models)
            )
        if count is not None:
            kwargs["folds"] = count
        numeric = [name for name in self.features if name not in categorical]
        study_result = analyze_study(
            self.data, patient=self.patient, features=numeric, categorical=categorical, **kwargs
        )
        return self._remember("study", study_result, kwargs)

    def survival(
        self,
        *,
        features: Optional[Sequence[str]] = None,
        feature_sets: Optional[dict[str, Sequence[str]]] = None,
        models: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Any:
        """Fit Cox or compare specified survival methods under one patient split."""
        from .survival import analyze_survival, compare_survival

        chosen = list(self.features if features is None else features)
        if not set(chosen).issubset(self.features):
            raise ValueError("Use only declared predictors.")
        if models is not None or feature_sets is not None:
            if features is not None and feature_sets is not None:
                raise ValueError("Provide features or named feature_sets.")
            groups = {"study": chosen} if feature_sets is None else feature_sets
            if not isinstance(groups, dict) or any(
                isinstance(names, str) or not set(names).issubset(self.features)
                for names in groups.values()
            ):
                raise ValueError("Group only declared survival predictors.")
            result = compare_survival(
                self.data,
                groups,
                models=("lasso", "elastic_net") if models is None else models,
                id_col=self.patient,
                **kwargs,
            )
            return self._remember("survival", result, dict(kwargs, models=models))
        cox_result = analyze_survival(self.data, chosen, id_col=self.patient, **kwargs)
        return self._remember("cox", cox_result, kwargs)

    @classmethod
    def load(cls, path, *, expected_sha256=None, trusted=False):
        """Reload a local archive. Joblib-backed estimators require a trusted source."""
        from ._cohort_store import load_cohort

        result = load_cohort(path, expected_sha256=expected_sha256, trusted=trusted)
        return result


def read(source, *, features=None, patient=None, sample=None, expected_sha256=None, trusted=False):
    """Read a cohort directory, feature manifest, H5AD view or a table with explicit roles."""
    path = Path(source) if isinstance(source, (str, Path)) else None
    if path is not None and path.is_dir():
        if features is not None or sample is not None or patient is not None:
            raise ValueError("Archive roles are stored. Do not silently override them.")
        return Radiomics.load(path, expected_sha256=expected_sha256, trusted=trusted)
    if trusted or expected_sha256 is not None:
        raise ValueError("Trust and manifest digests apply only to local study directories.")
    if path is not None and path.suffix.lower() == ".h5ad":
        if features is not None:
            raise ValueError("H5AD variables define the feature list.")
        try:
            import anndata
        except ImportError as error:
            raise ImportError("Install anndata to read an H5AD study.") from error
        return Radiomics.from_anndata(anndata.read_h5ad(path), patient=patient, sample=sample)
    if path is not None and features is None:
        if not Path(str(path) + ".manifest.json").is_file() or sample or patient:
            raise ValueError("Supply features explicitly for ordinary tables.")
        return Radiomics.from_features(path)
    if features is None:
        raise ValueError("Declare predictor features explicitly.")
    return Radiomics(source, features=features, patient=patient or "patient_id", sample=sample)
