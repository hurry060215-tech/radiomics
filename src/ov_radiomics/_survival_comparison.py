"""Comparable survival workflows on a common patient cohort, with detached prediction state."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Optional, Union

import pandas as pd

from ._survival_diagnostics import (
    _integrate,
    _scores,
    _thresholds,
    schoenfeld,
    survival_calibration,
    univariate_cox,
    uno_c_index,
)
from ._survival_path import PenalizedCoxModel, _horizons, _key, fit_penalized_cox
from ._survival_stats import CoxModel, fit_cox
from ._survival_trees import SurvivalTreeModel, fit_survival_tree

MODELS = ("cox", "lasso", "elastic_net", "rsf", "boosting")
_FittedModels = dict[str, dict[str, Union[CoxModel, PenalizedCoxModel, SurvivalTreeModel]]]


def _stack(tables):
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _load_model(name, payload):
    if name == "cox":
        model = CoxModel.from_dict(payload)
        # Validate the baseline and feature schema using the native scorer.
        model.predict(
            pd.DataFrame([model.effects.center.to_list()], columns=model.effects.feature), [1.0]
        )
        return model
    if name in ("lasso", "elastic_net"):
        model = PenalizedCoxModel.from_dict(payload)
        if (name == "lasso") != (model.l1_ratio == 1.0):
            raise ValueError("Saved model name disagrees with the Cox penalty.")
        return model
    if name in ("rsf", "boosting"):
        model = SurvivalTreeModel.from_dict(payload)
        if model.kind != name:
            raise ValueError("Saved survival tree method does not match its name.")
        return model
    raise ValueError("Unknown survival model.")


@dataclass
class SurvivalModels:
    """Prediction state only. No outcomes, patient identifiers or fitting commands."""

    models: _FittedModels
    horizons: list[float]
    id_col: str
    endpoint: str
    unit: str

    def to_dict(self) -> dict[str, object]:
        return dict(
            schema="ov-radiomics.survival-models.v1",
            horizons=list(self.horizons),
            id_col=self.id_col,
            endpoint=self.endpoint,
            unit=self.unit,
            models={
                group: {name: model.to_dict() for name, model in methods.items()}
                for group, methods in self.models.items()
            },
        )

    def predict(
        self, data: pd.DataFrame, horizons: Optional[Iterable[float]] = None
    ) -> pd.DataFrame:
        """Return one prediction per patient, feature set and fitted method."""
        from .survival import _labels

        times = self.horizons if horizons is None else _horizons(horizons)
        if (
            not isinstance(data, pd.DataFrame)
            or data.empty
            or data.columns.duplicated().any()
            or self.id_col not in data
        ):
            raise ValueError("Supply an unlabeled DataFrame with the patient ID column.")
        ids = _labels(data[self.id_col])
        if ids.eq("").any() or ids.duplicated().any():
            raise ValueError("External patient identifiers must be unique and complete.")
        results = []
        for name, methods in self.models.items():
            for method, model in methods.items():
                predictions = model.predict(data, times)
                results.append(
                    predictions.assign(patient_id=ids.to_numpy(), feature_set=name, model=method)
                )
        return _stack(results)


def load_survival_models(path: Union[str, Path]) -> SurvivalModels:
    """Load a numeric comparison bundle from models.json or its report directory."""
    path = Path(path)
    if path.is_dir():
        path = path / "models.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {"schema", "models", "horizons", "id_col", "endpoint", "unit"}
    if (
        not isinstance(payload, dict)
        or set(payload) != expected
        or payload["schema"] != "ov-radiomics.survival-models.v1"
        or not all(
            isinstance(payload[k], str) and payload[k].strip()
            for k in ("id_col", "endpoint", "unit")
        )
        or not isinstance(payload["models"], dict)
        or not payload["models"]
    ):
        raise ValueError("Invalid survival model bundle.")
    models = {}
    for name, methods in payload["models"].items():
        if not name.strip() or not isinstance(methods, dict) or not methods:
            raise ValueError("Invalid feature set in survival bundle.")
        models[name] = {key: _load_model(key, model) for key, model in methods.items()}
    return SurvivalModels(
        models,
        _horizons(payload["horizons"]),
        payload["id_col"],
        payload["endpoint"],
        payload["unit"],
    )


@dataclass
class SurvivalComparison:
    """Observed comparisons, development diagnostics and reusable model parameters."""

    bundle: SurvivalModels
    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    _demo: Optional[bytes] = None

    @property
    def models(self) -> _FittedModels:
        return self.bundle.models

    @property
    def metrics(self):
        return self.tables["metrics"]

    @property
    def predictions(self):
        return self.tables["predictions"]

    @property
    def calibration(self):
        return self.tables["calibration"]

    @property
    def dca(self):
        return self.tables["dca"]

    @property
    def diagnostics(self):
        return self.tables["diagnostics"]

    @property
    def cv(self):
        return self.tables["cv"]

    @property
    def coefficients(self):
        return self.tables["coefficients"]

    @property
    def univariate(self):
        return self.tables["univariate"]

    @property
    def roc(self):
        return self.tables["roc"]

    @property
    def km(self):
        return self.tables["km"]

    @property
    def exclusions(self):
        return self.tables["exclusions"]

    def predict(
        self, data: pd.DataFrame, horizons: Optional[Iterable[float]] = None
    ) -> pd.DataFrame:
        return self.bundle.predict(data, horizons)

    def save(self, output: Union[str, Path]) -> dict[str, Any]:
        """Atomically publish a new report, numeric-only models and all computed tables."""
        from ._survival_comparison_report import write_comparison
        from .survival import _destination

        destination = _destination(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as folder:
            stage = Path(folder) / "comparison"
            stage.mkdir()
            if self._demo is not None:
                (stage / "synthetic.csv").write_bytes(self._demo)
            for name, table in self.tables.items():
                if len(table.columns):
                    table.to_csv(stage / f"{name}.csv", index=False)
            for name, payload in (("summary", self.summary), ("models", self.bundle.to_dict())):
                (stage / f"{name}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding="utf-8",
                )
            write_comparison(self, stage)
            if destination.is_dir():
                destination.rmdir()
            stage.rename(destination)
        return self.summary


def _score(predictions, train_label, validation_label, horizons, tau, bins, thresholds):
    from .survival import _evaluate

    metrics, km, roc = _evaluate(predictions, horizons, train_label, validation_label, "rust")
    report, calibration, dca, states = [], [], [], []
    train = predictions[predictions.split == train_label]
    for role, metric in metrics.items():
        subset = predictions[predictions.split == metric["label"]]
        uno = uno_c_index(
            train.duration, train.event, subset.duration, subset.event, subset.risk_score, tau=tau
        )
        row = dict(
            split=metric["label"],
            role=role,
            n=len(subset),
            events=metric["events"],
            harrell_c=metric["concordance"]["c_index"],
            harrell_status=metric["concordance"]["status"],
            uno_c=uno["c_index"],
            uno_status=uno["status"],
            uno_tau=tau,
            logrank_p=metric["logrank"]["p_value"],
            logrank_status=metric["logrank"]["status"],
        )
        horizon_scores = []
        for h, info in zip(horizons, metric["roc"]):
            p = subset["survival_" + _key(h)]
            score = _scores(
                train.duration, train.event, subset.duration, subset.event, p, h, thresholds
            )
            horizon_scores.append(score)
            row["auc_" + _key(h)] = info["auc"]
            row["brier_" + _key(h)] = score["brier"]
            states.append(
                dict(
                    **info,
                    brier=score["brier"],
                    brier_status=score["status"],
                    split=metric["label"],
                )
            )
            if score["status"] == "ok":
                dca.append(pd.DataFrame(score["curve"]).assign(horizon=h, split=metric["label"]))
                calibration.append(
                    survival_calibration(
                        subset.duration, subset.event, p, horizon=h, bins=bins
                    ).assign(split=metric["label"])
                )
        integrated = _integrate(horizon_scores)
        row.update(ibs=integrated["ibs"], ibs_status=integrated["status"])
        report.append(row)
    # Keep numeric null columns stable when only some methods have estimable metrics.
    metrics_table = pd.DataFrame(report)
    for key in ("harrell_c", "uno_c", "logrank_p", "ibs"):
        metrics_table[key] = metrics_table[key].astype(float)
    return dict(
        metrics=metrics_table,
        roc=roc,
        km=km,
        calibration=_stack(calibration),
        dca=_stack(dca),
        horizon_metrics=pd.DataFrame(states),
    )


def _fit(method, x, time, event, patients, options):
    if method == "cox":
        if x.shape[1] >= len(x):
            raise ValueError(
                "Unpenalized Cox needs fewer variables than rows. "
                "Choose lasso or elastic_net for a wide design."
            )
        model = fit_cox(x, time, event)
        tables = dict(coefficients=model.effects.assign(selected=True))
        try:
            ph = schoenfeld(x, time, event, model=model)
        except ValueError as exc:
            tables["diagnostics"] = pd.DataFrame([dict(status="unavailable", reason=str(exc))])
        else:
            tables["diagnostics"] = ph.tests.assign(status="ok", reason="")
            for key, table in (("schoenfeld", ph.residuals), ("scaled_schoenfeld", ph.scaled)):
                table = table.rename(columns={name: "term::" + name for name in x.columns})
                tables[key] = table.assign(patient_id=patients.loc[table.index])
    elif method in ("lasso", "elastic_net"):
        model = fit_penalized_cox(
            x,
            time,
            event,
            patients=patients,
            l1_ratio=1.0 if method == "lasso" else options["l1_ratio"],
            folds=options["folds"],
            seed=options["seed"],
            alphas=options["alphas"],
            fractions=options["fractions"],
            screen_k=options["screen_k"],
            selection=options["selection"],
            cv_loss=options["cv_loss"],
        )
        path = model.path.rename(columns=lambda name: "term::" + name).reset_index()
        tables = dict(
            coefficients=model.coefficients,
            cv=model.cv,
            path=path,
            folds=model.folds,
            screening=model.screening,
        )
    else:
        model = fit_survival_tree(
            x,
            time,
            event,
            model=method,
            seed=options["seed"],
            trees=options["trees"],
            max_depth=options["max_depth"],
            min_samples_leaf=options["min_samples_leaf"],
        )
        tables = {}
    return model, tables


def compare_survival(
    data,
    feature_sets,
    *,
    models=("lasso", "elastic_net"),
    id_col="patient_id",
    time="duration",
    event="event",
    split="split",
    group=None,
    train_label="train",
    validation_label=None,
    horizons=(12, 24, 36),
    endpoint="OS",
    unit="months",
    folds=3,
    seed=42,
    l1_ratio=0.5,
    screen_k=None,
    selection="min",
    cv_loss="grouped",
    alphas=None,
    fractions=None,
    tau=None,
    bins=5,
    thresholds=None,
    trees=100,
    max_depth=4,
    min_samples_leaf=5,
) -> SurvivalComparison:
    """Compare fixed feature sets and survival methods on exactly the same patient rows.

    Input may be a DataFrame or UTF-8 CSV. Patients missing any required field
    are reported once and excluded for all comparisons. Each method uses the
    same held-out cohort. Choose a single method before independent validation.
    """
    from .survival import _prepare, _read_cohort

    if not isinstance(feature_sets, dict) or not feature_sets:
        raise ValueError("Specify at least one named feature set.")
    groups = {}
    for name, columns in feature_sets.items():
        if not isinstance(name, str) or not name.strip() or isinstance(columns, str):
            raise ValueError("Use a mapping from feature set names to lists of covariates.")
        names = list(columns)
        if (
            not names
            or not all(isinstance(c, str) and c.strip() for c in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Feature sets require distinct named covariates.")
        groups[name] = names
    models = [models] if isinstance(models, str) else list(models)
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODELS):
        raise ValueError("Specify distinct methods from " + ", ".join(MODELS) + ".")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("Choose a positive integer number of calibration bins.")
    if not endpoint.strip() or not unit.strip():
        raise ValueError("Provide the event and follow-up time unit.")
    if "elastic_net" in models and not 0 < l1_ratio < 1:
        raise ValueError("An elastic-net fit requires 0 < l1_ratio < 1.")
    horizons = sorted(_horizons(horizons))
    tau = horizons[-1] if tau is None else _horizons([tau])[0]
    thresholds = _thresholds(thresholds)
    digest = None
    if not isinstance(data, pd.DataFrame):
        content = Path(data).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        data = _read_cohort(content)
    features = list(dict.fromkeys(c for columns in groups.values() for c in columns))
    fields = dict(id=id_col, time=time, event=event, split=split, group=group)
    frame, exclusions, train_label, validation_label = _prepare(
        data, features, fields, train_label, validation_label
    )
    train = frame[frame[split] == train_label].sort_values(id_col)
    options = dict(
        folds=folds,
        seed=seed,
        l1_ratio=l1_ratio,
        screen_k=screen_k,
        selection=selection,
        cv_loss=cv_loss,
        alphas=None if alphas is None else list(map(float, alphas)),
        fractions=None if fractions is None else list(map(float, fractions)),
        trees=trees,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    summary = dict(
        n_input=len(data),
        n_included=len(frame),
        n_excluded=len(exclusions),
        n_train=len(train),
        n_validation=len(frame) - len(train),
        input_source="csv" if digest is not None else "dataframe",
        input_sha256=digest,
        synthetic=data.attrs.get("ov_radiomics_synthetic") is True,
        endpoint=endpoint,
        unit=unit,
        horizons=horizons,
        uno_tau=tau,
        feature_sets=groups,
        methods=models,
        train_label=train_label,
        validation_label=validation_label,
        columns=fields,
        options=options,
        bins=bins,
        thresholds=thresholds.tolist(),
        ties="breslow",
        ipcw_event="G(T-)",
        ipcw_control="G(horizon)",
        risk_ties="exact",
    )
    fits: _FittedModels = {}
    outputs: dict[str, list[pd.DataFrame]] = {
        key: []
        for key in (
            "calibration",
            "dca",
            "roc",
            "coefficients",
            "cv",
            "path",
            "folds",
            "screening",
            "diagnostics",
            "schoenfeld",
            "scaled_schoenfeld",
        )
    }
    for name, columns in groups.items():
        fits[name] = {}
        for method in models:
            model, tables = _fit(
                method, train[columns], train[time], train[event], train[id_col], options
            )
            fits[name][method] = model
            predicted = frame[[id_col, split, time, event]].copy()
            predicted.columns = ["patient_id", "split", "duration", "event"]
            predicted["event"] = predicted.event.astype(int)
            predicted = predicted.join(model.predict(frame[columns], horizons))
            predicted["km_group"] = frame[group] if group else predicted.risk_group
            tables["predictions"] = predicted
            tables.update(
                _score(predicted, train_label, validation_label, horizons, tau, bins, thresholds)
            )
            for key, table in tables.items():
                if len(table.columns):
                    outputs.setdefault(key, []).append(table.assign(feature_set=name, model=method))
    results = {key: _stack(parts) for key, parts in outputs.items()}
    results["exclusions"] = exclusions
    results["univariate"] = univariate_cox(train[features], train[time], train[event])
    bundle = SurvivalModels(fits, horizons, id_col, endpoint, unit)
    return SurvivalComparison(bundle, summary, results)
