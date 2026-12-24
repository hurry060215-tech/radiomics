"""Explicit local archive format for keyed cohorts and saved estimators."""

import json
from pathlib import Path

import numpy as np

from ._cohort_state import _FORMAT, _fingerprints, _json, table_from, table_record, verify
from ._region_io import new_directory, write_json


def _save_fit(fit, path):
    from ._native_learning import NativeTrainingResult
    from ._survival_comparison import SurvivalComparison
    from .ml import Comparison
    from .study import StudyResult
    from .survival import SurvivalResult

    if isinstance(fit, NativeTrainingResult):
        fit.save(path)
        return "native"
    if isinstance(fit, Comparison):
        fit.save(path)
        return "comparison"

    def tables(data):
        write_json(path / "cohort_tables.json", {k: table_record(t) for k, t in data.items()})

    if isinstance(fit, StudyResult):
        fit.save(path)
        tables(dict(fit.tables, exclusions=fit.exclusions))
        return "study"
    if isinstance(fit, SurvivalResult):
        fit.save(path)
        tables({k: getattr(fit, k) for k in ("predictions", "exclusions", "km", "roc")})
        return "cox"
    if isinstance(fit, SurvivalComparison):
        fit.save(path)
        tables(fit.tables)
        return "survival"
    raise TypeError(f"Unsupported analysis {type(fit).__name__}.")


def save_cohort(study, output):
    """Publish measurements, optional named layers, and fitted models together."""
    from . import __version__

    with new_directory(output) as root:
        write_json(root / "data.json", table_record(study.data))
        meta = study.uns
        matrices = {}
        for kind, source in (("layers", study._layers), ("obsm", study._obsm)):
            matrices[kind] = list(source)
            for i, value in enumerate(source.values()):
                np.save(root / f"{kind}-{i}.npy", value, allow_pickle=False)
        fits = []
        for i, (name, fit) in enumerate(study.models.items()):
            path = root / f"fit-{i}"
            kind = _save_fit(fit, path)
            fits.append(dict(name=name, kind=kind))
        write_json(
            root / "cohort.json",
            dict(
                schema=_FORMAT,
                version=__version__,
                features=list(study.features),
                metadata=meta,
                matrices=matrices,
                fits=fits,
                files=_fingerprints(root, "cohort.json"),
            ),
        )
    return Path(output)


def _read(path):
    return json.loads(path.read_bytes())


def _restore_fit(kind, path, trusted):
    from . import ml, survival
    from ._native_learning import NativeTrainingResult
    from ._survival_stats import CoxModel

    if kind == "native":
        return NativeTrainingResult(
            _read(path / "training.json"), api_config=_read(path / "api_config.json")
        )
    if kind == "comparison":
        return ml.load(path, trusted=trusted)
    if kind not in ("study", "cox", "survival"):
        raise ValueError("Unknown persisted analysis.")
    summary = _read(path / "summary.json")
    tables = {k: table_from(v) for k, v in _read(path / "cohort_tables.json").items()}
    if kind == "study":
        from .study import StudyResult

        return StudyResult(summary, tables, _read(path / "model.json"), tables["exclusions"])
    if kind == "cox":
        model = CoxModel.from_dict(_read(path / "cox_model.json"))
        return survival.SurvivalResult(model, summary, **tables)
    from ._survival_comparison import SurvivalComparison

    return SurvivalComparison(survival.load_survival_models(path), summary, tables)


def load_cohort(source, *, expected_sha256=None, trusted=False):
    """Verify all files before loading. A digest is not permission to unpickle an estimator."""
    from .cohort import Radiomics

    root = Path(source).resolve()
    record = verify(root, "cohort.json", expected_sha256)
    if record.get("schema") != _FORMAT:
        raise ValueError("Unsupported cohort schema.")
    meta = record["metadata"]
    df = table_from(_read(root / "data.json"))
    df.attrs["ov_radiomics_synthetic"] = meta["synthetic"]
    if meta["protocol"] is not None:
        df.attrs["ov_radiomics_protocol_json"] = _json(meta["protocol"])
    cohort = Radiomics(
        df, features=record["features"], sample=meta["sample"], patient=meta["patient"]
    )
    for kind, method in (("layers", cohort.add_layer), ("obsm", cohort.add_embedding)):
        for i, name in enumerate(record["matrices"][kind]):
            method(name, np.load(root / f"{kind}-{i}.npy", allow_pickle=False))
    if [item["name"] for item in record["fits"]] != meta["model_keys"] or len(
        set(meta["model_keys"])
    ) != len(meta["model_keys"]):
        raise ValueError("Stored analysis names do not match this cohort.")
    for i, item in enumerate(record["fits"]):
        cohort._models[item["name"]] = _restore_fit(item["kind"], root / f"fit-{i}", trusted)
    cohort._history = meta["history"]
    return cohort
