"""Within-patient registration, keyed multi-sequence extraction and paired model comparisons."""

import json
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any, Mapping, Optional, TypedDict

import numpy as np
import pandas as pd

from . import filters, pp
from ._native_common import measurement_protocol
from ._sequence_qc import audit as audit
from ._types import ImageSample
from ._validation import join_data, verified_index
from .cohort import Radiomics
from .modeling import evaluate, fit_fusion

if TYPE_CHECKING:
    from ._native_learning import NativeFusionResult


class _MeasurementProtocol(TypedDict):
    schema_version: int
    features: dict[str, object]


@dataclass
class AlignedSeries:
    reference: str
    samples: dict[str, ImageSample]
    registrations: dict[str, pp.Registration]
    qc: pd.DataFrame

    def extract(self, *, profile: str = "original", **options: Any) -> pd.DataFrame:
        """One row per matched examination, retaining per-sequence protocols."""
        if not {"bin_width", "bin_count"}.intersection(options):
            options["bin_count"] = 32
        record = self.samples[self.reference].metadata
        frame = pd.DataFrame([dict(ID=record["sample_id"], patient_id=record["patient_id"])])
        protocol: _MeasurementProtocol = dict(schema_version=1, features={})
        parts = [frame]
        for key, sample in self.samples.items():
            result = filters.extract(sample, profile=profile, **options)
            if result.feature_table is None:
                raise ValueError(f"Sequence {key} failed extraction.")
            prefix = key + "::"
            parts.append(result.features.drop(columns="ID").add_prefix(prefix))
            for name, term in result.feature_table.input_protocol["features"].items():
                term["roi"] = {
                    "source": term.get("roi"),
                    "sequence": key,
                    "reference": self.reference,
                    "registration": self.registrations[key].qc["method"]
                    if key in self.registrations
                    else "identity",
                }
                protocol["features"][prefix + name] = term
        combined = pd.concat(parts, axis=1, verify_integrity=True)
        combined.attrs["ov_radiomics_protocol_json"] = json.dumps(protocol, ensure_ascii=False)
        return combined


def align(
    series: dict[str, ImageSample],
    *,
    reference: str,
    method: str = "rigid",
    use_reference_mask: bool = False,
    **options: Any,
) -> AlignedSeries:
    """Register named, same-patient ImageSamples on one fixed grid.

    Use method='identity' only when all grids already coincide. Select the fixed
    ROI explicitly to measure all sequences in the same reference delineation.
    """
    if (
        reference not in series
        or len(series) < 2
        or any(
            not isinstance(k, str) or not k.strip() or "::" in k or not isinstance(v, ImageSample)
            for k, v in series.items()
        )
    ):
        raise ValueError("Provide a named reference and at least two named ImageSamples.")
    fixed = series[reference]
    checks = ("patient_id", "lesion_id", "region", "center")
    for sample in series.values():
        if any(sample.metadata.get(k) != fixed.metadata.get(k) for k in checks):
            raise ValueError("Patient, lesion, region or center identity mismatch.")
    aligned, registrations, quality = {}, {}, []
    for name, sample in series.items():
        if name == reference or method == "identity":
            if pp._grid(fixed.image) != pp._grid(sample.image):
                raise ValueError("Choose a registration method for different grids.")
            volume, roi = sample.image, sample.mask
            x, y = fixed.mask.array > 0, roi.array > 0
            denom = int(x.sum() + y.sum())
            score = float(2 * np.count_nonzero(x & y) / denom) if denom else np.nan
            quality.append(
                dict(sequence=name, method="identity", before_dice=score, after_dice=score)
            )
        else:
            fitted = pp.register(
                fixed.image,
                sample.image,
                fixed_mask=fixed.mask,
                moving_mask=sample.mask,
                method=method,
                **options,
            )
            registrations[name] = fitted
            volume, roi = fitted.image, fitted.mask
            quality.append(
                dict(
                    sequence=name,
                    method=method,
                    before_dice=fitted.qc["before"]["foreground_dice"],
                    after_dice=fitted.qc["after"]["foreground_dice"],
                    correlation=fitted.qc["after"]["correlation"],
                    overlap_fraction=fitted.qc["after"]["overlap_fraction"],
                )
            )
        aligned[name] = ImageSample(
            sample.metadata, volume, fixed.mask if use_reference_mask else roi
        )
    checks = audit(series)
    keys = ["sequence", "unit_known", "identical_image_to", "identical_grid", "identical_roi_to"]
    qc = pd.DataFrame(quality).merge(checks[keys], on="sequence", validate="one_to_one")
    return AlignedSeries(reference, aligned, registrations, qc)


def combine(
    tables: Mapping[str, pd.DataFrame], *, sample: str = "ID", patient: str = "patient_id"
) -> pd.DataFrame:
    """Strict feature-level fusion of named, already measured sequence tables."""
    if len(tables) < 2 or sample == patient:
        raise ValueError("Use at least two sources and distinct sample and patient columns.")
    combined = None
    protocol: _MeasurementProtocol = dict(schema_version=1, features={})
    for name, frame in tables.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or "::" in name
            or not frame.columns.is_unique
            or not {patient, sample} <= set(frame)
            or frame[patient].isna().any()
            or frame.empty
        ):
            raise ValueError("Each named feature table requires sample and patient IDs.")
        cols = [c for c in frame if c not in (sample, patient)]
        if not cols:
            raise ValueError("Empty sequence measurement table.")
        renamed = {c: name + "::" + c for c in cols}
        inputs = measurement_protocol(frame)
        if inputs:
            protocol["features"].update(
                {renamed[c]: v for c, v in inputs["features"].items() if c in cols}
            )
        data = frame.rename(columns=renamed)
        verified_index(data, sample)
        if data[sample].isna().any():
            raise ValueError("Missing sample ID.")
        if combined is None:
            combined = data
        else:
            current = data.set_index(sample)[patient]
            if not combined[sample].map(current).eq(combined[patient]).all():
                raise ValueError("Patient identities or sample sets differ between sequences.")
            combined = join_data(combined, data.drop(columns=patient), on=sample)
    if combined is None:
        raise ValueError("No sequence measurement tables were provided.")
    if protocol["features"]:
        combined.attrs["ov_radiomics_protocol_json"] = json.dumps(protocol, ensure_ascii=False)
    return combined


@dataclass
class Comparison:
    models: dict
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    fusion: Optional["NativeFusionResult"]
    split_plan: object

    @property
    def tables(self):
        return {"metrics": self.metrics, "predictions": self.predictions}

    def patient_scores(self, group="test"):
        """Align each held-out patient's mean prediction across all views."""
        rows = self.predictions.loc[self.predictions.group == group]
        if group == "train" or rows.empty:
            raise ValueError("Select a named held-out cohort.")
        outcomes = rows.groupby("patient_id").y_true
        if not outcomes.nunique().eq(1).all():
            raise ValueError("Need one observed outcome per patient.")
        scores = rows.pivot_table(
            index="patient_id", columns="view", values="probability", aggfunc="mean"
        )
        if scores.isna().any().any() or set(scores) != set(self.predictions.view):
            raise ValueError("Each patient must have scores for all requested views.")
        return outcomes.first().reindex(scores.index).astype(int), scores

    def increment(self, baseline, candidate, *, group="test", **options):
        """Estimate paired gains on one held-out cohort."""
        from .evaluation import reclassification

        truth, scores = self.patient_scores(group)
        if baseline == candidate or not {baseline, candidate}.issubset(scores):
            raise ValueError("Specify two distinct fitted views.")
        return reclassification(truth, scores[baseline], scores[candidate], **options).assign(
            baseline=baseline, candidate=candidate, group=group
        )


def compare(
    data,
    feature_sets,
    *,
    target="outcome",
    split="split",
    sample=None,
    patient="patient_id",
    validation_label="val",
    categorical=(),
    combinations_mode="all",
    late_fusion=True,
    cv=3,
    inner_cv=2,
    seed=42,
    threshold=0.5,
    selector=None,
) -> Comparison:
    """Compare individual and combined views on identical patient folds, plus OOF fusion."""
    if len(feature_sets) < 2 or combinations_mode not in ("all", "joint", "individual"):
        raise ValueError("Specify two or more groups and all, joint or individual combinations.")
    mapping = {}
    for name, names in feature_sets.items():
        if not isinstance(name, str) or not name.strip() or "+" in name or name == "OOF fusion":
            raise ValueError("Choose distinct source names without '+'.")
        if isinstance(names, str) or not names or len(set(names)) != len(names):
            raise ValueError("Declare a nonempty sequence of distinct predictors per source.")
        mapping[name] = list(names)
    all_names = sum(mapping.values(), [])
    if len(set(all_names)) != len(all_names) or not set(categorical).issubset(all_names):
        raise ValueError("Use disjoint predictor groups with explicit categorical roles.")
    if combinations_mode == "all" and len(mapping) > 8:
        raise ValueError(
            "Choose joint or individual to avoid an exponential search over >8 sources."
        )
    groups = dict(mapping)
    if combinations_mode != "individual":
        sizes = range(2, len(mapping) + 1) if combinations_mode == "all" else (len(mapping),)
        for n in sizes:
            for names in combinations(mapping, n):
                groups["+".join(names)] = sum((mapping[k] for k in names), [])
    cohort = Radiomics(data, features=all_names, patient=patient, sample=sample)
    fitted, stats, forecasts = {}, [], []
    plan = None
    for key, variables in groups.items():
        fit = cohort.train(
            target=target,
            split=split,
            validation_label=validation_label,
            features=variables,
            categorical=[v for v in categorical if v in variables],
            selector=selector,
            models=["LR"],
            cv=cv,
            inner_cv=inner_cv,
            threshold=threshold,
            random_state=seed,
            split_plan=plan,
        )
        if plan is None:
            plan = fit.split_plan
        else:
            plan.assert_shared(fit.split_plan)
        fitted[key] = fit
        stats.append(evaluate(fit, ci_method=None).assign(view=key))
        forecasts.append(fit.predictions.assign(view=key))
    fusion = None
    if late_fusion:
        fusion = fit_fusion({k: fitted[k] for k in mapping}, threshold=threshold)
        stats.append(evaluate(fusion, ci_method=None).assign(view="OOF fusion"))
        forecasts.append(fusion.predictions.assign(view="OOF fusion"))
    metrics = pd.concat(stats, ignore_index=True)
    predictions = pd.concat(forecasts, ignore_index=True)
    return Comparison(fitted, metrics, predictions, fusion, plan)
