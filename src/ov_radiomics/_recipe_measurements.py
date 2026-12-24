"""Keyed preparation stages used by the executable research recipes."""

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from . import delta, filters, habitat, harmonization, multimodal, pp, regions
from ._recipe_data import RecipeInputs

SIGNATURE = [
    "original_firstorder_Mean",
    "original_firstorder_Variance",
    "original_firstorder_Entropy",
    "original_glcm_Contrast",
    "original_shape_MeshVolume",
]


@dataclass
class Measurements:
    inputs: RecipeInputs
    data: pd.DataFrame
    views: dict
    tables: dict = field(default_factory=dict)
    figures: dict = field(default_factory=dict)
    fitted: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)


def _attach(inputs, wide, groups, **kwargs):
    if set(inputs.data.patient_id) != set(wide.patient_id):
        raise ValueError("Measurements do not cover the declared patients.")
    if set(inputs.data).intersection(wide) - {"patient_id"}:
        raise ValueError("Clinical and measured columns must have distinct names.")
    joined = inputs.data.merge(wide, on="patient_id", how="left", validate="one_to_one")
    joined.attrs.update(inputs.data.attrs)
    joined.attrs.update(wide.attrs)
    return Measurements(inputs, joined, groups, **kwargs)


def _original(inputs, profile, bins):
    rows = []
    protocol = None
    for sample in inputs.images["CT"]:
        result = filters.extract(sample, profile=profile, bin_count=bins)
        table = result.feature_table
        if table is None:
            raise ValueError("Failed to measure the requested image. Inspect its geometry and ROI.")
        rows.append(
            table.features.drop(columns="ID").assign(patient_id=sample.metadata["patient_id"])
        )
        if protocol is None:
            protocol = table.input_protocol
    features = pd.concat(rows, ignore_index=True)
    features.attrs["ov_radiomics_protocol_json"] = json.dumps(protocol)
    groups = {"image": list(SIGNATURE)}
    if inputs.number in (3, 16):
        groups["clinical"] = ["age", "BMI"]
    return _attach(inputs, features, groups, tables={"measurements": features})


def _rings(inputs, bins, edges):
    rows, checks = [], []
    for sample in inputs.images["CT"]:
        result = regions.extract(sample, rings_mm=edges, bin_count=bins, on_empty="raise")
        rows.append(result.wide().drop(columns="ID"))
        checks.append(result.qc)
    features = pd.concat(rows, ignore_index=True)
    qc = pd.concat(checks, ignore_index=True)
    groups = {name: [name + "::" + feature for feature in SIGNATURE] for name in qc.region.unique()}
    return _attach(inputs, features, groups, tables={"region_qc": qc, "measurements": features})


def _sequences(inputs, bins, method, n4):
    names = list(inputs.images)
    reference = names[0]
    records, checks, plots = [], [], {}
    for i, patient in enumerate(inputs.data.patient_id):
        series = {key: inputs.images[key][i] for key in names}
        if inputs.number == 9:
            for key in ("T1", "T2"):
                series[key] = pp.prepare(series[key], normalization="zscore", bias_correct=n4)
        matched = multimodal.align(series, reference=reference, method=method)
        checks.append(matched.qc.assign(patient_id=patient))
        if i == 0:
            for key, registration in matched.registrations.items():
                plots["Alignment " + key] = registration.plot()
        if inputs.number != 10:
            records.append(matched.extract(bin_count=bins).drop(columns="ID"))
            continue
        for key, sample in matched.samples.items():
            meta = sample.metadata
            if not meta.get("lesion_id") or not meta.get("region") or not meta.get("modality"):
                raise ValueError("Supply an identified lesion, region and modality for each visit.")
            table = filters.extract(sample, profile="original", bin_count=bins).features
            records.append(
                table[SIGNATURE].assign(
                    patient_id=patient,
                    sample_id=json.dumps([patient, key]),
                    lesion_id=meta["lesion_id"],
                    timepoint=key,
                    region=meta["region"],
                    modality=meta["modality"],
                )
            )
    joined = pd.concat(records, ignore_index=True)
    tables = {"alignment": pd.concat(checks, ignore_index=True)}
    if inputs.number == 10:
        change = delta.analyze(
            joined, visits=names, features=SIGNATURE, comparison="all", zero_denominator="missing"
        )
        wide = change.wide().drop(columns=["lesion_id", "region", "modality"])
        groups = {
            f"{early}-{late}": [f"{early}->{late}::{feature}::difference" for feature in SIGNATURE]
            for early, late in change.comparisons
        }
        tables.update(pairs=change.pairs, visits=joined)
    else:
        wide = joined
        groups = {key: [key + "::" + feature for feature in SIGNATURE] for key in names}
    tables["measurements"] = wide
    return _attach(inputs, wide, groups, tables=tables, figures=plots)


def _habitats(inputs, bins, k, method):
    raw = inputs.images["CT"]
    train = set(inputs.data.loc[inputs.data.split == "train", "patient_id"])
    development = [s for s in raw if s.metadata["patient_id"] in train]
    model = habitat.fit_cohort(
        development,
        n_clusters=k,
        method=method,
        radii=(1, 2),
        bin_count=bins,
        max_per_image=128,
        max_samples=4096,
        score_size=512,
        random_state=inputs.seed,
    )
    rows, summaries, plots, regional = [], [], {}, []
    for i, sample in enumerate(raw):
        result = habitat.apply(sample, model)
        if i == 0:
            plots["Habitat overlay"] = result.plot().figure
            plots["Local entropy"] = result.local.plot("entropy_r1").figure
        pid = sample.metadata["patient_id"]
        record = dict(patient_id=pid, **result.heterogeneity())
        if inputs.number == 11:
            regions_table = result.extract_features(bin_count=bins)
            regional.append(regions_table.features)
        for entry in result.summary.itertuples():
            record[f"H{entry.habitat}_fraction"] = entry.fraction
            record[f"H{entry.habitat}_mean"] = entry.mean_intensity
        summaries.append(result.summary)
        rows.append(record)
    features = pd.DataFrame(rows)
    groups = {f"H{i}": [f"H{i}_fraction", f"H{i}_mean"] for i in range(1, model.n_clusters + 1)}
    tables = {
        "habitat_summary": pd.concat(summaries, ignore_index=True),
        "cluster_scores": result.scores,
        "measurements": features,
    }
    if regional:
        tables["habitat_features"] = pd.concat(regional, ignore_index=True)
    if inputs.number == 12:
        groups = {"fragmentation": ["ith_score"], "composition": ["entropy", "simpson"]}
    return _attach(
        inputs, features, groups, figures=plots, fitted={"habitat": model}, tables=tables
    )


def _harmonize(inputs):
    data = inputs.data
    features = [name for name in data if name.startswith("rad_")]
    if not features:
        raise ValueError("Name the candidate imaging columns with the rad_ prefix.")
    training = data.query("split == 'train'").sort_values("patient_id")
    test = data.query("split == 'val'")
    if "calibration" in data:
        if not data.calibration.astype(str).isin(["0", "1"]).all():
            raise ValueError("Use 0/1 to mark the independent calibration subset.")
        chosen = data.calibration.astype(str) == "1"
        if not data.loc[chosen, "split"].eq("train").all():
            raise ValueError("Reserved validation patients cannot calibrate ComBat.")
        pilot = data[chosen]
    else:
        if not inputs.synthetic:
            raise ValueError("Mark independent calibration rows in the calibration column.")
        pilot = training.groupby("center", sort=False).head(12)
    remaining = data.loc[~data.patient_id.isin(pilot.patient_id)]
    if pilot.empty or remaining.empty or not len(test):
        raise ValueError("Need distinct calibration, training and evaluation cohorts.")
    model = harmonization.ComBat(
        batch="center", features=features, covariates=["age", "sex"], categorical=["sex"]
    ).fit(pilot)
    adjusted = model.transform(remaining)
    tables = {
        "harmonization": model.diagnose(test),
        "site_parameters": model.diagnostics,
        "calibration_ids": pilot[["patient_id", "center"]],
        "measurements": adjusted,
    }
    return Measurements(
        inputs,
        adjusted,
        {"image": features},
        tables,
        {"Batch PCA": model.plot(test)},
        {"combat": model},
    )


def measure(
    inputs,
    *,
    profile="original",
    bin_count=16,
    registration="identity",
    n4=False,
    rings_mm=None,
    n_clusters=3,
    habitat_method="kmeans",
):
    """Derive predeclared inputs from matched records; no outcome-driven feature ranking."""
    if not isinstance(inputs, RecipeInputs):
        raise TypeError("Use recipes.prepare first.")
    number = inputs.number
    audit = inputs.audit
    if inputs.images and audit.empty:
        audit = multimodal.audit(inputs.images)
    if not audit.empty and not audit.unit_known.all():
        raise ValueError(
            "Unknown spatial units. Review the source units in "
            "inputs.audit or multimodal.audit before physical measurement."
        )
    settings: dict[str, Any] = {}
    if number == 15:
        result = _harmonize(inputs)
        settings["method"] = "parametric"
    elif number in (13, 14):
        names = (
            ["score"] if number == 13 else [name for name in inputs.data if name.startswith("rad_")]
        )
        if not names:
            raise ValueError("High-dimensional survival inputs require rad_ predictor columns.")
        result = Measurements(inputs, inputs.data.copy(), {"image": names, "clinical": ["age"]})
    elif number in (6, 7):
        edges = (3.0,) if number == 6 else (2.0, 4.0, 6.0)
        if rings_mm is not None:
            edges = tuple(rings_mm)
        if not edges:
            raise ValueError("Specify at least one ring.")
        result = _rings(inputs, bin_count, edges)
        settings.update(rings_mm=edges, bin_count=bin_count)
    elif number in (8, 9, 10):
        result = _sequences(inputs, bin_count, registration, n4)
        settings.update(registration=registration, n4=bool(number == 9 and n4), bin_count=bin_count)
    elif number in (11, 12):
        result = _habitats(inputs, bin_count, n_clusters, habitat_method)
        settings.update(
            n_clusters=n_clusters, habitat_method=habitat_method, bin_count=bin_count, radii=[1, 2]
        )
    else:
        result = _original(inputs, profile, bin_count)
        settings.update(profile=profile, bin_count=bin_count)
    if not audit.empty:
        result.tables["image_audit"] = audit
    result.settings = settings
    return result
