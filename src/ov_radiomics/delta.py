"""Explicit longitudinal pairing across ordered visits with native Delta computations."""

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Optional, Union

import pandas as pd

from . import research
from ._native_common import numeric_buffer, string_value
from ._types import FeatureTable

KEYS = ("patient_id", "lesion_id", "modality", "region")


@dataclass
class LongitudinalResult:
    features: pd.DataFrame
    pairs: pd.DataFrame
    comparisons: dict[tuple[str, str], research.ResearchResult]

    def wide(self) -> pd.DataFrame:
        """Join visits by exact lesion keys, excluding the opaque output record ID."""
        parts = []
        for (before, after), result in self.comparisons.items():
            frame = result.features.drop(columns="ID")
            frame.index = pd.MultiIndex.from_frame(result.table.metadata[list(KEYS)])
            parts.append(frame.add_prefix(f"{before}->{after}::"))
        combined = pd.concat(parts, axis=1, verify_integrity=True)
        return combined.reset_index()


def analyze(
    data: Union[FeatureTable, pd.DataFrame],
    *,
    visits: Iterable[object],
    features: Optional[Iterable[str]] = None,
    comparison: str = "baseline",
    zero_denominator="error",
    sample="sample_id",
    patient="patient_id",
    lesion="lesion_id",
    modality="modality",
    region="region",
    time="timepoint",
    center="center",
) -> LongitudinalResult:
    """Measure paired differences, ratios and fractional changes without positional matching.

    Every declared patient/lesion/region/modality must have exactly one row at
    every requested timepoint. Additional visits must be explicitly subset first.
    """
    if isinstance(visits, str) or comparison not in ("baseline", "adjacent", "all"):
        raise ValueError("Supply an ordered visit sequence and baseline, adjacent or all.")
    ordered = [string_value(v) for v in visits]
    if len(ordered) < 2 or len(set(ordered)) != len(ordered) or not all(ordered):
        raise ValueError("Provide at least two distinct nonempty visits.")
    params = {}
    if isinstance(data, FeatureTable):
        metadata = data.metadata
        values = data.features.drop(columns="ID")
        fields = list(values) if features is None else list(features)
        params = data.effective_parameters
        definitions = {f["name"]: f for f in data.definitions}
        frame = pd.concat([metadata, values], axis=1)
    else:
        if (
            not isinstance(data, pd.DataFrame)
            or not data.columns.is_unique
            or isinstance(features, str)
        ):
            raise ValueError("Supply a table and explicitly named numeric features.")
        mapping = dict(
            sample_id=sample,
            patient_id=patient,
            lesion_id=lesion,
            modality=modality,
            region=region,
            timepoint=time,
        )
        if center is not None and center in data:
            mapping["center"] = center
        if "slide_id" in data:
            mapping["slide_id"] = "slide_id"
        fields = list(features or ())
        if (
            len(set(mapping.values())) != len(mapping)
            or set(mapping.values()) & set(fields)
            or not set(mapping.values()).union(fields).issubset(data)
        ):
            raise ValueError("Specify unique pairing fields and separate numeric features.")
        frame = data[[*mapping.values(), *fields]].rename(
            columns={v: k for k, v in mapping.items()}
        )
        metadata = frame[list(mapping)]
        definitions = {
            f: dict(name=f, definition="User-supplied paired measurement", unit=None)
            for f in fields
        }
    if not fields or len(set(fields)) != len(fields) or not set(fields) <= set(definitions):
        raise ValueError("Choose distinct, available numeric features.")
    metadata = metadata.apply(lambda col: col.map(string_value))
    required = ["sample_id", *KEYS, "timepoint"]
    if (
        metadata[required].isna().any().any()
        or metadata.sample_id.duplicated().any()
        or set(metadata.timepoint) != set(ordered)
    ):
        raise ValueError("Missing or extra visits, missing keys or duplicate sample IDs.")
    if comparison == "baseline":
        intervals = [(ordered[0], v) for v in ordered[1:]]
    elif comparison == "all":
        intervals = list(combinations(ordered, 2))
    else:
        intervals = list(zip(ordered, ordered[1:]))
    if isinstance(data, FeatureTable) and features is not None:
        params = dict(params, selected_features=fields)
    comparisons, blocks = {}, []
    pairs: list[dict[str, object]] = []
    for first, last in intervals:
        take = metadata.timepoint.isin([first, last])
        table = FeatureTable(
            dict(
                samples=metadata.loc[take].to_dict("records"),
                features=[definitions[f] for f in fields],
                data=numeric_buffer(
                    frame.loc[take, fields].to_numpy(dtype=float, na_value=float("nan"))
                ),
                effective_parameters=params,
                quality=[],
            )
        )
        result = research.delta(
            table, baseline=first, followup=last, zero_denominator=zero_denominator
        )
        comparisons[(first, last)] = result
        block = pd.concat([result.table.metadata[list(KEYS)], result.features], axis=1)
        blocks.append(block.assign(baseline=first, followup=last))
        pairs.extend(dict(baseline=first, followup=last, **row) for row in result.provenance)
    output = pd.concat(blocks, ignore_index=True)
    output.attrs["delta"] = json.dumps(
        dict(visits=ordered, comparison=comparison, zero_denominator=zero_denominator)
    )
    return LongitudinalResult(output, pd.DataFrame(pairs), comparisons)
