"""Bounded-memory extraction with native-compatible tables and per-record resumption."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional, Union

import pandas as pd

from . import __version__, filters, image
from .filters import extract

__all__ = ["extract", "stream"]


def stream(
    samples: Union[str, Path, pd.DataFrame],
    output: Union[str, Path],
    *,
    chunk_size: int = 16,
    cache: Optional[Union[str, Path]] = None,
    preview_samples: int = 0,
    **options: Any,
) -> dict[str, Any]:
    """Measure file pairs in bounded blocks and atomically export one canonical feature CSV.

    Pass cache to reuse verified successful rows across interrupted/reordered runs.
    The matrix remains on disk. Its identifiers and QC metadata stay in memory.
    """
    if (
        type(chunk_size) is not int
        or chunk_size < 1
        or type(preview_samples) is not int
        or preview_samples < 0
    ):
        raise ValueError("Use a positive chunk_size and nonnegative preview_samples.")
    folder = Path(output).resolve()
    if folder.exists():
        raise FileExistsError(folder)
    if cache is not None and Path(cache).resolve().is_relative_to(folder):
        raise ValueError("Choose a cache outside the new output directory.")
    source = Path(samples).resolve() if isinstance(samples, (str, Path)) else None
    source_hash = filters._sha256(source) if source is not None else None
    frame = image.read_cohort(source) if source is not None else samples
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Provide a cohort CSV or a DataFrame of file pairs.")
    # Check the full set of identifiers before any block can be written.
    entries = filters._inputs(frame, options.get("roi_label", 1))
    lookup = {entry["metadata"]["sample_id"]: entry for entry in entries}
    frame = frame.assign(ID=frame.ID.astype(str)).sort_values("ID").reset_index(drop=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    records = []
    quality = []
    labels = set()
    previews: list[dict[str, object]] = []
    workflow = None
    definitions = None
    reader_versions = {}
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir()
        path = stage / "features.csv"
        with path.open("x", encoding="utf8", newline="") as stream_file:
            writer = csv.writer(stream_file)
            for start in range(0, len(frame), chunk_size):
                part = filters.extract(
                    frame.iloc[start : start + chunk_size], cache=cache, **options
                )
                diagnostics.append(part.diagnostics)
                settings = part.config["config"]
                reader_versions.update(settings["filters"]["software"])
                if workflow is None:
                    workflow = settings
                table = part.feature_table
                if table is None:
                    continue
                if definitions is None:
                    definitions = table.definitions
                    writer.writerow(["sample_id", *[f["name"] for f in definitions]])
                elif definitions != table.definitions:
                    raise ValueError("Feature definitions changed between extraction blocks.")
                for row in table.features.itertuples(index=False, name=None):
                    writer.writerow([None if pd.isna(v) else v for v in row])
                quality.extend(part.config["table"]["quality"])
                for record in part.config["records"]:
                    records.append(record)
                    labels.add(record["roi_label"])
                    if len(previews) < preview_samples:
                        (stage / "preview").mkdir(exist_ok=True)
                        entry = lookup[record["metadata"]["sample_id"]]
                        previews.append(
                            filters._preview(
                                entry,
                                stage / "preview" / f"sample-{len(previews):03}.png",
                                options.get("max_header_drift_mm", 0.0),
                            )
                        )
        if source is not None and source_hash != filters._sha256(source):
            raise ValueError("Cohort changed during extraction.")
        if workflow is None:
            raise ValueError("An empty cohort has no extraction settings.")
        workflow["filters"]["software"] = reader_versions
        workflow["filters"].pop("roi_label", None)
        if len(labels) == 1:
            workflow["filters"]["roi_label"] = next(iter(labels))
        details = pd.concat(diagnostics, ignore_index=True)
        details.to_csv(stage / "diagnostics.csv", index=False)
        details.loc[~details.ok].to_csv(stage / "failures.csv", index=False)
        if definitions:
            metadata = [item["metadata"] for item in records]
            pd.DataFrame(metadata).to_csv(stage / "metadata.csv", index=False)
            manifest = dict(
                format="radiomics.feature-table",
                schema_version=1,
                samples=metadata,
                features=definitions,
                quality=quality,
                csv_null_value="",
                table_sha256=filters._sha256(path),
                effective_parameters=dict(
                    workflow=workflow, implementation_sha256=part.config["implementation_sha256"]
                ),
            )
            (stage / "features.csv.manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf8"
            )
        else:
            path.unlink()
        summary = dict(
            schema="radiomics.filtered.v1",
            package_version=__version__,
            cohort_sha256=source_hash,
            implementation_sha256=part.config["implementation_sha256"],
            n_input=len(frame),
            n_included=len(records),
            n_excluded=len(frame) - len(records),
            failed_samples=len(frame) - len(records),
            feature_count=len(definitions or []),
            cache_hits=int(details["cache_hit"].eq(True).sum()) if "cache_hit" in details else 0,
            effective_config=workflow,
            previews=previews,
            records=records,
            status="complete" if len(frame) == len(records) else "partial" if records else "empty",
        )
        (stage / "provenance.json").write_text(
            json.dumps(summary, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        if folder.exists():
            raise FileExistsError(folder)
        stage.rename(folder)
    return summary
