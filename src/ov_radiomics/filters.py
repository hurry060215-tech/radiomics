"""Extract 3D Original and filtered feature tables with the native texture engine."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, image, mask
from ._backend import resolve_backend
from ._filter_images import PROFILES, channel_plan, filter_versions, filtered_images
from ._native_common import array_features_typed_or_json, encode_json, numeric_buffer
from ._preparation import prepare_sample
from ._types import FeatureTable, ImageSample
from ._validation import unique_ids

_UNITS_MM = {"millimeter": 1.0, "meter": 1000.0, "micron": 0.001}
_SHAPE_UNITS = {
    "Elongation": "1",
    "Flatness": "1",
    "Sphericity": "1",
    "SurfaceArea": "mm2",
    "MeshVolume": "mm3",
    "VoxelVolume": "mm3",
    "SurfaceVolumeRatio": "1/mm",
}


def _sha256(path):
    path = Path(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if path.suffix.lower() in (".mhd", ".nrrd"):
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    break
                field, sep, value = line.partition(b"=" if path.suffix.lower() == ".mhd" else b":")
                if sep and field.strip().lower() in (b"elementdatafile", b"data file", b"datafile"):
                    name = value.strip().decode("utf8")
                    if name.upper() == "LOCAL":
                        break
                    if name.upper().startswith("LIST") or "%" in name:
                        raise ValueError("Detached image stacks require a single raw payload.")
                    with (path.parent / name).open("rb") as raw:
                        for block in iter(lambda: raw.read(1024 * 1024), b""):
                            digest.update(block)
                    break
    return digest.hexdigest()


def _load_pair(metadata, paths, max_header_drift_mm):
    if all(str(p).lower().endswith((".nii", ".nii.gz")) for p in paths.values()):
        return ImageSample._from_nifti(metadata, paths["image"], paths["mask"], max_header_drift_mm)
    from .io import read_image, read_mask

    volume = read_image(paths["image"])
    labels, drift, corrected = align_mask(volume, read_mask(paths["mask"]), max_header_drift_mm)
    return ImageSample(metadata, volume, labels), drift, corrected


def _check_tolerance(limit):
    if (
        isinstance(limit, bool)
        or not isinstance(limit, Real)
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("max_header_drift_mm must be nonnegative and finite.")


def align_mask(volume, labels, max_header_drift_mm=0.0):
    """Audit all outer corners and optionally correct verified header rounding.

    Return the mask, maximum physical displacement (mm), and resampling flag.
    Native tolerance remains the default. Explicit nearest-neighbor correction
    must preserve every label and stay below half the smallest voxel spacing.
    """
    _check_tolerance(max_header_drift_mm)
    drift, resample = resolve_backend("rust").header_alignment(
        encode_json(volume.geometry), encode_json(labels.geometry), max_header_drift_mm
    )
    if not resample:
        return labels, drift, False
    corrected = mask.resample_like(labels, volume)
    if not np.array_equal(corrected.array, labels.array):
        raise ValueError("Header correction would change ROI labels. Review registration.")
    return corrected, drift, True


def _discretization(width, count):
    if (width is None) == (count is None):
        raise ValueError("Specify exactly one of bin_width or bin_count.")
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("bin_count must be a positive integer.")
        return dict(method="fixed_count", count=int(count))
    if (
        isinstance(width, bool)
        or not isinstance(width, Real)
        or not np.isfinite(width)
        or width <= 0
    ):
        raise ValueError("bin_width must be positive and finite.")
    return dict(method="fixed_width", width=float(width))


def _inputs(samples, roi_label):
    if isinstance(samples, ImageSample):
        return [dict(metadata=samples.metadata, sample=samples, label=roi_label)]
    if isinstance(samples, (str, Path)):
        samples = image.read_cohort(samples)
    if not isinstance(samples, pd.DataFrame) or samples.empty:
        raise ValueError("Supply an ImageSample, nonempty cohort DataFrame or cohort CSV path.")
    if not {"ID", "patient_id", "image", "mask"} <= set(samples.columns):
        raise ValueError("A cohort needs ID, patient_id, image and mask columns.")
    unique_ids(samples)
    normalized = samples["ID"].astype(str)
    patients = samples["patient_id"]
    if (
        normalized.duplicated().any()
        or normalized.str.strip().eq("").any()
        or patients.isna().any()
        or patients.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Sample IDs must be unique strings and patient IDs must be complete.")
    entries = []
    for row in samples.to_dict("records"):
        metadata = dict(sample_id=str(row["ID"]), patient_id=str(row["patient_id"]))
        for field in ("slide_id", "lesion_id", "modality", "region", "timepoint", "center"):
            if pd.notna(row.get(field)):
                metadata[field] = str(row[field])
        entries.append(
            dict(
                metadata=metadata,
                label=image._sample_roi_label(row, roi_label),
                paths=dict(image=Path(row["image"]), mask=Path(row["mask"])),
            )
        )
    return sorted(entries, key=lambda entry: entry["metadata"]["sample_id"])


def _roi_crop(selected, volume):
    bounds = []
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(selected.any(axis=other))
        bounds.append(slice(occupied[0], occupied[-1] + 1))
    geometry = volume.geometry
    affine = volume.affine
    geometry["shape"] = [int(b.stop - b.start) for b in reversed(bounds)]
    affine[:3, 3] += affine[:3, :3] @ [b.start for b in reversed(bounds)]
    geometry["affine"] = affine.tolist()
    return tuple(bounds), geometry


def _extract_sample(sample, label, workflow):
    if workflow["preparation"]:
        sample = prepare_sample(sample, label, workflow["preparation"])
    volume = sample.image
    geometry = volume.geometry
    if geometry["ndim"] != 3 or geometry["unit"] not in _UNITS_MM:
        raise ValueError("Filtered profiles require a 3D image with known spatial units.")
    values = volume.array
    if not np.isfinite(values).all():
        raise ValueError("Filter input must be finite across the entire image.")
    native_config = dict(workflow["extraction"], profile="python_original_v1")
    # Native Original checks the physical geometry, ROI and discretization and
    # measures morphology exactly once, even when many channels are requested.
    original = sample.extract(native_config, roi_label=label)
    features = original.features.set_index("ID").iloc[0].to_dict()
    if len(features) != 107:
        raise RuntimeError("Incomplete native Original profile.")
    spacing = np.linalg.norm(volume.affine[:3, :3], axis=0) * _UNITS_MM[geometry["unit"]]
    channels = workflow["filters"]["channels"]
    if channels:
        labels = sample.mask.array
        selected = labels == label
        crop, cropped_geometry = _roi_crop(selected, volume)
        cropped_mask = np.ascontiguousarray(labels[crop], dtype=np.uint32)
        native_config["profile"] = "python_original93_v1"
        for name, transformed in filtered_images(values, selected, spacing, channels):
            # Filter the whole image, then measure only the tight ROI box. A
            # pre-filter crop would change padding, extrema and edge responses.
            row = array_features_typed_or_json(
                np.ascontiguousarray(transformed[crop], dtype=np.float64),
                cropped_mask,
                image_geometry=cropped_geometry,
                mask_geometry=cropped_geometry,
                config=native_config,
                roi_label=label,
            )
            if len(row) != 93:
                raise RuntimeError(f"Incomplete native intensity/texture profile for {name}.")
            for key, value in row.items():
                number = float(value) if value is not None else np.nan
                features[name + "_" + key.removeprefix("original_")] = (
                    number if np.isfinite(number) else np.nan
                )
    return features, geometry


def _definition(name):
    channel, metric = name.split("_", 1)
    unit = None
    if metric.startswith("shape_"):
        unit = _SHAPE_UNITS.get(metric.removeprefix("shape_"), "mm")
    if channel == "original":
        definition = "python_original_v1 explicit Original subset; see features-native.md"
    else:
        definition = f"python_original93_v1 on {channel}; see user-guide/filters.md"
    return dict(name=name, definition=definition, unit=unit)


def _assemble(records, diagnostics, workflow):
    successful = [record for record in records if record is not None]
    implementation = resolve_backend("rust").IMPLEMENTATION_SHA256
    frame = pd.DataFrame([record.pop("features") for record in successful])
    frame.index = [record["metadata"]["sample_id"] for record in successful]
    table = None
    if successful:
        labels = {record["roi_label"] for record in successful}
        if len(labels) == 1:
            workflow["filters"]["roi_label"] = labels.pop()
        quality = [
            dict(
                code="undefined_feature",
                message=f"{frame.columns[j]} is undefined",
                severity="warning",
                sample_id=frame.index[i],
            )
            for i, j in np.argwhere(frame.isna().to_numpy())
        ]
        table = FeatureTable(
            dict(
                samples=[record["metadata"] for record in successful],
                data=numeric_buffer(frame),
                features=[_definition(column) for column in frame.columns],
                effective_parameters=dict(workflow=workflow, implementation_sha256=implementation),
                quality=quality,
            )
        ).to_dict()
    n, kept = len(records), len(successful)
    config = dict(
        status="empty" if not kept else ("complete" if kept == n else "partial"),
        n_input=n,
        n_included=kept,
        n_excluded=n - kept,
        implementation_sha256=implementation,
        config=workflow,
        records=successful,
        table=table,
    )
    all_rows = frame.reindex([detail["ID"] for detail in diagnostics])
    return image.ExtractionResult(
        all_rows.rename_axis("ID").reset_index(), pd.DataFrame(diagnostics), config
    )


def extract(
    samples,
    *,
    profile="standard",
    bin_width=None,
    bin_count=None,
    roi_label=1,
    sigmas=(1.0, 2.0, 3.0),
    wavelet="coif1",
    levels=1,
    voxel_array_shift=0.0,
    preparation=(),
    max_header_drift_mm=0.0,
    n_jobs=1,
    on_error="raise",
    cache=None,
):
    """Extract filtered 3D features from an ImageSample, cohort frame or cohort CSV.

    Supply one discretization, e.g. bin_width=25. The standard profile includes
    107 Original features and 93 on each of eight wavelet and three LoG images.
    Sigma and gradient calculations use millimeters. A row's roi_label takes
    precedence. In record mode, diagnostics retain failed IDs and only complete
    cases enter the canonical feature_table. No clinical outcomes are read.
    """
    label = image._parse_roi_label(roi_label)
    _check_tolerance(max_header_drift_mm)
    if label is None:
        raise ValueError("Specify a positive roi_label.")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer.")
    if on_error not in ("raise", "record"):
        raise ValueError("Use on_error='raise' or 'record'.")
    if not isinstance(preparation, (tuple, list)) or not all(
        isinstance(step, dict) for step in preparation
    ):
        raise ValueError("preparation must be a list of preprocessing operations.")
    if (
        isinstance(voxel_array_shift, bool)
        or not isinstance(voxel_array_shift, Real)
        or not np.isfinite(voxel_array_shift)
    ):
        raise ValueError("voxel_array_shift must be finite.")
    bins = _discretization(bin_width, bin_count)
    channels = channel_plan(profile, sigmas, wavelet, levels)
    workflow = dict(
        extraction=dict(
            profile="filtered_v1" if channels else "python_original_v1",
            discretization=bins,
            aggregation="direction_mean",
            gldm_alpha=0,
            voxel_array_shift=float(voxel_array_shift),
        ),
        labels=[label],
        preparation=list(preparation),
        filters=dict(
            profile=profile,
            channel_names=["original", *channels],
            channels=channels,
            software=filter_versions(channels),
            max_header_drift_mm=float(max_header_drift_mm),
        ),
    )
    entries = _inputs(samples, label)
    if any(
        not str(p).lower().endswith((".nii", ".nii.gz"))
        for e in entries
        for p in e.get("paths", {}).values()
    ):
        from .io import _sitk

        workflow["filters"]["software"]["SimpleITK"] = _sitk().Version_VersionString()
    storage = None
    if cache is not None:
        from ._measurement_cache import MeasurementCache

        if isinstance(samples, ImageSample):
            raise ValueError("A content cache requires file-backed images and masks.")
        storage = MeasurementCache(cache, workflow)

    def run(entry):
        metadata = entry["metadata"]
        detail = dict(ID=metadata["sample_id"], patient_id=metadata["patient_id"])
        try:
            paths = entry.get("paths", {})
            hashes = {key: _sha256(path) for key, path in paths.items()}
            if storage is not None:
                key = storage.key(metadata, entry["label"], hashes)
                cached = storage.load(key)
                detail["cache_hit"] = cached is not None
                if cached is not None:
                    if any(_sha256(p) != hashes[k] for k, p in paths.items()):
                        raise ValueError("Input changed during cache lookup.")
                    return cached, dict(
                        detail,
                        ok=True,
                        error="",
                        header_drift_mm=cached["header_drift_mm"],
                        mask_resampled=cached["mask_resampled"],
                    )
            if paths:
                sample, drift, resampled = _load_pair(metadata, paths, max_header_drift_mm)
            else:
                sample = entry["sample"]
                _, drift, resampled = align_mask(sample.image, sample.mask)
            detail.update(header_drift_mm=drift, mask_resampled=resampled)
            features, geometry = _extract_sample(sample, entry["label"], workflow)
            if any(_sha256(path) != hashes[key] for key, path in paths.items()):
                raise ValueError("Image or mask changed during extraction.")
            record = dict(
                metadata=sample.metadata,
                roi_label=entry["label"],
                header_drift_mm=drift,
                mask_resampled=resampled,
                input_sha256=hashes,
                geometry=geometry,
                features=features,
            )
            if storage is not None:
                storage.store(key, record)
            return record, dict(detail, ok=True, error="")
        except (ValueError, RuntimeError, OSError, ArithmeticError) as exc:
            if on_error == "raise":
                raise RuntimeError(f"Extraction failed for {detail['ID']}: {exc}") from exc
            return None, dict(detail, ok=False, error=str(exc))

    if n_jobs == 1 or len(entries) == 1:
        rows = [run(entry) for entry in entries]
    else:
        with ThreadPoolExecutor(max_workers=min(int(n_jobs), len(entries))) as workers:
            rows = list(workers.map(run, entries))
    records, diagnostics = zip(*rows)
    return _assemble(records, diagnostics, workflow)


def _preview(entry, path, max_header_drift_mm):
    from matplotlib.figure import Figure

    sample, _, _ = _load_pair(entry["metadata"], entry["paths"], max_header_drift_mm)
    values = sample.image.array
    selected = sample.mask.array == entry["label"]
    z = int(selected.sum(axis=(1, 2)).argmax())
    figure = Figure(figsize=(7, 3.8), constrained_layout=True)
    left, right = figure.subplots(1, 2)
    for axis in (left, right):
        axis.imshow(values[z], cmap="gray", origin="lower")
        axis.set_axis_off()
    right.imshow(
        np.ma.masked_where(~selected[z], selected[z]),
        cmap="autumn",
        alpha=0.3,
        origin="lower",
        vmin=0,
        vmax=2,
    )
    if not selected[z].all():
        right.contour(selected[z].astype(float), levels=[0.5], colors=["#ff7043"])
    left.set_title(f"Input image · z = {z}")
    right.set_title(f"ROI · label {entry['label']}")
    figure.savefig(path, dpi=135)
    return dict(sample_id=entry["metadata"]["sample_id"], path="preview/" + path.name, z=z)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="standard")
    bins = parser.add_mutually_exclusive_group(required=True)
    bins.add_argument("--bin-width", type=float)
    bins.add_argument("--bin-count", type=int)
    parser.add_argument("--labels", "--roi-label", type=int, default=1)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--wavelet", default="coif1")
    parser.add_argument("--levels", type=int, default=1)
    parser.add_argument("--voxel-array-shift", type=float, default=0.0)
    parser.add_argument("--preparation", type=json.loads, default=[])
    parser.add_argument("--max-header-drift-mm", type=float, default=0.0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--preview-samples", type=int, default=3)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--chunk-size", type=int, help="Stream measurements in bounded row blocks")
    args = parser.parse_args(argv)
    if args.preview_samples < 0:
        parser.error("--preview-samples must be nonnegative.")
    output = args.output.resolve()
    if output.exists():
        parser.error("Output exists. Choose a new directory.")
    digest = _sha256(args.cohort)
    samples = image.read_cohort(args.cohort)
    options = dict(
        profile=args.profile,
        bin_width=args.bin_width,
        bin_count=args.bin_count,
        roi_label=args.labels,
        sigmas=args.sigmas,
        wavelet=args.wavelet,
        levels=args.levels,
        voxel_array_shift=args.voxel_array_shift,
        preparation=args.preparation,
        max_header_drift_mm=args.max_header_drift_mm,
        n_jobs=args.n_jobs,
        on_error="record",
        cache=args.cache,
    )
    if args.chunk_size is not None:
        from .features import stream

        summary = stream(
            args.cohort,
            output,
            chunk_size=args.chunk_size,
            preview_samples=args.preview_samples,
            **options,
        )
        print(f"Included {summary['n_included']}/{summary['n_input']} samples.")
        return 2 if summary["n_excluded"] else 0
    result = extract(samples, **options)
    if digest != _sha256(args.cohort):
        raise ValueError("Cohort changed during extraction.")
    output.mkdir(parents=True, exist_ok=False)
    result.diagnostics.to_csv(output / "diagnostics.csv", index=False)
    failed = result.diagnostics.loc[~result.diagnostics.ok]
    failed.to_csv(output / "failures.csv", index=False)
    table = result.feature_table
    previews = []
    if table is not None:
        table.save(output / "features.csv")
        table.metadata.to_csv(output / "metadata.csv", index=False)
        table.metadata.to_csv(output / "features-metadata.csv", index=False)
        if args.preview_samples:
            entries = {e["metadata"]["sample_id"]: e for e in _inputs(samples, args.labels)}
            (output / "preview").mkdir()
            for i, record in enumerate(result.config["records"][: args.preview_samples]):
                entry = entries[record["metadata"]["sample_id"]]
                previews.append(
                    _preview(
                        entry, output / "preview" / f"sample-{i:03}.png", args.max_header_drift_mm
                    )
                )
    provenance = {k: v for k, v in result.config.items() if k not in ("table", "config")}
    provenance.update(
        schema="radiomics.filtered.v1",
        package_version=__version__,
        cohort_sha256=digest,
        effective_config=result.config["config"],
        feature_scope=args.profile,
        feature_count=0 if table is None else len(table.definitions),
        previews=previews,
        failed_samples=len(failed),
    )
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )
    print(
        f"Included {provenance['n_included']}/{provenance['n_input']} samples, "
        f"{provenance['feature_count']} features, {len(failed)} failures."
    )
    return 2 if len(failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
