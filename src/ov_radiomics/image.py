"""Native image workflows and optional SimpleITK / PyRadiomics adapters."""

import hashlib
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Union

import numpy as np
import pandas as pd

from ._validation import unique_ids


def _sitk():
    try:
        import SimpleITK

        return SimpleITK
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[image] to read medical images.") from exc


def _parse_roi_label(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("roi_label must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("roi_label must be an integer.") from exc
    if isinstance(value, (float, np.floating)) and value != parsed:
        raise ValueError("roi_label must be an integer, without truncation.")
    if not 1 <= parsed <= np.iinfo(np.uint32).max:
        raise ValueError("roi_label must be a positive uint32 label; 0 is background.")
    return parsed


def _sample_roi_label(row, default):
    value = row.get("roi_label")
    return default if value is None or pd.isna(value) else _parse_roi_label(value)


def match_images(
    root: Union[str, Path], image_dir: str = "images", mask_dir: str = "masks"
) -> pd.DataFrame:
    """Pair .nii/.nii.gz files by exact filename. IDs retain the filename."""
    root = Path(root)

    def files(directory):
        folder = root / directory
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        return {
            p.name: p.resolve()
            for p in folder.iterdir()
            if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))
        }

    images, masks = files(image_dir), files(mask_dir)
    if not images or images.keys() != masks.keys():
        raise ValueError(
            "Image/mask names differ or are empty. Missing masks:"
            f" {sorted(images.keys() - masks.keys())}; missing images:"
            f" {sorted(masks.keys() - images.keys())}"
        )
    return pd.DataFrame(
        [{"ID": key, "image": str(images[key]), "mask": str(masks[key])} for key in sorted(images)]
    )


def _qc_pair(row, label, sitk, tolerance):
    if sitk is None:
        from .mask import read_nifti as read_mask

        image, mask = read_nifti(row["image"]), read_mask(row["mask"])
        first, second = image.geometry, mask.geometry
        if first["ndim"] != second["ndim"]:
            raise ValueError("Image/mask dimensions differ.")
        mismatch = ["Unit"] if first["unit"] != second["unit"] else []
        if first["shape"] != second["shape"]:
            mismatch.append("Size")
        if not np.allclose(image.affine[:3, :3], mask.affine[:3, :3], atol=tolerance, rtol=0):
            mismatch.append("AffineAxes")
        if not np.allclose(image.affine[:3, 3], mask.affine[:3, 3], atol=tolerance, rtol=0):
            mismatch.append("Origin")
        return int(np.count_nonzero(mask.array == label)), mismatch

    image, mask = sitk.ReadImage(str(row["image"])), sitk.ReadImage(str(row["mask"]))
    if image.GetDimension() != mask.GetDimension():
        raise ValueError("Image/mask dimensions differ.")
    mismatch = []
    for name in ("Size", "Spacing", "Origin", "Direction"):
        a, b = getattr(image, "Get" + name)(), getattr(mask, "Get" + name)()
        equal = a == b if name == "Size" else np.allclose(a, b, atol=tolerance, rtol=0)
        if not equal:
            mismatch.append(name)
    return int(np.count_nonzero(sitk.GetArrayViewFromImage(mask) == label)), mismatch


def check_images(
    samples: pd.DataFrame,
    roi_label: int = 1,
    geometry_tolerance: float = 1e-6,
    *,
    backend: str = "rust",
) -> pd.DataFrame:
    """Inspect each NIfTI pair without modifying inputs or resampling labels.

    Native checks compare RAS affine entries in the declared spatial unit.
    The optional Python path compares SimpleITK size, spacing, origin and direction.
    This preflight never overrides the extraction engine's physical-grid checks.
    """
    from ._backend import resolve_backend

    unique_ids(samples)
    roi_label = _parse_roi_label(roi_label)
    if not np.isfinite(geometry_tolerance) or geometry_tolerance < 0:
        raise ValueError("geometry_tolerance must be finite and nonnegative.")
    if backend == "python":
        sitk = _sitk()
    else:
        resolve_backend(backend)
        sitk = None
    rows = []
    for row in samples.to_dict("records"):
        result = {"ID": row["ID"], "ok": False, "error": ""}
        try:
            count, mismatch = _qc_pair(
                row, _sample_roi_label(row, roi_label), sitk, geometry_tolerance
            )
            result.update(roi_voxels=count, geometry_mismatch=",".join(mismatch))
            if count == 0:
                raise ValueError("Requested ROI is empty or absent.")
            if mismatch:
                raise ValueError("Geometry mismatch: " + ", ".join(mismatch))
            result["ok"] = True
        except Exception as exc:
            result["error"] = str(exc)
        rows.append(result)
    return pd.DataFrame(rows)


@dataclass
class ExtractionResult:
    features: pd.DataFrame
    diagnostics: pd.DataFrame
    config: dict

    @property
    def feature_table(self):
        """Canonical native FeatureTable, or None for an explicit empty batch."""
        if "implementation_sha256" not in self.config:
            raise ValueError(
                "The legacy reference result has no canonical native FeatureTable; convert"
                " externally supplied columns explicitly."
            )
        from copy import deepcopy

        from ._types import FeatureTable

        table = self.config.get("table")
        return None if table is None else FeatureTable._from_native(deepcopy(table))

    @property
    def cache_summary(self):
        from copy import deepcopy

        return deepcopy(self.config.get("cache_summary"))

    def save(self, directory, *, overwrite=False):
        path = Path(directory)
        names = ("features.csv", "diagnostics.csv", "config.json")
        if not overwrite and any((path / name).exists() for name in names):
            raise FileExistsError(
                "Extraction output exists; choose a new directory or pass overwrite=True."
            )
        path.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "x"
        with (path / "features.csv").open(mode, encoding="utf-8", newline="") as handle:
            self.features.to_csv(handle, index=False)
        with (path / "diagnostics.csv").open(mode, encoding="utf-8", newline="") as handle:
            self.diagnostics.to_csv(handle, index=False)
        with (path / "config.json").open(mode, encoding="utf-8") as handle:
            json.dump(self.config, handle, indent=2, default=str)


def extract(
    samples,
    params=None,
    roi_label=None,
    correct_mask=False,
    n_jobs=1,
    on_error="raise",
    backend="rust",
    profile=None,
    bin_width=None,
    bin_count=None,
    cache=None,
    threads=1,
) -> ExtractionResult:
    """Extract ROI features with a native JSON config or PyRadiomics parameters.

    The default Rust backend needs a native params configuration or one
    explicit bin_count or bin_width. Use backend="python" for PyRadiomics YAML.
    Native extraction uses the configured labels, or label 1 without a config.
    An explicit roi_label must agree with the config. A row's roi_label overrides
    the global selection. Legacy Python extraction defaults to label 1.
    Explicit correct_mask overrides the backend setting. No implicit disk cache.
    on_error='record' keeps failed IDs in diagnostics and features (NaN values).
    Native threads controls a local per-sample feature pool. When threads > 1,
    n_jobs * threads must fit the available logical CPU budget. The default
    threads=1 preserves the existing outer n_jobs behavior.
    """
    if backend in ("rust", "auto"):
        return _extract_native(
            samples,
            params,
            roi_label,
            correct_mask,
            n_jobs,
            on_error,
            profile,
            bin_width,
            bin_count,
            cache,
            threads,
        )
    if backend != "python":
        raise ValueError("backend must be python, rust, or auto.")
    roi_label = 1 if roi_label is None else _parse_roi_label(roi_label)
    if threads != 1:
        raise ValueError('threads is a native option; use backend="rust".')
    if profile is not None or bin_width is not None or bin_count is not None or cache is not None:
        raise ValueError(
            'profile/bin_width/bin_count/cache are native options; use backend="rust" or configure'
            " the explicit Python params."
        )
    unique_ids(samples)
    if on_error not in ("raise", "record") or samples.empty:
        raise ValueError("Use nonempty samples and on_error='raise' or 'record'.")
    try:
        import radiomics
        from radiomics.featureextractor import RadiomicsFeatureExtractor
    except ImportError as exc:
        raise ImportError("Install ov-radiomics[image] for extraction.") from exc
    import copy

    if isinstance(params, (str, Path)):
        load_yaml: Callable[[str], object] = import_module("yaml").safe_load
        config = load_yaml(Path(params).read_text(encoding="utf-8"))
    else:
        config = copy.deepcopy(params)
    template = (
        RadiomicsFeatureExtractor(config, correctMask=correct_mask)
        if config is not None
        else RadiomicsFeatureExtractor(correctMask=correct_mask)
    )
    effective = {
        "setting": template.settings,
        "imageType": template.enabledImagetypes,
        "featureClass": template.enabledFeatures,
    }

    def one(row):
        features, diagnostic = {"ID": row["ID"]}, {"ID": row["ID"], "ok": False}
        try:
            qc = check_images(pd.DataFrame([row]), roi_label=roi_label, backend="python").iloc[0]
            if not qc["ok"] and not (
                correct_mask and str(qc["error"]).startswith("Geometry mismatch:")
            ):
                raise ValueError(qc["error"])
            extractor = RadiomicsFeatureExtractor(copy.deepcopy(effective))
            output = extractor.execute(
                str(row["image"]), str(row["mask"]), label=_sample_roi_label(row, roi_label)
            )
            for key, value in output.items():
                if key.startswith("diagnostics_"):
                    diagnostic[key] = str(value)
                else:
                    features[key] = float(value)
            diagnostic.update(ok=True, error="")
        except Exception as exc:
            if on_error == "raise":
                raise RuntimeError(f"Extraction failed for {row['ID']}: {exc}") from exc
            diagnostic["error"] = str(exc)
        return features, diagnostic

    records = samples.to_dict("records")
    if n_jobs == 1:
        results = [one(row) for row in records]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:
            raise ImportError("Parallel Python extraction needs joblib or n_jobs=1.") from exc
        results = Parallel(n_jobs=n_jobs)(delayed(one)(row) for row in records)
    config_out = {
        "effective": effective,
        "pyradiomics_version": radiomics.__version__,
        "simpleitk_version": _sitk().Version_VersionString(),
        "roi_label": roi_label,
        "samples": samples.to_dict("records"),
    }
    config_out["parameter_sha256"] = hashlib.sha256(
        json.dumps(effective, sort_keys=True, default=str).encode()
    ).hexdigest()
    return ExtractionResult(
        pd.DataFrame([r[0] for r in results]), pd.DataFrame([r[1] for r in results]), config_out
    )


def read_cohort(path: Union[str, Path]) -> pd.DataFrame:
    """Read native cohort CSV: sample_id/patient_id/image/mask are required.

    Paths are relative to the CSV. Output ID is the sample identifier; repeated
    patient_id is preserved. Optional metadata stays outside numerical features.
    """
    from ._backend import resolve_backend

    native = resolve_backend("rust")
    records = json.loads(native.read_cohort(str(Path(path).resolve())))
    return pd.DataFrame(
        [
            dict(
                ID=row["metadata"]["sample_id"],
                **{k: v for k, v in row["metadata"].items() if k != "sample_id"},
                image=row["image"],
                mask=row["mask"],
                organ_mask=row["organ_mask"],
                roi_label=row.get("roi_label"),
            )
            for row in records
        ]
    )


def _extract_native(
    samples,
    params,
    roi_label,
    correct_mask,
    n_jobs,
    on_error,
    profile,
    bin_width,
    bin_count,
    cache,
    threads,
):
    import copy

    from ._backend import resolve_backend

    unique_ids(samples)
    if params is not None and (bin_width is not None or bin_count is not None):
        raise ValueError(
            "Choose a complete native params configuration or bin_width/bin_count keywords."
        )
    if samples.empty or on_error not in ("raise", "record"):
        raise ValueError("Use nonempty samples and on_error=raise or record.")
    if correct_mask:
        raise ValueError(
            "Native extraction requires explicit image/mask alignment; resample the mask"
            " explicitly."
        )
    roi_label = _parse_roi_label(roi_label)
    if isinstance(params, (str, Path)):
        try:
            config = json.loads(Path(params).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                'Supply ExtractConfig JSON or use backend="python" for PyRadiomics YAML.'
            ) from exc
    elif params is None:
        if (bin_width is None) == (bin_count is None):
            raise ValueError(
                "Native extraction requires exactly one explicit bin_width or bin_count."
            )
        discretization = (
            {"method": "fixed_width", "width": bin_width}
            if bin_width is not None
            else {"method": "fixed_count", "count": bin_count}
        )
        config = dict(
            extraction=dict(
                profile=profile or "python_golden_v1",
                discretization=discretization,
                aggregation="direction_mean",
                gldm_alpha=0,
                voxel_array_shift=0.0,
            ),
            labels=[1 if roi_label is None else roi_label],
            preparation=[],
        )
    else:
        if bin_width is not None or bin_count is not None:
            raise ValueError(
                "Choose a complete native params configuration or bin_width/bin_count keywords."
            )
        config = copy.deepcopy(params)
    if not isinstance(config, dict) or not isinstance(config.get("extraction"), dict):
        raise ValueError(
            'Unsupported native configuration. Supply ExtractConfig JSON; use backend="python"'
            " explicitly for external PyRadiomics settings."
        )
    if profile is not None and config["extraction"].get("profile") != profile:
        raise ValueError("profile conflicts with the supplied native configuration.")
    if roi_label is not None and config.get("labels") != [roi_label]:
        raise ValueError("roi_label conflicts with labels in the supplied native configuration.")
    rows = []
    for row in samples.to_dict("records"):

        def optional(key):
            value = row.get(key)
            return None if value is None or pd.isna(value) else str(value)

        if pd.isna(row.get("patient_id", row["ID"])):
            raise ValueError("patient_id must be complete when supplied.")
        metadata = dict(
            sample_id=str(row["ID"]),
            patient_id=str(row.get("patient_id", row["ID"])),
            **{
                k: optional(k)
                for k in ("slide_id", "lesion_id", "modality", "region", "timepoint", "center")
            },
        )
        label = _sample_roi_label(row, None)
        rows.append(
            dict(
                metadata=metadata,
                image=str(Path(row["image"]).resolve()),
                mask=str(Path(row["mask"]).resolve()),
                organ_mask=optional("organ_mask"),
                roi_label=label,
            )
        )
    native = resolve_backend("rust")
    batch = json.loads(
        native.extract_images(
            json.dumps(rows, allow_nan=False),
            json.dumps(config, allow_nan=False),
            n_jobs,
            str(Path(cache).resolve()) if cache is not None else None,
            threads,
        )
    )
    if batch["failures"] and on_error == "raise":
        failures = "; ".join(
            f"{f['metadata']['sample_id']}: {f['error']['message']}" for f in batch["failures"]
        )
        raise RuntimeError("Native extraction failed: " + failures)
    feature_rows = []
    diagnostic_rows = []
    for row in batch["records"]:
        identifier = row["metadata"]["sample_id"]
        feature_rows.append(
            dict(
                ID=identifier, **{k: np.nan if v is None else v for k, v in row["features"].items()}
            )
        )
        diagnostic_rows.append(
            dict(
                ID=identifier,
                patient_id=row["metadata"]["patient_id"],
                ok=True,
                error="",
                cache_key=row["cache_key"],
                quality=json.dumps(row["quality"]),
            )
        )
    for row in batch["failures"]:
        identifier = row["metadata"]["sample_id"]
        feature_rows.append(dict(ID=identifier))
        diagnostic_rows.append(
            dict(
                ID=identifier,
                patient_id=row["metadata"]["patient_id"],
                ok=False,
                error=row["error"]["message"],
                error_code=row["error"]["code"],
            )
        )
    return ExtractionResult(
        pd.DataFrame(feature_rows).sort_values("ID").reset_index(drop=True),
        pd.DataFrame(diagnostic_rows).sort_values("ID").reset_index(drop=True),
        batch,
    )


def from_array(values, *, affine=None, spatial_unit="unknown"):
    """Create a scalar native image; NumPy axes are y,x (2D) or z,y,x (3D).

    Without an explicit affine/unit, coordinates are an unknown-unit index grid.
    No millimeter scale, channel reduction or 4D splitting is inferred.
    """
    from ._types import ImageVolume

    array = np.asarray(values)
    if array.ndim not in (2, 3) or np.iscomplexobj(array):
        raise ValueError("Scalar real 2D/3D arrays are required; split channels/4D explicitly.")
    shape = list(reversed(array.shape))
    if array.ndim == 2:
        shape.append(1)
    affine = np.eye(4) if affine is None else np.asarray(affine, dtype=float)
    units = {"mm": "millimeter", "m": "meter", "um": "micron"}
    unit = units.get(spatial_unit, spatial_unit)
    geometry = dict(shape=shape, ndim=array.ndim, affine=affine.tolist(), unit=unit, diagnostics=[])
    return ImageVolume._from_array(array, geometry)


def _typed_volume(result, volume_type):
    """Take ownership of a new Rust-produced NumPy allocation."""
    header, array, fit = result
    geometry = json.loads(header)
    if (
        tuple(array.shape) != tuple(reversed(geometry["shape"]))
        or not array.flags.c_contiguous
        or array.dtype != np.dtype(volume_type._dtype)
    ):
        raise ValueError("The native output buffer disagrees with its header.")
    volume = volume_type._from_native(
        {"geometry": geometry, volume_type._buffer_name: array.reshape(-1)}
    )
    return volume, json.loads(fit) if fit is not None else None


def _read_nifti(path, *, labels):
    from ._backend import resolve_backend
    from ._native_common import request
    from ._types import ImageVolume, MaskVolume

    filename = str(Path(path).resolve())
    result_type = MaskVolume if labels else ImageVolume
    reader = getattr(resolve_backend("rust"), "read_nifti_typed", None)
    if reader is None:
        return result_type._from_native(
            request("read_mask" if labels else "read_nifti", path=filename)
        )
    return _typed_volume(reader(filename, labels), result_type)[0]


def read_nifti(path):
    """Read scalar NIfTI in Rust, preserving full RAS affine and declared units."""
    return _read_nifti(path, labels=False)


def _volume_payload(value):
    return value.to_dict() if hasattr(value, "to_dict") else value


def _prepare_volume(operation, *, return_transform=False, **fields):
    """Send only small headers as JSON. Custom serializers keep the legacy request path."""
    from ._backend import resolve_backend
    from ._native_common import encode_json, request
    from ._types import ImageVolume, MaskVolume, _volume_buffer

    result_type = ImageVolume if operation.startswith("image_") else MaskVolume
    native = getattr(resolve_backend("rust"), "image_operation_typed", None)
    keys = ("image", "mask", "statistical_mask", "organ_mask")
    if native is not None:
        header = dict(operation=operation, **fields)
        buffers = {}
        for key in keys:
            if fields.get(key) is None:
                continue
            raw = _volume_buffer(fields[key], ImageVolume if key == "image" else MaskVolume)
            if raw is None:
                break
            header[key] = raw[0]
            buffers["mask" if key == "statistical_mask" else key] = raw[1]
        else:
            volume, fitted = _typed_volume(native(encode_json(header), **buffers), result_type)
            return (volume, fitted) if return_transform else volume
    for key in keys:
        if key in fields:
            fields[key] = _volume_payload(fields[key])
    result = request(operation, **fields)
    if operation == "image_normalize":
        volume = ImageVolume._from_native(result["image"])
        return (volume, result["fitted"]) if return_transform else volume
    return result_type._from_native(result)


def resample_spacing(image, spacing_mm, *, interpolation="linear", outside=0.0):
    """Resample using the explicit generic outer-edge grid."""
    return _prepare_volume(
        "image_resample_spacing",
        image=image,
        spacing_mm=list(spacing_mm),
        interpolation=interpolation,
        outside=outside,
    )


def resample_like(image, reference, *, interpolation="linear", outside=0.0):
    geometry = (
        reference.geometry
        if hasattr(reference, "geometry")
        else reference.get("geometry", reference)
    )
    return _prepare_volume(
        "image_resample_like",
        image=image,
        reference=geometry,
        interpolation=interpolation,
        outside=outside,
    )


def clip_range(image, lower, upper):
    return _prepare_volume("image_clip_range", image=image, lower=lower, upper=upper)


def _statistics_mask(statistics, mask):
    if statistics == "roi":
        if mask is None:
            raise ValueError("ROI statistics require an explicit statistical mask.")
        return mask
    if statistics != "whole_image" or mask is not None:
        raise ValueError("Choose statistics=roi with a mask, or whole_image without a mask.")
    return None


def clip_percentile(image, lower, upper, *, statistics, mask=None):
    return _prepare_volume(
        "image_clip_percentile",
        image=image,
        lower=lower,
        upper=upper,
        statistical_mask=_statistics_mask(statistics, mask),
    )


def normalize(image, *, method, statistics, mask=None, return_transform=False):
    return _prepare_volume(
        "image_normalize",
        image=image,
        method={"zscore": "z_score"}.get(method, method),
        statistical_mask=_statistics_mask(statistics, mask),
        return_transform=return_transform,
    )
