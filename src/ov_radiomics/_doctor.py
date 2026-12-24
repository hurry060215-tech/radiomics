"""Read-only capability checks for a standalone installation or an optional OV adapter."""

import argparse
import contextlib
import io
import json
import platform
from importlib import import_module, metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

from ._backend import NATIVE_API_REVISION, backend_info

_GROUPS = {
    "dicom": {"pydicom": "pydicom", "nibabel": "nibabel"},
    "registration": {"SimpleITK": "SimpleITK"},
    "public-mri": {"h5py": "h5py"},
    "smote": {"imbalanced-learn": "imblearn"},
    "optimize": {"optuna": "optuna"},
    "desktop": {"openpyxl": "openpyxl"},
    "habitat": {
        "scikit-image": "skimage",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "nibabel": "nibabel",
    },
    "reference": {
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "statsmodels": "statsmodels",
        "joblib": "joblib",
        "seaborn": "seaborn",
    },
    "image": {"SimpleITK": "SimpleITK", "pyradiomics": "radiomics", "PyYAML": "yaml"},
    "filters": {
        "SimpleITK": "SimpleITK",
        "PyWavelets": "pywt",
        "scikit-image": "skimage",
        "scipy": "scipy",
        "trimesh": "trimesh",
    },
    "ml": {"scikit-learn": "sklearn", "joblib": "joblib", "psutil": "psutil"},
    "boost": {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"},
    "survival-ml": {"scikit-survival": "sksurv"},
    "explain": {"shap": "shap"},
    "report": {"openpyxl": "openpyxl", "python-docx": "docx"},
    "embedding": {"umap-learn": "umap"},
    "anndata": {"anndata": "anndata"},
    "gpu": {"torch": "torch"},
}


def _available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def _packages() -> dict[str, Any]:
    out = {}
    for group, items in _GROUPS.items():
        found: dict[str, str] = {}
        for dist, name in items.items():
            if not _available(name):
                continue
            try:
                found[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                found[dist] = "unknown"
        out[group] = {"detected": found, "missing": sorted(set(items) - set(found))}
    return out


def doctor(*, check_ov: bool = True, check_gpu: bool = False) -> dict[str, Any]:
    """Check the active environment on a built-in phantom, without changing installed packages.

    The optional package inventory uses module discovery only. Request check_gpu
    to initialize PyTorch and query CUDA. OV is optional and its status is
    independent of standalone readiness. No patient information is read.
    """
    from . import __version__

    core: dict[str, Any] = {
        "ok": False,
        "version": __version__,
        "expected_api": NATIVE_API_REVISION,
    }
    adapter: dict[str, Any] = {"ok": False, "status": "unchecked"}
    gpu: dict[str, Any] = {"status": "unchecked"}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            core.update(backend_info())
            if not core["native_compatible"]:
                raise ImportError("Install a matching wheel or rebuild the native extension.")
            direct = import_module("ov_radiomics")
            sample = direct.datasets.phantom()
            measured = direct.Radiomics.from_images(sample)
            core["original"] = len(measured.features)
            core["recipes"] = direct.recipes.catalog().number.tolist()
            if core["original"] != 107 or not set(range(1, 17)).issubset(core["recipes"]):
                raise ValueError("Unexpected feature count or incomplete study catalog.")
            core["ok"] = True
        except Exception as error:
            core["error"] = f"{type(error).__name__}: {error}"
        if check_ov:
            if not _available("omicverse"):
                adapter["status"] = "not_installed"
            else:
                try:
                    ov = import_module("omicverse")
                    adapter["version"] = str(getattr(ov, "__version__", "unknown"))
                    proxy = import_module("omicverse.radiomics")
                    if not core["ok"]:
                        adapter["status"] = "standalone_unavailable"
                    else:
                        if ov.radiomics is not proxy or any(
                            getattr(proxy, key) is not getattr(direct, key)
                            for key in ("Radiomics", "recipes", "datasets", "backend_info")
                        ):
                            raise ImportError("The OV adapter does not expose this installation.")
                        adapter.update(ok=True, status="ready")
                except ModuleNotFoundError as error:
                    if error.name == "omicverse.radiomics":
                        adapter["status"] = "missing_adapter"
                    else:
                        adapter.update(status="import_error", error=str(error))
                except Exception as error:
                    adapter.update(status="import_error", error=str(error))
        if check_gpu:
            try:
                torch = import_module("torch")
                available = torch.cuda.is_available()
                gpu["status"] = "available" if available else "unavailable"
                if available:
                    gpu["device"] = torch.cuda.get_device_name()
            except Exception as error:
                gpu.update(status="unavailable", error=str(error))
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "standalone": core,
        "omicverse": adapter,
        "cuda": gpu,
        "optional": _packages(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit a single JSON record")
    parser.add_argument("--require-ov", action="store_true", help="Require the OV adapter")
    parser.add_argument("--gpu", action="store_true", help="Initialize Torch and check CUDA")
    parser.add_argument("--demo", type=Path, help="Run a simulated study in a new directory")
    args = parser.parse_args(argv)
    result = doctor(check_gpu=args.gpu)
    core = result["standalone"]
    adapter = result["omicverse"]
    code = 0 if core["ok"] else 1
    if code == 0 and args.require_ov and not adapter["ok"]:
        code = 2
    if code == 0 and args.demo is not None:
        try:
            module = "omicverse.radiomics" if adapter["ok"] else "ov_radiomics"
            run = import_module(module).recipes.run(1, args.demo)
            result["demo"] = dict(
                entry=module, rows=run.summary["verified_rows"], report=str(run.path / "index.html")
            )
        except Exception as error:
            code = 3
            result["demo"] = {"error": f"{type(error).__name__}: {error}"}
    if args.json:
        print(json.dumps(result, allow_nan=False, ensure_ascii=True, indent=2))
    else:
        print(f"Python {result['python']} on {result['platform']} {result['architecture']}")
        print(f"ov-radiomics {core['version']} / native API {core.get('api_revision')}")
        if core["ok"]:
            print(f"PASS  {core['original']} Original features, {len(core['recipes'])} studies")
        else:
            print(f"CHECK {core['error']}")
        print("OmicVerse", adapter["status"], adapter.get("error", ""))
        if not adapter["ok"] and core["ok"]:
            print("Use import ov_radiomics as rad or an OV build including PR #1096.")
        print("CUDA", result["cuda"]["status"])
        print("Optional modules (discovery only)")
        for group, status in result["optional"].items():
            suffix = "missing " + ", ".join(status["missing"]) if status["missing"] else "detected"
            print(" ", group, suffix)
        if "demo" in result:
            print(result["demo"].get("error") or result["demo"]["report"])
    return code
