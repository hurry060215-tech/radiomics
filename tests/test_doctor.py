"""The installed package can explain both supported entry points offline."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import ov_radiomics as rad
from ov_radiomics import _doctor
from ov_radiomics.__main__ import main


def test_public_modules_resolve_and_doctor_does_not_import_external_packages(monkeypatch):
    before = set(sys.modules)
    real = _doctor._available
    monkeypatch.setattr(_doctor, "_available", lambda x: False if x == "omicverse" else real(x))
    info = rad.doctor()
    assert info["standalone"]["ok"]
    assert info["standalone"]["original"] == 107
    assert info["omicverse"]["status"] == "not_installed"
    assert not {"torch", "omicverse", "sklearn", "radiomics", "anndata"} & (
        set(sys.modules) - before
    )
    for name in (
        "table",
        "clinical",
        "image",
        "mask",
        "selection",
        "plotting",
        "research",
        "pathology",
        "interop",
    ):
        assert name in rad.__all__ and name in dir(rad)


def test_cli_json_and_old_adapter(monkeypatch, capsys):
    real = _doctor.import_module

    def load(name):
        if name == "omicverse":
            return SimpleNamespace(__version__="2.5.0")
        if name == "omicverse.radiomics":
            raise ModuleNotFoundError("missing adapter", name=name)
        return real(name)

    monkeypatch.setattr(_doctor, "_available", lambda x: x == "omicverse")
    monkeypatch.setattr(_doctor, "import_module", load)
    assert main(["doctor", "--require-ov", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["omicverse"]["status"] == "missing_adapter"
    assert report["standalone"]["ok"]
    assert report["optional"]["dicom"]["missing"] == ["nibabel", "pydicom"]


def test_doctor_does_not_hide_import_failures(monkeypatch):
    real = _doctor.import_module

    def load(name):
        if name == "omicverse":
            raise ModuleNotFoundError("Missing dependency", name="dependency")
        return real(name)

    monkeypatch.setattr(_doctor, "import_module", load)
    monkeypatch.setattr(_doctor, "_available", lambda x: True)
    assert rad.doctor()["omicverse"]["status"] == "import_error"
    monkeypatch.setattr(_doctor, "backend_info", lambda: {"native_compatible": False})
    assert not rad.doctor()["standalone"]["ok"]


def test_ov_demo_replays_and_refuses_to_overwrite(monkeypatch, capsys, tmp_path):
    real = _doctor.import_module
    ov = SimpleNamespace(radiomics=rad, __version__="test")

    def load(name):
        return {"omicverse": ov, "omicverse.radiomics": rad}.get(name) or real(name)

    monkeypatch.setattr(_doctor, "import_module", load)
    monkeypatch.setattr(_doctor, "_available", lambda x: x == "omicverse")
    dest = tmp_path / "study"
    command = ["doctor", "--require-ov", "--json", "--demo", str(dest)]
    assert main(command) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["demo"]["rows"] == 16 and record["demo"]["entry"] == "omicverse.radiomics"
    previous = (dest / "index.html").read_bytes()
    assert main(command) == 3
    assert "FileExistsError" in json.loads(capsys.readouterr().out)["demo"]["error"]
    assert previous == (dest / "index.html").read_bytes()


def test_support_matrix_names_extras_and_examples():
    root = Path(__file__).resolve().parents[1]
    module = runpy.run_path(str(root / "tools/check_ov_adapter.py"))
    routes, _ = module["check_routes"](rad)
    assert {"read_study", "train_models", "plot_lasso_cv", "plot_lasso_path"} <= set(routes)
    assert "pathology.aggregate" in routes
    assert {"smote", "public-mri", "anndata", "report", "habitat", "image"} <= set(
        rad.doctor(check_ov=False)["optional"]
    )
