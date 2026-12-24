"""Verify the package bootstrap without installing software or touching the network."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_kit", ROOT / "tools/build_wizard_kit.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
kit = builder.kit


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_reviewed_locks_cover_every_supported_python():
    for minor in range(9, 15):
        files = kit.dependencies(ROOT, f"3.{minor}")
        names = {k.split("-")[0].lower() for k in files}
        assert {
            "numpy",
            "pandas",
            "openpyxl",
            "pydicom",
            "nibabel",
            "trimesh",
            "simpleitk",
            "scipy",
            "scikit_image",
            "pywavelets",
            "matplotlib",
        } <= names
        assert not {"ov_radiomics", "pyradiomics"} & names
        assert len(names) == len(files)
        assert all(k.endswith(("-win_amd64.whl", "-none-any.whl")) for k in files)


@pytest.fixture
def local_builder(tmp_path, monkeypatch):
    source = tmp_path / "source"
    monkeypatch.setattr(builder, "ROOT", source)
    dep = tmp_path / "approved"
    dep.mkdir()
    name = "dummy-1-py3-none-any.whl"
    (dep / name).write_bytes(b"dependency")
    wheel = tmp_path / "ov_radiomics-1.2.3-cp39-abi3-win_amd64.whl"
    wheel.write_bytes(b"local")
    for relative in (
        "Radiomics.cmd",
        "LICENSE",
        "website/_static/brand/mark.png",
        "website/_static/brand/readme-cover.png",
        "examples/real/example.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    lock = source / kit.LOCK
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"3.12": {name: digest(b"dependency")}}))

    def reject(*a, **kw):
        raise AssertionError("Unexpected process or network request")

    monkeypatch.setattr(builder.subprocess, "run", reject)
    return wheel, dep, name, tmp_path / "kit with spaces"


def test_no_network_assembly_and_install_uses_only_verified_files(local_builder, monkeypatch):
    wheel, dep, name, out = local_builder
    builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    requirements = kit.verify(out, "3.12")
    assert requirements.count("--hash=sha256:") == 2
    assert "./wheelhouse/" + name in requirements and "./dist/" + wheel.name in requirements
    assert str(out) not in requirements
    with pytest.raises(FileExistsError):
        builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    with pytest.raises(ValueError, match="3.14"):
        kit.verify(out, "3.14")
    commands = []

    def create(path, **kwargs):
        folder = path / "Scripts"
        folder.mkdir(parents=True)
        (folder / "python.exe").touch()

    def call(args, **kw):
        assert kw["cwd"] == out and kw["check"]
        assert "PIP_INDEX_URL" not in kw["env"]
        commands.append(args)

    monkeypatch.setenv("PIP_INDEX_URL", "https://example.invalid/simple")
    monkeypatch.setattr(kit.venv, "create", create)
    monkeypatch.setattr(kit.subprocess, "run", call)
    executable = kit.install(out, "3.12", requirements)
    assert {
        "--no-index",
        "--no-deps",
        "--require-hashes",
        "--isolated",
        "--only-binary=:all:",
    } <= set(commands[0])
    assert "--force-reinstall" not in commands[0]
    assert Path(commands[0][-1]).read_text() == requirements
    assert commands[1][-1] == "check"
    assert kit.install(out, "3.12", requirements) == executable and len(commands) == 3
    (out / "wheelhouse" / name).write_bytes(b"different")
    with pytest.raises(ValueError, match="校验"):
        kit.verify(out, "3.12")


def test_mismatched_dependency_or_lock_fails_closed_before_publication(local_builder):
    wheel, dep, name, out = local_builder
    (dep / name).write_bytes(b"invalid")
    with pytest.raises(ValueError):
        builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    assert not out.exists()
    (dep / name).write_bytes(b"dependency")
    builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    (out / kit.LOCK).write_text("{}")
    with pytest.raises(ValueError, match="校验"):
        kit.verify(out, "3.12")


@pytest.mark.parametrize("prefix", ["../", "..\\", "nested/", "/", "//host/share/", "Q:", "--"])
def test_manifest_cannot_redirect_wheel_or_inject_pip_flags(local_builder, prefix):
    wheel, dep, name, out = local_builder
    builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    path = out / "kit.json"
    document = json.loads(path.read_bytes())
    document["wheel"] = prefix + wheel.name
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="文件名"):
        kit.verify(out, "3.12")


def test_symlink_pointing_outside_kit_is_rejected(local_builder):
    wheel, dep, _, out = local_builder
    builder.assemble(wheel, out, wheelhouse=dep, python="3.12")
    target = out / "dist" / wheel.name
    target.unlink()
    try:
        target.symlink_to(wheel)
    except OSError:
        pytest.skip("Creating symlinks unavailable")
    with pytest.raises(ValueError, match="路径"):
        kit.verify(out, "3.12")
