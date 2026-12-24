"""Distribution, workspace and import versions must describe the same release."""

import ast
import importlib.util
import shutil
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def release_check():
    path = Path(__file__).resolve().parents[1] / "tools/check_release_version.py"
    spec = importlib.util.spec_from_file_location("check_release", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target", ["constraint", "local_lock", "member", "path"])
def test_release_preflight_rejects_internal_rust_drift(tmp_path, target):
    root = Path(__file__).resolve().parents[1]
    files = [
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "CITATION.cff",
        "src/ov_radiomics/__init__.py",
    ]
    members = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf8"))["workspace"][
        "members"
    ]
    if (root / "PKG-INFO").exists():
        files.append("PKG-INFO")
    for rel in [*files, *[m + "/Cargo.toml" for m in members]]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / rel, dst)
    checker = release_check()
    current = checker.versions(tmp_path)["Cargo.toml"]
    checker.check(tmp_path, current)
    core = "ov-radiomics-core"
    if target == "local_lock":
        path = tmp_path / "Cargo.lock"
        old = f'name = "{core}"\nversion = "{current}"'
        new = f'name = "{core}"\nversion = "98.0.0"'
    else:
        path = tmp_path / "crates/radiomics-python/Cargo.toml"
        old, new = {
            "constraint": (f'version = "{current}"', 'version = "98.0.0"'),
            "member": ("version.workspace = true", 'version = "98.0.0"'),
            "path": ("../radiomics-core", "../another-core"),
        }[target]
    text = path.read_text(encoding="utf8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf8")
    with pytest.raises(ValueError, match="version mismatch|core dependency"):
        checker.check(tmp_path, current)


def test_python_rust_and_import_versions_are_consistent():
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    with (root / "Cargo.toml").open("rb") as handle:
        cargo = tomllib.load(handle)
    module = ast.parse((root / "src/ov_radiomics/__init__.py").read_text())
    versions = [
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        )
    ]
    assert len(versions) == 1
    assert project["project"]["version"] == cargo["workspace"]["package"]["version"]
    assert versions[0] == project["project"]["version"]


def test_packaging_links_agree_with_documentation_builders(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in ("Cargo.toml", "pyproject.toml", "CITATION.cff", "website/project-links.json"):
        dst = tmp_path / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / name, dst)
    checker = release_check()
    checker.check_links(tmp_path)
    path = tmp_path / "CITATION.cff"
    path.write_text(path.read_text(encoding="utf8").replace("repository-code:", "old:"), "utf8")
    with pytest.raises(ValueError, match="Project URLs disagree"):
        checker.check_links(tmp_path)
