"""Validate release metadata without importing or building the native package."""

import argparse
import ast
import json
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def _toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def native_versions(root):
    """Check every workspace member, local core constraint and local lock entry."""
    workspace = _toml(root / "Cargo.toml")["workspace"]
    version = workspace["package"]["version"]
    result = {"Cargo.toml": version}
    packages = {}
    for member in workspace["members"]:
        manifest = Path(member) / "Cargo.toml"
        data = _toml(root / manifest)
        package = data["package"]
        declared = package["version"]
        if declared == {"workspace": True}:
            declared = version
        name = package["name"]
        if name in packages:
            raise ValueError("Duplicate local crate: " + name)
        packages[name] = (root / member).resolve()
        result[manifest.as_posix()] = declared
        if name != "ov-radiomics-core":
            dependency = data.get("dependencies", {}).get("ov-radiomics-core", {})
            if (
                not isinstance(dependency, dict)
                or not dependency.get("path")
                or (root / member / dependency["path"]).resolve()
                != (root / "crates/radiomics-core").resolve()
            ):
                raise ValueError("Missing local core dependency in " + manifest.as_posix())
            result[f"{manifest.as_posix()} -> ov-radiomics-core"] = dependency.get("version")
    expected = {"ov-radiomics-core", "ov-radiomics-python"}
    # Maturin omits the independent CLI from its workspace.
    if not (root / "PKG-INFO").is_file() or (root / "crates/radiomics-cli/Cargo.toml").exists():
        expected.add("ov-radiomics-cli")
    if not expected.issubset(packages):
        raise ValueError("Missing workspace package: " + str(sorted(expected - set(packages))))
    lock = _toml(root / "Cargo.lock")["package"]
    local = {}
    for entry in lock:
        name = entry["name"]
        if name.startswith("ov-radiomics-") and "source" not in entry:
            if name in local:
                raise ValueError("Duplicate local Cargo.lock entry: " + name)
            local[name] = entry.get("version")
    for name in sorted(set(packages) | set(local)):
        result[f"Cargo.lock -> {name}"] = local.get(name)
    return result


def versions(root):
    root = Path(root)
    python = ast.parse((root / "src/ov_radiomics/__init__.py").read_text(encoding="utf-8"))
    python_version = next(
        ast.literal_eval(node.value)
        for node in python.body
        if isinstance(node, ast.Assign)
        and any(isinstance(name, ast.Name) and name.id == "__version__" for name in node.targets)
    )
    citation = re.search(
        r'^version:\s*[\'"]?([^\s\'"]+)',
        (root / "CITATION.cff").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    return {
        "pyproject.toml": _toml(root / "pyproject.toml")["project"]["version"],
        **native_versions(root),
        "__init__.py": python_version,
        "CITATION.cff": citation.group(1) if citation else None,
    }


def check_links(root):
    """Use the same canonical project for built links, citations and registries."""
    root = Path(root)
    urls = _toml(root / "pyproject.toml")["project"]["urls"]
    cargo = _toml(root / "Cargo.toml")["workspace"]["package"]["repository"]
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    links = json.loads((root / "website/project-links.json").read_text(encoding="utf-8"))
    repository, pages = links["repository"], links["documentation"]
    if (
        not repository.startswith("https://github.com/")
        or not pages.startswith("https://")
        or not pages.endswith("/")
        or urls["Repository"] != repository
        or urls["Issues"] != repository + "/issues"
        or urls["Documentation"] != pages
        or cargo != repository
        or f'repository-code: "{repository}"' not in citation.splitlines()
        or f'url: "{pages}"' not in citation.splitlines()
    ):
        raise ValueError("Project URLs disagree across Python, Cargo, citation and website.")


def check(root, expected):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", expected):
        raise ValueError("Use an explicit stable version, for example 0.1.0.")
    actual = versions(root)
    if any(value != expected for value in actual.values()):
        raise ValueError(f"Release version mismatch: requested {expected}; {actual}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    check_links(args.root)
    print(check(args.root, args.version))
