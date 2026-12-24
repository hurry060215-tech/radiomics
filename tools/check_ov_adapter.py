"""Test actual package objects against a separate checkout of OmicVerse.

The caller supplies a pinned, trusted source tree. The script never installs,
downloads, or patches dependencies.
"""

import argparse
import hashlib
import re
import sys
from operator import attrgetter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OV_250_SHA256 = "0fce5a0af4fe89e6bf5a3a3f941b6f7c305d81da64c77138748873668d847466"


def check_legacy_wheel(path):
    """Recognize the published 2.5.0 wheel by digest, without executing it."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != OV_250_SHA256:
        raise ValueError("The file does not match the published OmicVerse 2.5.0 wheel.")
    with ZipFile(path) as archive:
        meta = archive.read("omicverse-2.5.0.dist-info/METADATA").decode("utf-8")
        if any(name.startswith("omicverse/radiomics/") for name in archive.namelist()):
            raise ValueError("Unexpected radiomics adapter in the pinned historical wheel.")
        if re.search(r"^Provides-Extra: radiomics\s*$", meta, flags=re.MULTILINE):
            raise ValueError("Unexpected radiomics extra in the historical wheel.")
    print("Verified the historical OV wheel without a radiomics module or extra.")


def check_routes(rad, adapter=None):
    """Validate the actual public table, including example paths and optional extras."""
    text = (ROOT / "docs/support-matrix.md").read_text(encoding="utf-8")
    section = text.split("<!-- workflow-routes -->")[1].split("<!-- /workflow-routes -->")[0]
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    extras = project.split("[project.optional-dependencies]")[1].split("[tool.")[0]
    declared = {"base", *re.findall(r"^([a-z0-9-]+)\s*=", extras, re.MULTILINE)}
    found = set()
    linked = 0
    for line in section.strip().splitlines()[2:]:
        label, route, ov_path, extra, example, bound = (
            value.strip().strip("`") for value in line.strip("|").split("|")
        )
        assert label and bound and route not in found, line
        assert extra in declared, extra
        target = example.split("](")[1].rstrip(")")
        assert (ROOT / "docs" / target).resolve().is_file(), target
        assert callable(attrgetter(route)(rad)), route
        if ov_path != "—" and adapter is not None:
            obj = attrgetter(ov_path)(adapter)
            expected = attrgetter(ov_path)(rad)
            assert callable(obj) and (
                getattr(obj, "__func__", obj) is getattr(expected, "__func__", expected)
            ), ov_path
            linked += 1
        found.add(route)
    if len(found) < 30 or (adapter is not None and linked < 25):
        raise ValueError("The workflow table is incomplete.")
    return sorted(found), linked


def check(source: Path, *, full: bool = False) -> None:
    if not (source / "omicverse/radiomics/__init__.py").is_file():
        raise FileNotFoundError("Choose an OmicVerse checkout containing radiomics.")
    sys.path.insert(0, str(source.resolve()))
    import omicverse as ov

    assert "ov_radiomics" not in sys.modules
    adapter = ov.radiomics
    assert Path(adapter.__file__).resolve().is_relative_to(source.resolve())
    assert "ov_radiomics" not in sys.modules
    from pandas.testing import assert_frame_equal

    import ov_radiomics as rad

    assert rad.doctor()["omicverse"]["ok"]
    routes, shared = check_routes(rad, adapter)
    print(f"Checked {len(routes)} documented workflows and {shared} OV paths.")
    for name in adapter.__all__:
        assert getattr(rad, name) is getattr(adapter, name), name
    assert_frame_equal(adapter.recipes.catalog(), rad.recipes.catalog(), check_exact=True)
    count = 0
    for number in range(1, 17) if full else (1,):
        with TemporaryDirectory() as tmp:
            runs = []
            for i, api in enumerate((rad, adapter)):
                dest = Path(tmp) / str(i)
                result = api.recipes.run(number, dest)
                replay = api.recipes.predict(dest, dest / "unlabeled.csv")
                runs.append((result.metrics, replay))
            for direct, via_ov in zip(*runs):
                assert_frame_equal(direct, via_ov, check_exact=True)
            count += len(runs[0][1])
    print(f"Identical exports: {len(adapter.__all__)}. Matched prediction rows: {count}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--legacy-wheel", type=Path)
    args = parser.parse_args()
    if args.legacy_wheel is not None:
        check_legacy_wheel(args.legacy_wheel)
    check(args.source, full=args.full)
