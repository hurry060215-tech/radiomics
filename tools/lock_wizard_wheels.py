"""Resolve candidate Windows wheel hashes for maintenance review.

Run with Python 3.11+, packaging, and uv on an internet-connected machine.
Write to a new output path and review the diff before adopting a new lock.
No dependency resolution occurs on the receiving machine.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def select_wheels(lock, version):
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename

    py = tuple(map(int, version.split(".")))
    platform = ["win_amd64"]
    tags = [
        *cpython_tags(py, abis=["cp" + version.replace(".", "")], platforms=platform),
        *compatible_tags(py, platforms=platform),
    ]

    def filename(wheel):
        url = urlsplit(wheel["url"])
        if url.scheme != "https" or url.hostname != "files.pythonhosted.org":
            raise ValueError("Review the dependency index before accepting non-PyPI wheels.")
        return Path(url.path).name

    def rank(wheel):
        return min(tags.index(t) for t in parse_wheel_filename(filename(wheel))[-1] if t in tags)

    selected = {}
    for package in lock["packages"]:
        wheel = min(package["wheels"], key=rank)
        name = filename(wheel)
        if name in selected:
            raise ValueError("Duplicate wheel name in target lock.")
        selected[name] = wheel["hashes"]["sha256"]
    return selected


def main():
    import tomllib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    locks = {}
    with TemporaryDirectory() as temp:
        for minor in range(9, 15):
            version = f"3.{minor}"
            path = Path(temp) / f"pylock.win{version}.toml"
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "compile",
                    str(ROOT / "pyproject.toml"),
                    "--extra=desktop",
                    "--extra=filters",
                    "--extra=dicom",
                    "--only-binary=:all:",
                    "--python-version=" + version,
                    "--python-platform=x86_64-pc-windows-msvc",
                    "--no-python-downloads",
                    "--no-annotate",
                    "--no-header",
                    "--format=pylock.toml",
                    "--output-file",
                    str(path),
                    "--quiet",
                ],
                check=True,
            )
            locks[version] = select_wheels(tomllib.loads(path.read_text(encoding="utf8")), version)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(locks, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
