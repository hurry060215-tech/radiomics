"""Verify and install an interpreter-specific Windows kit without a package index."""

import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path

SCHEMA = "ov-radiomics.wizard-kit.v2"
LOCK = "examples/wizard/wheelhouse-lock.json"
WHEEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.]*-[A-Za-z0-9_.+!]+-[A-Za-z0-9_.-]+\.whl")
PROJECT = re.compile(r"ov_radiomics-[A-Za-z0-9_.+!]+-cp39-abi3-win_amd64\.whl")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("套件文件路径超出安装目录。")
    return path


def check_identity(name, expected, pattern=WHEEL):
    if not isinstance(name, str) or not pattern.fullmatch(name):
        raise ValueError("套件 wheel 文件名无效。")
    if not isinstance(expected, str) or not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("套件中的 SHA-256 无效。")


def dependencies(root, version):
    lock = json.loads(checked_path(root, LOCK).read_bytes())
    selected = lock.get(version) if isinstance(lock, dict) else None
    if not isinstance(selected, dict) or not selected:
        raise ValueError(f"没有适用于 Python {version} 的离线依赖清单。")
    for name, digest in selected.items():
        check_identity(name, digest)
    return selected


def verify(root, version):
    manifest = json.loads(checked_path(root, "kit.json").read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != SCHEMA
        or manifest.get("python") != version
    ):
        raise ValueError(f"请使用与 Python {version} 匹配的 Windows x64 离线套件。")
    name = manifest.get("wheel")
    expected = manifest.get("wheel_sha256")
    check_identity(name, expected, PROJECT)
    if sha256(checked_path(root, LOCK)) != manifest.get("lock_sha256"):
        raise ValueError("离线依赖清单校验失败。")
    files = {"dist/" + name: expected}
    files.update({"wheelhouse/" + k: v for k, v in dependencies(root, version).items()})
    lines = []
    for relative, digest in sorted(files.items()):
        file = checked_path(root, relative)
        if not file.is_file() or sha256(file) != digest:
            raise ValueError(f"文件缺失或校验失败，请重新解压完整套件。{relative}")
        lines.append(f"./{relative} --hash=sha256:{digest}")
    return "\n".join(lines) + "\n"


def install(root, version, requirements):
    identity = hashlib.sha256(requirements.encode("ascii")).hexdigest()
    runtime = checked_path(root, f".wizard-env/{version}-{identity[:16]}")
    python = checked_path(runtime, "Scripts/python.exe")
    marker = checked_path(runtime, "installed-wheel.txt")
    if python.is_file() and marker.is_file() and marker.read_text(encoding="ascii") == identity:
        return python
    print("正在安装套件中已校验的离线依赖。首次启动可能需要几分钟。", flush=True)
    venv.create(runtime, with_pip=True, symlinks=False)
    req = checked_path(runtime, "requirements.txt")
    req.write_bytes(requirements.encode("ascii"))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    pip = [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(
        [
            *pip,
            "install",
            "--no-index",
            "--no-input",
            "--no-deps",
            "--no-cache-dir",
            "--only-binary=:all:",
            "--require-hashes",
            "-r",
            str(req),
        ],
        env=env,
        cwd=root,
        check=True,
    )
    subprocess.run([*pip, "check"], cwd=root, env=env, check=True)
    subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import ov_radiomics as r, openpyxl, pydicom, nibabel, SimpleITK, "
            "pywt, skimage, scipy, trimesh, matplotlib, pandas, numpy; "
            "assert r.backend_info()['native_compatible']",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    marker.write_bytes(identity.encode("ascii"))
    return python


def main():
    root = Path(__file__).resolve().parents[2]
    if (
        platform.system() != "Windows"
        or struct.calcsize("P") != 8
        or sysconfig.get_platform().lower() != "win-amd64"
        or sys.implementation.name != "cpython"
        or sysconfig.get_config_var("Py_GIL_DISABLED")
        or not (3, 9) <= sys.version_info[:2] <= (3, 14)
    ):
        raise SystemExit("请使用带 Tk 的 Windows x64 标准 CPython 3.9 至 3.14。")
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    try:
        requirements = verify(root, version)
        if sys.argv[1:] == ["--verify-only"]:
            print(f"Python {version} 离线套件校验通过。")
            return
        python = install(root, version, requirements)
        subprocess.run(
            [
                str(python),
                "-E",
                "-s",
                "-X",
                "utf8",
                str(root / "examples/wizard/app.py"),
                *sys.argv[1:],
            ],
            check=True,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    main()
