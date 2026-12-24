"""Build one offline Windows kit from a tested wheel and the reviewed dependency lock."""

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "wizard_bootstrap", ROOT / "examples/wizard/bootstrap.py"
)
kit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(kit)


def fetch_wheels(folder, version, selected, wheelhouse):
    """Copy or fetch only the pinned wheels for the target interpreter."""
    folder.mkdir()
    if wheelhouse is not None:
        for name in selected:
            source = kit.checked_path(wheelhouse, name)
            shutil.copyfile(source, folder / name)
    else:
        pins = folder.parent / "dependencies.txt"
        pins.write_text(
            "".join(
                f"{name.split('-')[0]}=={name.split('-')[1]} --hash=sha256:{digest}\n"
                for name, digest in sorted(selected.items())
            ),
            encoding="ascii",
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "download",
                "--no-deps",
                "--only-binary=:all:",
                "--require-hashes",
                "--platform=win_amd64",
                "--implementation=cp",
                "--python-version=" + version,
                "--abi=cp" + version.replace(".", ""),
                "--dest",
                str(folder),
                "-r",
                str(pins),
            ],
            check=True,
        )
        pins.unlink()
    if {path.name for path in folder.iterdir()} != set(selected):
        raise ValueError("Fetched filenames differ from the approved wheelhouse lock.")


def assemble(wheel, output, *, wheelhouse=None, python=None):
    wheel, output = Path(wheel), Path(output)
    if not wheel.is_file() or not kit.PROJECT.fullmatch(wheel.name):
        raise ValueError("An ov-radiomics Windows x86-64 abi3 wheel is required.")
    if output.exists():
        raise FileExistsError(output)
    target = python or f"{sys.version_info.major}.{sys.version_info.minor}"
    selected = kit.dependencies(ROOT, target)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "kit"
        stage.mkdir()
        for dirname in ("wizard", "real"):
            shutil.copytree(
                ROOT / "examples" / dirname,
                stage / "examples" / dirname,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "atlas-figures", "research-atlas.zh-CN.html"
                ),
            )
        brand = Path("website/_static/brand")
        (stage / brand).mkdir(parents=True)
        for asset in ("mark.png", "readme-cover.png"):
            shutil.copy2(ROOT / brand / asset, stage / brand / asset)
        shutil.copy2(ROOT / "Radiomics.cmd", stage)
        shutil.copy2(ROOT / "LICENSE", stage)
        (stage / "dist").mkdir()
        shutil.copy2(wheel, stage / "dist" / wheel.name)
        fetch_wheels(
            stage / "wheelhouse",
            target,
            selected,
            Path(wheelhouse) if wheelhouse is not None else None,
        )
        manifest = dict(
            schema=kit.SCHEMA,
            python=target,
            wheel=wheel.name,
            wheel_sha256=kit.sha256(wheel),
            lock_sha256=kit.sha256(ROOT / kit.LOCK),
        )
        (stage / "kit.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        kit.verify(stage, target)
        (stage / "README.zh-CN.md").write_text(
            "# 本地中文影像研究向导\n\n"
            f"本套件适用于 Windows x64 标准 CPython {target} 和 Tk。请先核对来源与制品摘要。"
            "完整解压后双击 Radiomics.cmd。启动器验证并安装随包 wheel 和所有依赖，"
            "无需访问公网。首次创建的专属环境保存在本目录内。"
            "后续启动将复用它。可在“我的研究”中运行影像、二分类和生存分析示例。\n",
            encoding="utf-8",
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--python", help="Target CPython major.minor, defaulting to this interpreter"
    )
    parser.add_argument("--wheelhouse", type=Path, help="Verified dependency directory, no network")
    args = parser.parse_args()
    assemble(args.wheel, args.output, python=args.python, wheelhouse=args.wheelhouse)
