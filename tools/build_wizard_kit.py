"""Assemble a Windows desktop starter folder around an accepted local wheel."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assemble(wheel, output):
    if not wheel.is_file() or not wheel.name.endswith("-win_amd64.whl"):
        raise ValueError("A Windows x86-64 wheel is required.")
    output.mkdir(parents=True, exist_ok=False)
    for dirname in ("wizard", "real"):
        shutil.copytree(
            ROOT / "examples" / dirname,
            output / "examples" / dirname,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "atlas-figures", "research-atlas.zh-CN.html"
            ),
        )
    brand = Path("website/_static/brand")
    (output / brand).mkdir(parents=True)
    for asset in ("mark.png", "readme-cover.png"):
        shutil.copy2(ROOT / brand / asset, output / brand / asset)
    shutil.copy2(ROOT / "Radiomics.cmd", output)
    shutil.copy2(ROOT / "LICENSE", output)
    (output / "dist").mkdir()
    shutil.copy2(wheel, output / "dist" / wheel.name)
    (output / "kit.json").write_text(
        json.dumps(
            {
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "README.zh-CN.md").write_text(
        "# 本地中文影像研究向导\n\n"
        "在已安装 Windows x64 Python 3.9–3.12（含 Tk）的电脑上解压完整目录，双击 Radiomics.cmd。"
        "首次使用须联网安装基础 Python 依赖，并在此目录中创建专属运行环境。"
        "后续运行复用该环境。选择“运行示例”即可生成合成研究的特征表、预测和报告。\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assemble(args.wheel, args.output)
