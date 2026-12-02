"""Start an accepted local Windows wheel in a private environment inside the kit."""

import hashlib
import json
import platform
import struct
import subprocess
import sys
import venv
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    if (
        platform.system() != "Windows"
        or struct.calcsize("P") != 8
        or not (3, 9) <= sys.version_info[:2] <= (3, 12)
    ):
        raise SystemExit("请使用带 Tk 的 Windows x64 Python 3.9 至 3.12。")
    manifest = json.loads((root / "kit.json").read_text(encoding="utf-8"))
    wheel = root / "dist" / manifest["wheel"]
    expected = manifest["wheel_sha256"]
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
        raise SystemExit("wheel 校验失败，请重新解压完整候选包。")
    runtime = root / ".wizard-env"
    python = runtime / "Scripts" / "python.exe"
    marker = runtime / "installed-wheel.txt"
    if not python.is_file():
        venv.create(runtime, with_pip=True)
    if not marker.is_file() or marker.read_text(encoding="ascii").strip() != expected:
        print("正在为此向导安装本地候选 wheel 与分析依赖，首次运行需要连接依赖源。", flush=True)
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--force-reinstall",
                str(wheel),
                "openpyxl>=3.1",
            ],
            check=True,
        )
        marker.write_text(expected, encoding="ascii")
    subprocess.run([str(python), str(root / "examples/wizard/app.py"), *sys.argv[1:]], check=True)


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    main()
