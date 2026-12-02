"""Launch the local Radiomics research wizard from a checkout or unpacked starter kit."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo-output", type=Path, help="Run the synthetic example in a fresh directory."
    )
    args = parser.parse_args()
    if args.demo_output:
        from demo import demo_commands
        from runner import run

        output = args.demo_output.resolve()
        run(demo_commands(output), output, print)
        return
    try:
        from tkinter import Tk
    except ImportError:
        parser.exit(
            1, "图形界面需要 Tk。请为当前 Python 安装 Tk，或使用 --demo-output 运行示例。\n"
        )
    from desktop import Wizard

    root = Tk()
    Wizard(root)
    root.mainloop()


if __name__ == "__main__":
    from wizard_console import configure_console

    configure_console()
    main()
