"""Compatibility entry point for the maintained public API reference generator."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    # Keep the handwritten API guide intact and build the maintained Sphinx pages.
    runpy.run_path(str(Path(__file__).with_name("build_api_sources.py")), run_name="__main__")
