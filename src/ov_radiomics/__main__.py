"""Run a local radiomics analysis from an installed Python wheel."""

import argparse
import sys
from importlib import import_module

from . import __version__

COMMANDS = {
    "doctor": ("_doctor", "Check the native wheel, optional modules and OV entry point"),
    "recipe": ("recipes", "List or run an end-to-end study template"),
    "validate": ("validation", "Freeze site predictions, join outcomes or verify archives"),
    "ml": ("ml", "Compare and tune estimators with patient-grouped folds"),
    "extract": ("filters", "Extract Original or filtered 3D radiomics features"),
    "study": ("study", "Compare binary models and export a research report"),
    "survival": ("survival", "Analyze right-censored survival data"),
    "icc": ("reliability", "Compare feature tables from paired readers"),
    "dicom": ("dicom", "Convert a DICOM series and selected RTSTRUCT or SEG ROI"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="ov-radiomics", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for key, (_, description) in COMMANDS.items():
        sub.add_parser(key, help=description, add_help=False)
    if not args or args[0] not in COMMANDS:
        parser.parse_args(args)
    module = import_module("." + COMMANDS[args[0]][0], __package__)
    return module.main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
