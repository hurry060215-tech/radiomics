"""Source-checkout launcher for the installed external validation workflow."""

from pathlib import Path

from ov_radiomics import validation

# Retain the original file-based entry points for existing study scripts.
predict = validation.predict
evaluate = validation.evaluate
verify = validation.verify
calibration_figures = validation.calibration_figures
file_sha = validation.file_sha
encoded = validation.encoded
publish = validation.publish


def templates(args):
    root = Path(__file__).with_name("external-validation-templates")
    files = {p.name: p.read_bytes() for p in sorted(root.iterdir()) if p.is_file()}
    return publish(
        args.output,
        files,
        "template-manifest.json",
        dict(kind="synthetic_field_templates", schema_version=1),
    )


def main():
    validation.main(templates=templates)


if __name__ == "__main__":
    main()
