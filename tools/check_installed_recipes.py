"""Check the installed wheel in isolation with all 16 offline studies."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def check_summary(summary, number):
    """Count unique validation patients separately from model-specific predictions."""
    rows = 80 if number in (13, 14) else 36 if number == 15 else 16
    count = rows * {13: 3, 14: 6}.get(number, 1)
    if (
        summary.get("synthetic") is not True
        or summary["number"] != number
        or summary["validation_rows"] != rows
        or summary["verified_rows"] != count
        or not math.isfinite(summary["maximum_error"])
        or not 0 <= summary["maximum_error"] <= 1e-9
    ):
        raise ValueError(f"Unexpected synthetic cohort or model replay in study {number}.")


def main():
    import ov_radiomics as rad

    if not rad.backend_info()["native_compatible"]:
        raise RuntimeError("Install a compatible wheel before testing the study catalog.")
    if rad.recipes.catalog().number.tolist() != list(range(1, 17)):
        raise ValueError("Incomplete installed study catalog.")
    for number in range(1, 17):
        with TemporaryDirectory() as scratch:
            destination = Path(scratch) / "results"
            fitted = rad.recipes.run(number, destination)
            summary = json.loads((destination / "recipe.json").read_bytes())
            check_summary(summary, number)
            restored = rad.recipes.load(destination)
            if restored.models.keys() != fitted.models.keys():
                raise ValueError("Model inventory changed after reopening.")
            from matplotlib import pyplot as plt

            if number in (13, 14):
                figure = rad.pl.survival(restored, feature_set="image", split="val")
            elif number == 5:
                figure = rad.pl.residuals(restored).figure
            else:
                axis = rad.pl.roc(restored, target_class="0" if number == 4 else None)
                figure = axis.figure
            plt.close(figure)
            if not fitted.figures or not (destination / "results/index.html").is_file():
                raise RuntimeError(f"Missing figures or report in study {number}.")
            print(
                f"{number:02d} {summary['title']} · {summary['verified_rows']} predictions · "
                f"max absolute error {summary['maximum_error']:.3g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
