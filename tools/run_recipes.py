"""Run all 16 offline research notebooks in fresh native kernels and verify model replay."""

import argparse
import json
from pathlib import Path

from check_installed_recipes import check_summary
from run_tutorials import ROOT, execute_one, git_identity, sha256, write_json

MODELS = {
    1: "model/model.json",
    2: "recipient/model.rad-inference",
    4: "model/manifest.json",
    5: "model/manifest.json",
    13: "model/index.html",
    14: "model/index.html",
    15: "combat.json",
    16: "clinical-model/model.json",
}
COMMON = [
    "index.html",
    "results/index.html",
    "results/figures/figure-01.png",
    "replay.py",
    "recipe.json",
    "unlabeled.csv",
]


def run_recipes(repo, output, timeout=300):
    """Require the complete catalog, generated artifacts and retained per-kernel evidence."""
    repo, output = Path(repo).resolve(), Path(output).resolve()
    notebooks = sorted((repo / "website" / "recipes").glob("*.ipynb"))
    expected = [f"{i:02d}_" for i in range(1, 17)]
    if [p.stem[:3] for p in notebooks] != expected:
        raise ValueError("Supply one notebook for each of the 16 research topics.")
    kernels = output / "kernels"
    kernels.mkdir(parents=True, exist_ok=False)
    records = []
    sources = {
        f"src/ov_radiomics/{name}.py": sha256(repo / "src/ov_radiomics" / (name + ".py"))
        for name in ("recipes", "_recipe_data", "_recipe_measurements", "validation")
    }
    for number, path in enumerate(notebooks, 1):
        required = [*COMMON, MODELS.get(number, "model.rad-inference")]
        if number in (11, 12):
            required.append("habitat.json")
        if number == 2:
            required.extend(
                [
                    "recipient/predictions/prediction-lock.json",
                    "recipient/evaluation/evaluation-lock.json",
                ]
            )
        receipt = execute_one(
            path,
            output,
            repo,
            kernels,
            timeout,
            capture_runtime=True,
            source_bindings=sources,
            expected_outputs=["study/" + item for item in required],
        )
        if receipt["status"] == "passed":
            summary_path = output / path.stem / "artifacts" / "study" / "recipe.json"
            summary = json.loads(summary_path.read_bytes())
            try:
                check_summary(summary, number)
            except ValueError as exc:
                receipt["status"] = "failed"
                receipt["failures"].append(str(exc))
            receipt["summary"] = summary
        print(path.name, receipt["status"], flush=True)
        records.append(receipt)
    final = dict(
        schema="radiomics.research-recipes.v1",
        repository=git_identity(repo),
        status="passed" if all(row["status"] == "passed" for row in records) else "failed",
        sources=sources,
        notebooks=records,
    )
    write_json(output / "receipt.json", final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_recipes(args.root, args.output)
    if result["status"] != "passed":
        raise SystemExit("Notebook checks failed. See receipt.json in the output directory.")
