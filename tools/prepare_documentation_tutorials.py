"""Execute synthetic lessons for a disposable documentation source tree.

Reuse the native tutorial executor and its hash, kernel, image and artifact
checks. Public downloads and private-data lessons keep their explicit opt-in
execution paths. No maintained notebook or historical receipt is overwritten.
"""

import argparse
import shutil
from pathlib import Path

import nbformat
from build_tutorial_notebooks import generate_notebooks
from run_recipes import run_recipes
from run_tutorials import EXPECTED, execute_one, run


def copy_public_notebook(executed, destination):
    """Publish the executed cells and images with portable display paths."""
    notebook = nbformat.read(executed, as_version=4)
    run_dir = str(Path(executed).parent / "artifacts")
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if "text" in output:
                output.text = output.text.replace(run_dir, "$TUTORIAL_RUN")
            for mime, value in output.get("data", {}).items():
                if mime.startswith("text/") and isinstance(value, str):
                    output.data[mime] = value.replace(run_dir, "$TUTORIAL_RUN")
    Path(destination).write_bytes((nbformat.writes(notebook).rstrip("\n") + "\n").encode("utf-8"))


def prepare(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    generate_notebooks(root, inputs)
    receipt = run(inputs, output / "execution", root)
    if receipt["status"] != "passed":
        raise RuntimeError("Documentation tutorial execution failed; see execution/receipt.json")
    stage = output / "website"
    # Website download directives deliberately reference maintained ../docs.
    shutil.copytree(root / "docs", output / "docs")
    # Relative example downloads must also resolve in the disposable source tree.
    examples = output / "examples" / "real"
    examples.mkdir(parents=True)
    for script in (root / "examples" / "real").glob("*.py"):
        shutil.copy2(script, examples / script.name)
    shutil.copy2(root / "examples/real/research-atlas.zh-CN.html", examples)
    shutil.copytree(root / "examples/real/atlas-figures", examples / "atlas-figures")
    shutil.copytree(root / "website", stage, ignore=shutil.ignore_patterns("_build"))
    for name in EXPECTED:
        copy_public_notebook(
            output / "execution" / name / (name + ".ipynb"), stage / "tutorials" / (name + ".ipynb")
        )
    recipes = output / "execution" / "recipes"
    if run_recipes(root, recipes)["status"] != "passed":
        raise RuntimeError("Research notebook execution failed. See execution/recipes/receipt.json")
    for path in sorted((stage / "recipes").glob("*.ipynb")):
        copy_public_notebook(recipes / path.stem / path.name, path)
    entry = stage / "tutorials/12_ov_ct_study.ipynb"
    proof = execute_one(
        entry,
        output / "execution",
        root,
        output / "execution/kernels",
        expected_outputs=["study/index.html", "study/model.json"],
        source_bindings={},
        capture_runtime=True,
    )
    if proof["status"] != "passed":
        raise RuntimeError("Entry point study failed. Inspect its individual receipt.")
    copy_public_notebook(proof["executed_path"], entry)
    return stage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.root, args.output))
