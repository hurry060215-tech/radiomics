# Installation

[English home](index.md) · [Quickstart](quickstart.md) · [简体中文](../installation.md)

The distribution is **ov-radiomics**; import it as **ov_radiomics**. The current
candidate version is 0.1.1. A repository build or Actions artifact is a candidate
artifact, not evidence that the package has been published to a package index.

The base wheel includes Original features, intensity transforms, gradients,
binary analysis and survival. Append `[filters]` to the wheel path for Wavelet,
LoG and LBP, `[dicom]` for DICOM/RTSTRUCT or `[desktop]` for Excel input in the
wizard. Run `ov-radiomics --help` for the installed console commands.

The default [16 research examples](../recipes/index.md) use the base wheel. Add `[registration]` for N4, registration and MetaImage/NRRD, `[habitat]` for GMM, SLIC and NIfTI export, or `[survival-ml]` for survival ensembles. Additional estimators, tuning, reporting and interpretation use the optional `ml`, `boost`, `smote`, `optimize`, `report`, `embedding` and `explain` extras. Run `ov-radiomics recipe` for the installed catalog.

For use with OmicVerse, see [the entry point and compatibility check](ecosystem.md). Use `SOURCE_REVISION`, `SHA256SUMS` and `rad.backend_info()` to distinguish development builds sharing the same version number.

Run `ov-radiomics doctor` for an offline phantom test. Use `--require-ov` for mandatory adapter verification, `--gpu` to query CUDA, `--json` for automation and `--demo NEW_DIR` for held-out model replay. Optional dependencies are listed by module discovery. Exit codes 1, 2 and 3 identify a failed standalone check, missing required OV access and an unsuccessful demonstration.

## Supported first-release platforms

Candidate validation targets standard CPython 3.9 through 3.14 on Linux x86-64
and ARM64, Windows x86-64 and macOS Intel and Apple Silicon. Python 3.9 is a
legacy compatibility target. Check jobs for the exact candidate. Choose a
matching wheel. The independent CLI is a separate Linux/Windows x86-64 artifact.

For a downloaded candidate wheel, use a fresh virtual environment:

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install "dist/ov_radiomics-0.1.1-<matching-tags>.whl"
python -c "import ov_radiomics as r; print(r.__version__); print(r.backend_info())"
```

Check that `metrics_backend` reports `rust`. Compiled wheels do not require a
Rust toolchain. Run the [six-voxel array example](quickstart.md) from any directory
and check that its mean is 2.0. Base Python dependencies are NumPy, pandas and matplotlib.
The native NIfTI, feature, modeling and ordinary pathology workflows do not
require the optional reference or image backends.

## Download an accepted candidate

Open a successful artifact-only run in the [candidate workflow](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml). Sign in to GitHub and download `accepted-distributions`. The extracted bundle contains `SOURCE_REVISION`, `SHA256SUMS`, the platform wheels and source distribution in `dist/`, and the platform executables in `cli/`. Check the revision and file digest before installing the wheel that matches your platform.

## Source installation

Source builds require Python 3.9+, Rust 1.85+ and a system linker. Windows also
requires the Visual Studio C++ build tools and Windows SDK.

```bash
git clone https://github.com/hurry060215-tech/radiomics.git
cd radiomics
python -m pip install .
python -c "import ov_radiomics as r; print(r.backend_info())"
python examples/native/01_extract.py --output artifacts/first-extraction
```

Use a new output directory for each execution. If the native extension cannot
load, check the interpreter and wheel tags before rerunning the example.

## Frozen source-tag builds

The maintained branch includes the binding README required by PEP 517 metadata,
so its clean source checkout follows the ordinary installation steps above.
The immutable `v0.1.0` Git tag/GitHub source archive predates this repair. From
that tag's root, prepare its existing local packaging assets before installation:

```bash
python tools/package_native.py --output artifacts/tag-source-assets
python -m pip install .
```

Prepared installation sdists already carry these assets. A GitHub source zip or
tar archive is not the prepared sdist. The preparation step leaves the tag and
frozen references unchanged; the historical source tag is not being rewritten
or advertised as a repaired bare checkout.

## Optional backends and the CLI

Only install optional backends for workflows that explicitly request them:

```bash
# Historical reference only. Use a separate CPython 3.10 environment.
python -m pip install "numpy<2" "setuptools<81" wheel SimpleITK PyWavelets pykwalify
python -m pip install --no-build-isolation "pyradiomics==3.0.1"
python -m pip install ".[reference,image,filters]"
```

For H5AD, SMOTE, survival forests and TreeSHAP in this same CPython 3.10
environment, use the shared CI constraints from the repository root. They
pair scikit-learn 1.7.2 with scikit-survival 0.25.0 so the optional adapters
can coexist. The base wheel has no such pins.

```bash
python -m pip install -c docs/reference-310.txt ".[anndata,public-mri,smote,survival-ml,explain]"
```

The Python wheel does not install the independent `radiomics` executable.
Download the matching CLI artifact or build it separately:

```bash
cargo build --release -p ov-radiomics-cli --locked
```

The executable is `target/release/radiomics` on Linux and
`target/release/radiomics.exe` on Windows. It uses the same Rust core without a
Python runtime. See the [CLI reference](../reference/cli-workflows-native.md).

## Documentation versions

`latest/` follows the maintained branch. A `v0.1.0/` documentation snapshot is
generated from the actual release tag and then preserved; it remains pending
until that tag exists and the publication workflow runs. Read the displayed
build revision when comparing results across versions.

Read the [support matrix](../reference/support-matrix.md) before treating a
native subset, optional backend or historical validation result as broader
support. Read the [data provenance](../datasets.md) before using public examples.

Registry uploads require a separate approved workflow. See the
[release procedure](../reference/release.md).
