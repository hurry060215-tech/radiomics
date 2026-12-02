# radiomics

![Radiomics · Imaging features and validation](website/_static/brand/readme-cover.png)

[![Tests](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml/badge.svg)](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml)
[![Documentation](https://github.com/hurry060215-tech/radiomics/actions/workflows/docs.yml/badge.svg)](https://github.com/hurry060215-tech/radiomics/actions/workflows/docs.yml)
[![107 Original features](https://img.shields.io/badge/Original-107%20features-185b51)](https://hurry060215-tech.github.io/radiomics/latest/reference/features-native.html)
[![License notices: MIT and BSD-3-Clause](https://img.shields.io/badge/license-MIT%20%2B%20BSD--3--Clause-506860)](LICENSE)

**An open Rust engine for CT/MR radiomics, external-site validation, and lightweight pathology.** Use it through Python or the independent CLI.

[Quickstart](https://hurry060215-tech.github.io/radiomics/latest/en/quickstart.html) · [Installation](https://hurry060215-tech.github.io/radiomics/latest/en/installation.html) · [Tutorials](https://hurry060215-tech.github.io/radiomics/latest/en/tutorials/index.html) · [中文](README.zh-CN.md)

[DICOM and RTSTRUCT](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) · [External-site validation](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/training.html#id2) · [Benchmarks](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [API](https://hurry060215-tech.github.io/radiomics/latest/reference/api.html) · [Research atlas](https://hurry060215-tech.github.io/radiomics/latest/research-atlas.zh-CN.html)

## What can I do with it?

| Starting point | Workflow | Outputs |
|---|---|---|
| Scalar NIfTI images, ROI masks and clinical tables | Native preparation/extraction → patient-grouped selection and modeling → evaluation | Feature tables, QC, shared splits, `.rad` models and external predictions |
| Ordinary patches, decoded images, existing masks or embeddings | QC/features → tile/slide/patient aggregation → native models | QC tables, aggregation, predictions and actual tile-score overlays |

Binary classification, multiclass classification and regression share the same core. Python converts arrays/tables and draws figures; the CLI does not invoke Python. OmicVerse and other projects can use ordinary imports without owning or being required by this package.

The default profile returns **55 statistical/texture features plus 11 basic shape descriptors**. For 3D images, `profile="python_original_v1"` returns **107 Original features** (93 statistics and textures and 14 shape features). Use `python_original93_v1` for the statistics and textures. The optional Python adapter imports a validated single-frame CT or MR DICOM series and one selected RTSTRUCT ROI as NIfTI. See the [DICOM guide](docs/user-guide/dicom-rtstruct.md) and [support matrix](docs/support-matrix.md).

## Install

The distribution is **`ov-radiomics`** and the import is **`ov_radiomics`**, avoiding a collision with PyRadiomics. Version remains **0.1.0**. No PyPI or crates.io publication is implied.

```bash
git clone https://github.com/hurry060215-tech/radiomics.git
cd radiomics
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install .
python -c "import ov_radiomics as rad; print(rad.backend_info())"
```

Source builds require Rust **1.85+** and a platform C/C++ linker. A prebuilt Windows/Linux wheel from a successful [Actions run](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml) can be installed directly without Rust. Base native workflows need NumPy, pandas and matplotlib; they do not require sklearn, SciPy, statsmodels, PyRadiomics, SimpleITK, ov, WSIData, Torch or a GPU. Read the [installation guide](https://hurry060215-tech.github.io/radiomics/latest/en/installation.html) for platform details, wheel downloads and the separately built CLI.

The maintained branch ships the binding README needed for a clean PEP 517
source build. The immutable `v0.1.0` Git tag/source archive predates that metadata
repair: run `python tools/package_native.py --output artifacts/tag-source-assets`
before `python -m pip install .` when building that tag. Prepared installation
sdists already contain those assets; a GitHub source archive is not that
prepared sdist. See the installation guide's source-tag prerequisite.

## Run the desktop wizard

For the Windows starter kit, download `radiomics-wizard-windows-x86_64` from a successful [candidate run](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml), unpack it, and double-click `Radiomics.cmd`. The launcher uses the bundled wheel and sets up a private environment. Windows x64 Python 3.9–3.12 with Tk is required.

From a source checkout or an unpacked matching source distribution, activate the Python environment containing the compiled `ov-radiomics` package and run:

```bash
python examples/wizard/app.py
```

On Windows, you can also double-click **Radiomics.cmd** in the repository root. In a source checkout it uses the root `.venv` first, then `python` on your PATH. The GUI uses Tk (`tkinter`) and a desktop display; the demo uses the base NumPy, pandas and Matplotlib dependencies. `python -m tkinter` opens a small test window in a Tk-enabled environment.

Choose **运行示例** (Run example), then **选择保存位置并运行示例** (Choose a save location and run). The wizard generates 64 synthetic 3D NIfTI images with ROI masks, clinical data and outcome labels; extracts 107 Original features per participant; and fits image, clinical and out-of-fold fusion models. Open **查看本次结果** (View results) to inspect the ROI contours, feature table and held-out ROC report. To run the same example in a terminal, use `python examples/wizard/app.py --demo-output results/first-demo` with a new output directory.

The public source archive is available from GitHub without signing in. Candidate binaries currently use signed-in GitHub Actions artifact downloads; a versioned GitHub Release can provide stable anonymous binary links when published. PyPI and crates.io publication remain deferred. The project code carries the MIT license, the marching-cubes connectivity table carries BSD-3-Clause, and each tutorial dataset retains its own terms. [Installation and artifact checks](https://hurry060215-tech.github.io/radiomics/latest/en/installation.html) · [License notices](LICENSE)

## Start with a tutorial

```bash
python examples/native/01_extract.py --output artifacts/first-extraction
python -m pip install jupyterlab ipykernel
jupyter lab
```

From a complete source checkout, run the notebooks in `website/tutorials/` in order. Lessons 01–08 include saved outputs. Lessons 09–10 use your own files and keep outputs local. With only a wheel installed, start with the [short array example](https://hurry060215-tech.github.io/radiomics/latest/en/quickstart.html).

| Tutorial | Data and lesson |
|---|---|
| [01 · NIfTI + ROI](https://hurry060215-tech.github.io/radiomics/latest/tutorials/01_extract.html) | Synthetic tiny images; inspect affine, parameters and exact 24-voxel ROI |
| [02 · Imaging + clinical binary](https://hurry060215-tech.github.io/radiomics/latest/tutorials/02_image_clinical_binary.html) | Synthetic repeated lesions; shared patient splits and OOF fusion |
| [03 · Multiclass + regression](https://hurry060215-tech.github.io/radiomics/latest/tutorials/03_multiclass_regression.html) | Explicit tasks/classes, native models and external prediction |
| [04 · Regions, Delta + habitats](https://hurry060215-tech.github.io/radiomics/latest/tutorials/04_regions_delta_habitat.html) | Strict keys, anisotropic rings, longitudinal changes and local KMeans |
| [05 · Patches → patients](https://hurry060215-tech.github.io/radiomics/latest/tutorials/05_patch_patient.html) | Synthetic RGB patches; QC, hierarchy and actual tile-feature maps |
| [06 · Embeddings + local maps](https://hurry060215-tech.github.io/radiomics/latest/tutorials/06_embedding_overlay.html) | Explicit tile IDs, shuffled rows and true tile-level probabilities |
| [07 · Real public CT](https://hurry060215-tech.github.io/radiomics/latest/tutorials/07_public_ct.html) | IBSI PAT1 CT/GTV, pinned downloads, ROI preview and native extraction |
| [08 · Real public numerical cohort](https://hurry060215-tech.github.io/radiomics/latest/tutorials/08_public_tabular.html) | UCI WDBC: 569 source records, real B/M labels, native LR and held-out prediction |
| [09 · Your NIfTI images and masks](https://hurry060215-tech.github.io/radiomics/latest/tutorials/09_local_image_features.html) | Supply image/mask pairs and identifiers, inspect geometry and extract features |
| [10 · Your feature tables](https://hurry060215-tech.github.io/radiomics/latest/tutorials/10_local_modeling.html) | Reuse a fixed split, compare models and reload a saved model for prediction |

The first six are synthetic demonstrations. The seventh uses real public CT under **CC-BY-NC-3.0**, with no clinical outcomes. The eighth uses real **CC-BY-4.0** UCI cell-nucleus measurements; these are existing numerical features, not features extracted by this radiomics engine. Its source-record groups do not prove independent patients, and its holdout is not external clinical validation. Raw files stay outside Git. See [data sources and licenses](https://hurry060215-tech.github.io/radiomics/latest/datasets.html).

## Use your own files

File-driven examples consume existing inputs and explicit column roles:

```bash
python examples/real/nifti_extract.py --help
python examples/real/train_table.py train --help
python examples/real/train_table.py predict --help
python examples/real/patch_features.py --help
```

Follow the [input contracts](docs/user-guide/input-contracts.md), [NIfTI/clinical workflow](docs/user-guide/file-workflows.md), [pathology/embedding guide](docs/user-guide/pathology.md) and [output/error guide](docs/user-guide/results-and-errors.md). These explain complete manifests/configurations, expected exports and how to replace the demonstration data. Outcomes and IDs stay outside the feature matrix; patients stay together through inner and outer fitting. A patient probability cannot be broadcast into a local tile prediction map.

Training, selection and clinical APIs retain optional legacy defaults: request **`backend="rust"`** explicitly. `auto` requires the native extension and never silently falls back to a reference algorithm. Native models use versioned typed `.rad` files, with saved preprocessing, feature/class order and threshold. Historical optional-backend examples remain in [legacy Python workflows](docs/legacy-python.md).

## Validation and measured limits

`python_golden_v1` identifies validation against frozen public PyRadiomics3.0.1 fixtures with the original `atol=1e-10, rtol=1e-8`; it does not promise matching results for every input. IBSI is an independent definition/reference track. Correctness and deployment gates are separate from performance targets. The [technical report](docs/technical-report.md) links numerical fixtures, raw runs, environment identities and limitations.

Only the Mean accumulator uses Neumaier compensation. For the documented high-dynamic-range cancellation input, the user-approved native Mean is **0.5**, matching independent `math.fsum`, while the unchanged frozen PyRadiomics observation is **0.0**. Variance, Skewness and Kurtosis central-moment sums retain their existing naive accumulation, as do directional sum/count reductions. This Mean repair does not make the whole first-order family or directional aggregation mathematically exact; see the [scalar accuracy audit](docs/scalar-accuracy-audit.md).

- **Radiomics:** The final frozen benchmark completed 60 configurations and 854 observations. All 10 configured speed targets passed. On one Windows x86-64 machine and the fixed public PAT1 CT, median single-thread speed versus PyRadiomics 3.0.1 was **1.991×** for prepared arrays and **1.563×** for NIfTI input through export. [Final benchmark](docs/radiomics-benchmark-e058439d.md) · [Historical snapshot with 0.400× and 1.225×](docs/radiomics-benchmark-v2-results.md).
- **ML/Statistics and Pathology:** 224 separate archived observations with matching outputs; results are limited to their declared workloads and frozen references.
- **IBSI digital track:** 54/55 scoped definitions conformant, with raw Kurtosis explicitly nonconformant. This is not blanket IBSI certification or clinical validation.
- **Deployment:** Windows/Linux native-only wheel checks and a no-Python/no-network CLI container. [Evidence index](docs/delivery-index.md) keeps each result tied to its tested revision.

Backend choice is component-specific: prioritize the declared result contract,
then measure speed, peak memory and numerical error separately. The
[boundary diagnosis](docs/native-performance-diagnosis.md) identifies repeated
JSON/object costs in the Python array path. The [scalar accuracy audit](docs/scalar-accuracy-audit.md)
records this intentional Mean compatibility difference and the remaining
accumulator limits; neither backend is universally more accurate.

A [bounded constructor fix](docs/sample-constructor-optimization.md) removes
temporary copies before unchanged native validation. A same-binary diagnostic
reduced complete array-call median time by17.38%; measured peak RSS did not
decrease. This is not a new PyRadiomics speedup claim. The separate Mean repair
and its documented compatibility boundary do not change this historical
constructor measurement.

## Documentation and contributions

The documentation follows the task-oriented organization of [OmicVerse](https://github.com/omicverse/omicverse) and its [tutorial repository](https://github.com/omicverse/omicverse-tutorials), with independently authored examples and evidence. Build a local searchable preview:

```bash
python -m pip install -r website/requirements.txt
python tools/build_website_sources.py
python -m sphinx -W --keep-going -b html website website/_build/html
python -m http.server 8000 --directory website/_build/html
```

See [CONTRIBUTING](CONTRIBUTING.md) for checks and tutorial execution, [security/data handling](SECURITY.md) before reporting private data, and [GitHub issues](https://github.com/hurry060215-tech/radiomics/issues) for reproducible problems. PRs build documentation previews; main pushes and explicit maintainer dispatches publish [GitHub Pages](https://hurry060215-tech.github.io/radiomics/). Compiled development artifacts remain available from CI; registry publication is a separate action.
