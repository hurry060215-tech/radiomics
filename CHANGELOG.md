# Changelog

## [Unreleased]

- Prepare the 0.1.1 candidate, retaining the stable 0.1 adapter series. Native extraction, selection, clinical inference and training now default to Rust. Use explicit `backend="python"` for legacy reference workflows.
- Add cohort archives, optional H5AD views, unified fold arguments and saved-curve replay. Connect DICOM series from the OmicVerse imaging module and add an opt-in public MRI study with patient-level validation.
- Fix tied event weights, calibration-in-the-large, degenerate texture and geometry cases, cache recovery and artifact publication. Screen detached image references and restrict the training information in new inference packages.
- Send dense learning, image, metric and pathology inputs through typed arrays. Hand live training snapshots to fusion by component name. Keep archived fits compatible.
- Add digest-locked offline wizard installations, a read-only environment check and broader architecture checks. No registry publication is implied.

- Inspect NIfTI headers without decoding voxel buffers. Report undeclared units,
  mismatched geometry, missing sequences, repeated image content and shared
  masks before interpreting multisequence or longitudinal results.
- Ship 16 standalone studies with blank CSV templates, fresh-kernel notebooks,
  external prediction locks, linked reports and saved model replay.
- Support multi-label and planar extraction, physical rings, local voxel maps,
  shared habitats, multisequence registration, longitudinal features, batch
  correction and resumable extraction. Add a DICOM SEG reader.
- Compare regularized Cox models, survival ensembles and patient-grouped
  classifiers or regressors. Add paired clinical gain, attribution, model
  stability and publication figures. Keep third-party engines optional.

- Add the standalone Radiomics cohort API, offline example datasets and an
  installed `ov-radiomics` command. The native bridge now requires API revision 6.
- Extract complete 3D Original, intensity, gradient and optional Wavelet/LoG/LBP
  profiles. Keep the channel settings in per-feature prediction checks.
- Rank features within patient folds with mRMR or RFE. Add LASSO paths, grouped
  fold loss, linear scores and keyed multi-reader stability screening.
- Support right-censored survival estimation and Cox prediction in Rust, the
  native CLI and Python. Add binary and survival reports with reusable models.
- Resolve roundoff in unanimous forest predictions and verify overlap certificates
  for numerical boundary cases in clinical Logistic inference. Export only
  selected source variables to new external inference packages.

- Resolve conflicting ROI selections, tolerate NIfTI-1 sform rounding, guard repeated
  patients in the reference holdout, and align tile-level model selection with
  slide-weighted patient evaluation. The external-study example checks identity
  before producing predictions. See the [migration checks](docs/user-guide/training.md).
- Bundle an sdist, five abi3 wheels and two independent CLI executables with
  checksums. Run the first-use example across five architecture and platform
  combinations on each of CPython 3.9 through 3.14.
- Validate detached array volumes from their headers and shape, and decode real
  NIfTI buffers in native storage order with the existing scalar rescaling rules.
- Add a file-driven tumor and physical-margin ring workflow with explicit label
  selection, alignment diagnostics, paired region keys and per-sample failures.

- Remove withdrawn audit material from public sources and publish separately
  identified path-redacted historical receipts; preserve original evidence in an
  external archive with original-to-public SHA256 mappings.
- Replace machine-specific paths in maintained documentation with workspace
  placeholders, add citation and package metadata, and explain license ownership.

## [0.1.0] - 2026-11-16

This section describes the candidate for the `v0.1.0` source tag. Registry
publication is separate; a source tag and CI artifacts do not claim a PyPI or
crates.io release.

- Share native computation between Rust core, Python bindings, and an independent
  CLI, with explicit optional Python reference backends.
- Read scalar NIfTI images and masks with full affine geometry; provide declared
  preparation operations and selected Original first-order, texture, and basic
  shape features.
- Keep patient-level SplitPlan provenance through native preprocessing,
  selection, supported classification/regression, evaluation, and probability
  fusion, with typed `.rad` persistence.
- Provide patch quality control, tile/slide/patient aggregation, explicit-ID
  external embedding adapters, and lightweight pathology overlays.
- Include frozen Python-compatibility and IBSI digital-reference validation,
  six native tutorials, and separate public CT and tabular examples with stated
  source and license boundaries.
- Record the independent Radiomics, learning/pathology, and deployment benchmark
  v2 results, including missed performance targets and the high-dynamic-range
  scalar compatibility limitation at their historical source revisions.

These entries are grounded in the existing completion audit and repository
history. Later numerical or performance changes must identify their own source
revision and acceptance evidence; historical results are not new measurements.

### Distribution acceptance and candidate artifacts

The first acceptance matrix is x86_64 Ubuntu (manylinux2014 wheels) and Windows,
each with Python 3.9, 3.10, 3.11, and 3.12. macOS and ARM are not accepted targets.
Each CI wheel artifact and the source artifact carry their own `SHA256SUMS`.

The following final stable-target candidates were built from clean source
`75c6738f82e550f397c90c278fb032ca0c28b719`, before this checksum-summary update:

| Candidate | Bytes | SHA256 |
|---|---:|---|
| `ov_radiomics-0.1.0-cp39-abi3-win_amd64.whl` | 3725488 | `0ff8767ed854447cfcd0e300ef70b7e9bdacec827c604e4a65f073d0a6086cb3` |
| `ov_radiomics-0.1.0.tar.gz` | 1899118 | `7a591131f8c95fbe765fe3647b7bdd0792718190945b562fd842f382086ef613` |

The release wheel was compiled with `--release --locked` in a previously absent
target directory and installed into a new virtual environment without system
site packages. The backend reported `metrics_backend: rust`; the version,
cancellation, extraction, and split-plan checks passed (13 tests). The complete
installed-wheel suite passed 257 tests with 5 optional-dependency skips and no
xfail. A final clean-source wheel rebuild passed the same 13 focused checks.

The original source archive was unpacked outside Git and installed with
`pip install .` in another new environment. The two acceptance modules were
copied to a separate directory containing no package source and passed all
10 tests against the installed native backend. Cargo naturally removed 16
unused CLI-only lock nodes in that unpacked artifact; every retained dependency
identity and checksum was verified unchanged, as was the repository lockfile.

These hashes identify the exact accepted candidates above. A source archive
containing this changelog has a different digest; its generated CI checksum
manifest is the identity of that later artifact. No archive hash is represented
as a checksum of an archive containing its own checksum.

The user-approved compensated Mean returns 0.5 for the cancellation regression,
matching the independent mathematical mean 0.5. The frozen Python observation
remains 0.0: this deliberately changes that high-dynamic-range compatibility
target without rewriting any frozen observation. Historical benchmark v2 data
remain unchanged and predate that repair. Buffer and parallel optimizations are
separate PRs and are not included in this release-candidate acceptance.

The published `v0.1.0` source tag remains fixed at `bb2d3fe`. It excludes the
PR-7 typed/Arc buffer work, PR-8 Rayon parallelism and PR-9 documentation
engineering, while retaining the earlier constructor temporary-copy repair.
The formal 854-observation Radiomics Benchmark v2 belongs to native snapshot
`48ecb310`, including its CT L2 0.400x result. That historical result is not a
new measurement of the complete `bb2d3fe` tag. No formal whole-tag benchmark
was rerun; later diagnostics keep their own source and wheel identities.
