# Ecosystem and responsibilities

[简体中文](../guide/ecosystem.md) · [Installation](installation.md)

The independent package owns feature extraction and modeling through its Rust
core. An optional OmicVerse adapter provides a convenient namespace while
retaining separate installation and licensing boundaries.

## Use the OmicVerse entry point

Try the [dual-entry notebook](../tutorials/12_ov_ct_study.ipynb). Run `ov-radiomics doctor` to check a standalone wheel. Add `--require-ov --json` to require the adapter.

OmicVerse merged [the optional adapter in PR #1096](https://github.com/omicverse/omicverse/pull/1096) on December 20, 2026. [OmicVerse 2.5.0](https://github.com/omicverse/omicverse/releases/tag/v2.5.0) predates the merge and lacks `ov.radiomics`. Check both packages in the active interpreter.

1. Follow the [installation guide](installation.md) to install a matching standalone wheel. Use `import ov_radiomics as rad` for independent analysis.
2. To use the adapter, select an OmicVerse build containing it in the same environment. The tested [upstream source revision](https://github.com/omicverse/omicverse/tree/d8e106a6c00b60861884aad0535a0972cff2bb37) can be evaluated in a separate environment.
3. Check the actual backend and catalog. The 0.1.1 candidate uses native API revision 6. Earlier 0.1.0 builds share a version number, so also verify the artifact digest.

```python
import omicverse as ov

rad = ov.radiomics
print(rad.backend_info())
print(len(rad.Radiomics.from_images(rad.datasets.phantom()).features))  # 107
print(len(rad.recipes.catalog()))  # 16
```

If the namespace is missing, check `"radiomics" in dir(ov)`. For missing workflows or a backend import error, check the wheel source and active environment. The optional `radiomics` dependency group is still inactive in OmicVerse. Try the [16 executable studies](../recipes/index.md).

## Choosing an entry point

| Entry point | Responsibility | Dependency boundary |
|---|---|---|
| `ov.radiology` | DICOM geometry, measurements and image review | Imaging tools maintained by OmicVerse |
| `ov.radiomics` | Optional lazy access to the independent radiomics package | The adapter is maintained in the OmicVerse repository |
| `ov_radiomics` | Declared native feature subset, identified tables, modeling and evaluation | Independently distributed MIT package |
| `radiomics` CLI | File-driven extraction, modeling and prediction | The shared Rust core without Python |

```{mermaid}
flowchart TD
    R[ov.radiology: geometry and review] -->|explicit image and mask inputs| P[Independent ov_radiomics package]
    A[ov.radiomics: optional lazy adapter] -->|optional package installation| P
    P --> C[Shared Rust core]
    L[Independent radiomics CLI] --> C
```

The diagram assigns responsibilities; it does not make DICOM conversion a new
radiomics feature or transform CT voxels into an AnnData expression matrix.
Existing arrays and external embeddings enter only through their documented,
identified contracts. Optional interoperation does not add an OmicVerse runtime
dependency to the independent package.

Use the [workflow comparison](../reference/support-matrix.md) to find a function,
an example and the optional packages needed for a specific task. Start with
the [oblique CT and RTSTRUCT handoff](../reference/user-guide/physical-imaging.md)
or [reopen an imaging cohort](../reference/user-guide/cohort-views.md). The
[additional upstream work](https://github.com/omicverse/omicverse/pull/1156)
covers search, additional exports and report access. Verify that your installed
OV contains these capabilities before relying on them.

The adapter exposes an [explicit set of public names](https://github.com/omicverse/omicverse/blob/d8e106a6c00b60861884aad0535a0972cff2bb37/omicverse/radiomics/__init__.py). Use `rad.io.read_study` and `rad.io.convert_rtstruct` with either entry point. Some standalone functions require a direct import. OmicVerse loads the external package only when an exported workflow is accessed.

The independent package is MIT licensed; OmicVerse is GPL-3.0. The GPL project
may depend on MIT code. GPL implementations must not be copied back and
redistributed as MIT code. See the [contribution policy](../contributing.md).

Read the [native boundaries](../reference/native-boundaries.md) for optional
Python paths, unsupported adapters and explicitly deferred capabilities.
Read the [English installation guide](installation.md) for candidate wheels and
the separate CLI.
