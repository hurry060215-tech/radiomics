# Quickstart

[English home](index.md) · [简体中文](../quickstart.md)

Install a matching candidate wheel or build the maintained source as described
in [installation](installation.md). A source tag or Actions artifact does not
mean the package is available on PyPI. Check the actual runtime first:

```python
import ov_radiomics as rad

print(rad.__version__)
print(rad.backend_info())
```

Expect `metrics_backend='rust'` and `native_compatible=True` with the current
native build. If the extension is missing or incompatible with the source tree,
rebuild in the active environment with `python -m maturin develop --release`.

Choose a [research notebook](../recipes/index.md) or run `ov-radiomics recipe 1 --output ct-example` for an offline study. Use `ov-radiomics recipe 1 --templates --output ct-input` for blank input tables.

## Run an offline study

```python
import ov_radiomics as rad

scan = rad.Radiomics.from_images(rad.datasets.phantom())
print(len(scan.features))  # 107
study = rad.study.analyze_study(None, demo=True)
print(study.metrics[["stage", "model", "auc", "brier"]])
study.save("binary-demo")
```

The 3D phantom and the simulated cohort are separate examples. Open
`binary-demo/index.html` for the model comparison. Run `ov-radiomics survival --demo --output survival-demo`
to explore right-censored follow-up. Both examples use the base wheel.

## Extract from a small, explicit array

This synthetic example demonstrates geometry and feature extraction. Its
numbers are software checks, not clinical evidence or recommended imaging settings.

```{literalinclude} ../_static/wheel_quickstart.py
:language: python
```

{download}`Download this example <../_static/wheel_quickstart.py>` to run it from any directory.

The image and mask share explicit geometry. The mean is 2.0 for these six
voxels. Do not infer alignment from array dimensions alone for real images.

## Run a complete file workflow

From a full source checkout, use a new output directory for each run:

```bash
python examples/native/01_extract.py --output artifacts/first-extraction
python examples/real/nifti_extract.py --help
python examples/real/train_table.py train --help
python examples/real/train_table.py predict --help
python examples/real/patch_features.py --help
```

Provide genuine sample and patient IDs, image/mask pairs, explicit column roles,
observed outcomes and predeclared cohorts. Fit preprocessing and feature
selection within patient-grouped training splits. Held-out and external cohorts
must reuse the fitted training state. Never derive outcomes from filenames or
use held-out outcomes to select a model or threshold.

Continue with the [tutorials](tutorials/index.md),
[input contracts](../reference/user-guide/input-contracts.md),
[file workflows](../reference/user-guide/file-workflows.md), and
[result interpretation](../reference/user-guide/results-and-errors.md).
