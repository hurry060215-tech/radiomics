---
myst:
  html_meta:
    "property=og:title": "Radiomics · Imaging features and validation"
    "property=og:description": "Open Rust engine for CT/MR radiomics, 107 Original features, DICOM/RTSTRUCT import and external-site validation."
    "property=og:type": "website"
    "property=og:image": "https://hurry060215-tech.github.io/radiomics/latest/_static/brand/social-preview.png"
    "property=og:image:alt": "Radiomics brand artwork with an illustrated synthetic ROI"
    "twitter:card": "summary_large_image"
---

# Radiomics research guide

Extract features from CT or MR images and ROI masks, combine them with clinical data to train a model, and evaluate predictions in an independent cohort.

Follow the [installation guide](installation.md) and run your [first Python extraction](quickstart.md). Windows users can also run the [desktop wizard (Chinese)](../reference/user-guide/local-wizard.md).

[First study with the OV adapter](../tutorials/12_ov_ct_study.ipynb) · [Public MRI example](../tutorials/13_public_brain_mri.ipynb) · [Cohort archives and H5AD](../reference/user-guide/cohort-views.md) · [Standalone and OV comparison](../reference/support-matrix.md)

## Work with your own data

| What you have | Next step |
|---|---|
| Images and ROI masks | [Check NIfTI pairs and extract features](../tutorials/09_local_image_features.ipynb), or [import DICOM and RTSTRUCT](../reference/user-guide/dicom-rtstruct.md). |
| Multiscale analysis | [Choose a filtered feature profile](../reference/user-guide/filters.md). |
| A feature table and outcomes | [Compare binary models](../reference/user-guide/study.md) or [train a multiclass or regression model](../reference/user-guide/training.md). |
| Right-censored follow-up | [Fit and evaluate a Cox model](../reference/user-guide/survival.md). |
| An inference package from another hospital | Use the [desktop wizard](../reference/user-guide/local-wizard.md) to lock predictions and evaluate them when outcomes arrive. |

Run `ov-radiomics recipe 1 --output ct-demo` or choose one of the [16 standalone study notebooks](../recipes/index.md). Each includes synthetic inputs, quality checks, results and a saved-model replay. The notebooks use Chinese explanations and the public Python API.

Browse the [tutorial directory](tutorials/index.md) for additional workflows, the [API](../reference.md) for functions, or the [validation guide](../validation.md) for feature coverage and benchmarks. Most detailed tutorials are in Chinese.

```{toctree}
:maxdepth: 2

installation
quickstart
tutorials/index
ecosystem
```
