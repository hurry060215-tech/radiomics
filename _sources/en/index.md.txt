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

# Radiomics documentation

<p><a href="../research-atlas.zh-CN.html">Browse the illustrated research atlas (Chinese) →</a></p>

ov-radiomics is an independent research package with a Rust numerical core,
a Python interface and a separate command-line executable. It supports explicit
subsets of radiomics, clinical modeling and ordinary-image pathology workflows.
It does not establish clinical validity or replace study design and validation.

Start with [installation](installation.md), then run the
[quickstart](quickstart.md). The [tutorial directory](tutorials/index.md) explains
the inputs and limits of each route. Read the
[support matrix](../reference/support-matrix.md) before choosing a backend.
For the fixed public PAT1 CT, median single-thread speed versus PyRadiomics
3.0.1 was **1.991×** for prepared arrays and **1.563×** from NIfTI through export.
See the [final frozen benchmark](../reference/radiomics-benchmark-e058439d.md)
for the machine, parameters and per-case results.

The maintained guides and notebook narratives are primarily in Simplified
Chinese. This English entry point covers installation, first execution,
navigation and ecosystem responsibilities; it does not claim a complete
translation of every reference page.

```{toctree}
:maxdepth: 2

installation
quickstart
tutorials/index
ecosystem
```
