# radiomics

![Radiomics](website/_static/brand/readme-cover.png)

**Extract features from CT or MR images and ROI masks, train models with clinical data, and evaluate them on an independent cohort.** Use the Chinese desktop wizard, Python or the command line.

[中文](README.zh-CN.md) · [Installation](https://hurry060215-tech.github.io/radiomics/latest/en/installation.html) · [Tutorials](https://hurry060215-tech.github.io/radiomics/latest/en/tutorials/index.html) · [API](https://hurry060215-tech.github.io/radiomics/latest/reference/api.html)

## Run your first example

On Windows, follow the [desktop wizard guide (Chinese)](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html) to download and unpack the candidate kit. Double-click `Radiomics.cmd` and choose **运行示例** (Run example). The kit requires 64-bit Python 3.9–3.12 with Tk. Explore ROI overlays, a 107-feature table and a model comparison report for 64 simulated cases.

For Python, follow the installation guide and run the [first extraction example](https://hurry060215-tech.github.io/radiomics/latest/en/quickstart.html).

## Work with your own data

| What you have | Where to start |
|---|---|
| Images and ROI masks | [Extract features from NIfTI](https://hurry060215-tech.github.io/radiomics/latest/tutorials/09_local_image_features.html) or [import DICOM and RTSTRUCT](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) |
| A feature table and outcomes | [Split by patient, train and evaluate a model](https://hurry060215-tech.github.io/radiomics/latest/tutorials/10_local_modeling.html) |
| A model from another hospital | [Load the inference package, lock predictions and join follow-up outcomes](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html) |

[Supported features](https://hurry060215-tech.github.io/radiomics/latest/reference/support-matrix.html) · [PAT1 benchmarks and conditions (1.991× / 1.563×)](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)
