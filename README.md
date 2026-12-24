# radiomics

![Radiomics](https://raw.githubusercontent.com/hurry060215-tech/radiomics/main/website/_static/brand/readme-cover.png)

**ov-radiomics** is an independent Python package with a Rust core for CT and MR feature extraction, clinical modeling, independent validation and survival analysis.

[中文](https://github.com/hurry060215-tech/radiomics/blob/main/README.zh-CN.md) · [Installation](https://hurry060215-tech.github.io/radiomics/latest/en/installation.html) · [Tutorials](https://hurry060215-tech.github.io/radiomics/latest/en/tutorials/index.html) · [16 study notebooks](https://hurry060215-tech.github.io/radiomics/latest/recipes/index.html) · [API](https://hurry060215-tech.github.io/radiomics/latest/reference/api.html)

## Run your first example

Install the wheel for your platform using the installation guide. These two offline examples use a 3D phantom and a separate synthetic cohort.

```python
import ov_radiomics as rad

scan = rad.Radiomics.from_images(rad.datasets.phantom())
print(len(scan.features))  # 107

result = rad.study.analyze_study(None, demo=True)
print(result.metrics[["stage", "model", "auc", "brier"]])
result.save("binary-demo")
```

Open `binary-demo/index.html` for the report. [Python workflows](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/python-cohort.html) · [Windows wizard (Chinese)](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html)

For a complete CT example, run `ov-radiomics recipe 1 --output ct-example` and open `ct-example/index.html`. Use `ov-radiomics recipe 1 --templates --output ct-input` to generate input CSVs for your own study.

**OmicVerse users** can run [the same offline example](https://hurry060215-tech.github.io/radiomics/latest/en/ecosystem.html) through `ov.radiomics` with a compatible build and the standalone wheel. OmicVerse 2.5.0 predates this adapter.

Check the environment with `ov-radiomics doctor`. The default three-dimensional Original study extracts 107 features. Wavelet, LoG and LBP require the `filters` extra. DICOM conversion supports the documented uncompressed, conventional single-frame CT/MR subset. The compensated intensity sum applies to Mean. See [measurement limits and validation](https://hurry060215-tech.github.io/radiomics/latest/validation.html).

## Work with your own data

| What you have | Where to start |
|---|---|
| Images and ROI masks | [Extract features from NIfTI](https://hurry060215-tech.github.io/radiomics/latest/tutorials/09_local_image_features.html) or [import DICOM, RTSTRUCT or SEG](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) |
| Multiscale images | [Wavelet, LoG and LBP features](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/filters.html) |
| A feature table and outcomes | [Feature selection, model comparison and site-level evaluation](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/study.html) |
| Follow-up times and events | [KM, Cox and time-dependent ROC](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/survival.html) |
| A paired public MRI study | [Run patient-level five-fold classification on 233 patients with manual ROIs](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/public-brain-mri.html) |
| A model from another hospital | [Load the inference package, lock predictions and join follow-up outcomes](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html) |

[Supported features](https://hurry060215-tech.github.io/radiomics/latest/reference/support-matrix.html) · [PAT1 benchmarks and conditions (1.991× / 1.563×)](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [Contributing](https://github.com/hurry060215-tech/radiomics/blob/main/CONTRIBUTING.md) · [License](https://github.com/hurry060215-tech/radiomics/blob/main/LICENSE)
