# Current support and acceptance boundaries

This matrix describes the implemented research-software scope. Evidence remains
version scoped; neither a development build nor a performance result is a
clinical validation or permission to publish a new package version.

## Standalone and OmicVerse entry points

Use `import ov_radiomics as rad` or `import omicverse as ov`. The OV column
is relative to `ov.radiomics` in the [merged adapter](https://github.com/omicverse/omicverse/blob/d8e106a6c00b60861884aad0535a0972cff2bb37/omicverse/radiomics/__init__.py).
A dash means use the standalone function in the same environment. The
[upstream follow-up](https://github.com/omicverse/omicverse/pull/1156) tracks
discovery, additional exports and report access separately. OV 2.5.0 predates
this adapter. `base` means the independent wheel alone supports the stated
operation. Other names are extras to request on the wheel or source checkout.

<!-- workflow-routes -->
| Research task | `rad` | `ov.radiomics` | Extra | Example | What to check |
|---|---|---|---|---|---|
| First check · 环境 | `doctor` | — | `base` | [Notebook](../website/tutorials/12_ov_ct_study.ipynb) | 107-column phantom and 16 recipes. Optional package discovery alone does not run those algorithms. |
| Load a study · 读表 | `read_study` | `io.read_study` | `base` | [Guide](user-guide/training.md) | Declare identifier, patient, feature and outcome roles. |
| Open results · 重载 | `read` | `Radiomics.load` | `base` | [Guide](user-guide/cohort-views.md) | Use the cohort directory for fitted models. H5AD contains measurements and provenance. |
| DICOM · 序列交接 | `io.from_dicom_series` | `io.from_dicom_series` | `dicom` | [Guide](user-guide/physical-imaging.md) | Single conventional CT or MR series, explicit study IDs and one ROI source. |
| Structures · 勾画 | `io.convert_rtstruct` | `io.convert_rtstruct` | `dicom` | [Guide](user-guide/dicom-rtstruct.md) | Referenced slices and supported planar contours. Check the overlay. |
| Masks · 分割 | `io.convert_seg` | `io.convert_seg` | `dicom` | [Guide](user-guide/dicom-rtstruct.md) | Supported uncompressed SEG with an explicit segment number. |
| Image pair · 影像与 ROI | `Radiomics.from_images` | `Radiomics.from_images` | `base` | [Notebook](../website/tutorials/01_extract.ipynb) | 3D Original has 107 columns. Measurements require verified geometry. |
| Filters · 滤波 | `filters.extract` | `filters.extract` | `filters` | [Guide](user-guide/filters.md) | Install this extra for Wavelet, LoG or LBP. The Original profile needs only the base wheel. |
| Registration · 配准 | `pp.register` | `pp.register` | `registration` | [Guide](user-guide/physical-imaging.md) | Review alignment before comparing visits. |
| Rings · 瘤周 | `regions.extract` | `regions.extract` | `base` | [Notebook](../website/recipes/07_layered_rings.ipynb) | Nonoverlapping shells use physical units. Check truncation. |
| Local texture · 体素图 | `voxel.maps` | `voxel.maps` | `base` | [Guide](user-guide/voxel.md) | Use the CPU backend without optional GPU packages. |
| Habitats · 生境 | `habitat.fit_cohort` | `habitat.fit_cohort` | `base` | [Notebook](../website/recipes/11_habitats.ipynb) | Fit shared clusters on development cases only. GMM and SLIC use the habitat extra. |
| Change · 纵向 | `delta.analyze` | `delta.analyze` | `base` | [Notebook](../website/recipes/10_delta.ipynb) | Match patients, lesions and observations by explicit keys. |
| Reader agreement · 一致性 | `reliability.feature_icc` | `reliability.feature_icc` | `base` | [Script](../examples/real/repeated_roi_icc.py) | Paired reader inputs. Repeated identical masks measure repeatability only. |
| Site correction · 中心校正 | `harmonization.ComBat` | `harmonization.ComBat` | `base` | [Notebook](../website/recipes/15_combat.ipynb) | New sites require separate calibration rows. |
| Binary study · 二分类 | `Radiomics.compare` | `Radiomics.compare` | `base` | [Notebook](../website/tutorials/12_ov_ct_study.ipynb) | Both cv and folds select the fold count. Choose the workflow explicitly when needed. |
| Model comparison · 模型比较 | `ml.compare` | `ml.compare` | `base` | [Notebook](../website/recipes/04_multiclass_ovr.ipynb) | Grouped folds. Additional estimators have their own extras. |
| Native fit · 训练 | `train_models` | `Radiomics.train` | `base` | [Guide](user-guide/python-cohort.md) | Use the study method with declared predictors or the standalone table function. |
| Fusion · 联合模型 | `fit_fusion` | `fit_fusion` | `base` | [Notebook](../website/recipes/03_clinical_fusion.ipynb) | Only aligned training-fold predictions enter the meta model. |
| Lock predictions · 锁定 | `validation.freeze` | `validation.freeze` | `base` | [Notebook](../website/recipes/02_external_validation.ipynb) | Use local identifiers and keep outcomes separate. |
| Follow-up · 接入结局 | `validation.score_site` | `validation.score_site` | `base` | [Script](../examples/real/external_validation.py) | Join one-to-one and record missing follow-up and unverified links. |
| Survival · 生存 | `survival.analyze_survival` | `survival.analyze_survival` | `base` | [Notebook](../website/recipes/13_survival.ipynb) | Right censoring with a declared endpoint and time unit. |
| Penalized Cox · 高维预后 | `survival.compare_survival` | `survival.compare_survival` | `base` | [Notebook](../website/recipes/14_lasso_cox.ipynb) | Optional survival ensembles need the survival-ml extra. |
| Study history · 研究历史 | `recipes.load` | `recipes.load` | `base` | [Guide](user-guide/cohort-views.md) | Reopen a checked research directory before replotting. |
| ROC · 区分度 | `pl.roc` | `pl.roc` | `base` | [Guide](user-guide/plot-and-compare.md) | Reuse held-out predictions. Select a target class for multiclass analysis. |
| Calibration · 校准 | `pl.calibration` | `pl.calibration` | `base` | [Guide](user-guide/plot-and-compare.md) | Keep the same patients when comparing models. |
| Clinical utility · 临床效用 | `pl.dca` | `pl.dca` | `base` | [Guide](user-guide/plot-and-compare.md) | Interpret net benefit within the selected threshold range. |
| LASSO path · 系数路径 | `plot_lasso_path` | — | `base` | [Guide](user-guide/python-cohort.md) | Use this function on a fitted path from the standalone package. |
| LASSO CV · 折内误差 | `plot_lasso_cv` | — | `base` | [Guide](user-guide/python-cohort.md) | Requires the stored fold errors for a fitted path. |
| Explain · 解释 | `explain.tree_shap` | `explain.tree_shap` | `explain` | [Guide](user-guide/explain.md) | Specify the supported fitted estimator and output scale. |
| Pathology · 病理 | `pathology.aggregate` | — | `base` | [Notebook](../website/tutorials/05_patch_patient.ipynb) | Explicit tile, slide and patient IDs. Use the standalone pathology module. |
| Embeddings · 表征 | `interop.from_arrays` | `interop.from_arrays` | `base` | [Notebook](../website/tutorials/06_embedding_overlay.ipynb) | Tile IDs must match the table exactly. |
| H5AD · 影像队列 | `Radiomics.from_anndata` | `Radiomics.from_anndata` | `anndata` | [Guide](user-guide/cohort-views.md) | Dense in-memory measurements. Use interop.from_anndata for pathology tiles. |
| Reports · 报告 | `report.export` | `report.export` | `report` | [Guide](user-guide/plot-and-compare.md) | Excel and Word require the report extra. |
| Public MRI · 公开研究 | `datasets.public_brain_mri` | `datasets.public_brain_mri` | `public-mri` | [Notebook](../website/tutorials/13_public_brain_mri.ipynb) | Independently obtain the paired public dataset. The five supplied folds assess internal validation only. |
<!-- /workflow-routes -->

All routes above are checked against the installed package and the pinned OV
checkout. Object availability and actual study execution are recorded
separately. See [the 16 end-to-end examples](../website/recipes/index.md) for
the inputs, saved artifacts and limits of each study.

## Numerical methods and scope

| Area | Native support | Evidence / boundary |
|---|---|---|
| Image input | Scalar 2D/3D NIfTI, `.nii/.nii.gz`, full affine and units | Geometry/round-trip/invalid-input tests; public CT compatibility. Unsliced 4D, complex and multichannel NIfTI are errors. |
| Preparation / ROI | Explicit crop, spacing/reference resampling, clipping/scaling, label/components/dilation, anisotropic mm rings | Shared Rust operations; mask nearest-neighbor only; physical distance rejects unknown units/shear. |
| Image features | Default `python_golden_v1`: 55 named intensity/texture features + 11 basic shape. Opt-in `python_original93_v1`: 93 intensity/texture. In 3D, `python_original_v1`: 93 + 14 mesh/PCA shape = 107 | [Feature contracts and numerical validation](features-native.md); mesh measurements require known units and orthogonal axes. |
| Filtered profiles | Rust NIfTI loading, intensity transforms, gradient and measurement kernels | [Python profiles](user-guide/filters.md) use optional Wavelet, LoG and LBP adapters. Standard 1,130 and all 1,967 in the documented 3D configurations. |
| Cohort analysis | Native patient folds, mRMR, RFE, grouped sparse paths, calibrated evaluation and classification | [Study report](user-guide/study.md) with effect sizes, training-only odds ratios, SHAP on Logistic log odds, center sensitivity and matched held-out comparison. |
| Right-censored endpoints | KM, log-rank, Cox, LASSO and Elastic Net paths, Harrell and Uno C, IPCW ROC, IBS, DCA, calibration and PH diagnostics | [Survival comparison](user-guide/survival.md) with per-fold screening, optional survival forests and boosting. Competing risks use Aalen–Johansen incidence. |
| Planar and regional measurements | 102 planar measurements, 93 pooled 2.5D features, multi-label lesions and consecutive physical rings | [Definitions, dimensionality and slice axes](user-guide/regions.md) |
| Local maps and habitats | Rust multi-radius voxel maps, connected components, KMeans and spatial heterogeneity | [Voxel maps](user-guide/voxel.md) with optional Torch CUDA. [Habitats](user-guide/habitat.md) support GMM and SLIC through optional dependencies. |
| Table I/O | CSV/Parquet with explicit ID/outcome/feature roles, strict joins, missing markers and manifests | Rust parser; Python `read_study` / `FeatureTable.read` views do not require pyarrow. |
| Preprocessing / selection | Median/mode, one-hot, Standard/MinMax/Robust, variance, Pearson redundancy, task-specific univariate/BH/sparse selection | Train-only fitted state; all-missing/unknown category/zero-feature errors. |
| Models | Binary/multinomial LR, OLS/Ridge regression, KNN, classification GaussianNB, CART RandomForest | Three-task frozen predictions/objectives/convergence; forest exact small trees and separate behavioral thresholds. |
| Validation / fusion | Patient-level plans, nested finite grids, weighted probabilities, verified OOF Logistic/softmax fusion | Actual patient sets and classes checked; held-out perturbations cannot alter fits/OOF; external cohort identities retained. |
| Clinical / evaluation | Observed baseline, t/Welch/MW/KW/chi-square/Fisher, complete-case Logit OR/Wald CI, typed ICC, three-task metrics and patient bootstrap | Native CDF/quantile/random-index paths; separation/rank/convergence errors; DeLong/DCA/H–L remain binary. Calibration curves do not claim fitted recalibration. |
| Multisequence and longitudinal imaging | Keyed feature fusion, shared patient folds, visit pairs, measurement cache and resumable extraction | [Imaging workflows](user-guide/physical-imaging.md) include optional NRRD, MetaImage, N4 and registration. [DICOM](user-guide/dicom-rtstruct.md) covers the documented RTSTRUCT and SEG subsets. |
| Multicenter correction | Frozen training-site transformations, covariates and batch diagnostics | [ComBat](user-guide/harmonization.md) requires a documented calibration design. No automatic calibration on evaluation patients. |
| OV integration | [Study archive and H5AD](user-guide/cohort-views.md), [DICOM series conversion](user-guide/physical-imaging.md) and [public MRI study](user-guide/public-brain-mri.md) | Dense sample-by-feature matrices. Patient-grouped internal CV. OV remains optional. |
| Complete studies | 16 [standalone recipes](user-guide/recipes.md) with CSV templates, figures, saved models and unlabeled replay | Synthetic studies test reproducibility. External validation requires independently sourced observations and outcomes. |
| Pathology pixels | RGB8 PNG/JPEG, supported single-page TIFF, streamed patches, raw QC, fixed color histograms/circular Hue, gray textures, provided-mask objects | No implicit RGB/bit-depth conversion; padding excluded; instance counts remain patch local. |
| Pathology hierarchy/maps | Tile-ID alignment, tile→slide→patient summaries, explicit weights, real tile scores, overlap means/counts and block outputs | Empty/excluded parents preserved; patient probabilities cannot be broadcast into local maps. |
| Native interfaces | Shared Rust core, PyO3 conversion boundary and Python-free CLI | Explicit Rust/auto never fall back to reference algorithms. Portable supervised `.rad` models; typed habitat JSON. |
| Multi-model comparison | [Grouped nested and repeated CV](user-guide/ml.md), optional tuning, stability, imbalance handling, measured resources and fitted state | 16 binary and multiclass choices and 14 regression choices across native and optional libraries. Inspect `rad.ml.models(task)` in the target environment. |
| Increment and explanation | Paired bootstrap AUC gain, Brier reduction, categorical/continuous NRI, IDI, prediction decomposition and [TreeSHAP](user-guide/explain.md) | Each paired comparison uses the same patients. Tree output units depend on the estimator. |
| Figures and export | [Plotting and reports](user-guide/plot-and-compare.md) cover ROC, PR, calibration, decision curves, survival, effects and stability | CSV, PDF, SVG, PNG and HTML, with optional Excel and Word. |

## Optional external adapters

The legacy Python reference/extra-model path remains explicitly optional, with
lazy sklearn/SciPy/statsmodels/PyRadiomics/joblib imports. Their availability does
not count as native implementation. Base native tests omit these packages.

Actual pinned AnnData/WSIData dense, in-memory metadata/H5AD adaptation was
tested with real containers, geometry, table IDs, historical snapshots and MPP.
See [the precise environment and limitations](optional-interop-acceptance.md).
This is not complete WSIData dependency, backed/sparse, decoder or training
coverage. Ordinary arrays and the basic pathology path work without these packages.

External masks, registered images, filtered features and embeddings may enter
the declared contracts. The package does not train an image segmentation
network or infer the origin of external features.

## Standards and performance

The [native capability boundaries](native-boundaries.md) page states the native,
optional-Python and deferred scope. The [Rust decision](rust-backend-decision.md)
evaluates speed, peak memory and numerical error separately. The
[scalar audit](scalar-accuracy-audit.md) preserves the original cancellation
observations and documents the user-approved Mean repair: current native Mean
is **0.5**, equal to the independent mathematical reference, while the frozen
public PyRadiomics 3.0.1 observation remains **0.0**. That intentional difference
is not a claim of universal Python compatibility.

`python_golden_v1` identifies validation against the frozen public PyRadiomics
3.0.1 fixtures and configurations at the original `atol=1e-10, rtol=1e-8`.
It does not guarantee matching public 3.0.1 outputs for every possible input.
Only Mean accumulation uses Neumaier compensation. Variance, Skewness and
Kurtosis central-moment sums, other feature sums, and directional sum/count
reductions retain their original naive accumulation. A more stable Mean can
change dependent moments without making their accumulators, the whole
first-order family, or directional aggregation mathematically exact.

The independent IBSI digital checks are separately scoped: 54 selected features
conform in the declared configurations; raw Kurtosis differs from excess kurtosis
and remains explicitly nonconformant. Public CT numerical compatibility does not
claim IBSI CT configuration conformance. There is no blanket IBSI certification.

The [final frozen Radiomics benchmark](radiomics-benchmark-e058439d.md) covers 60
configurations and 854 observations. All 10 declared speed targets passed. On
the fixed public PAT1 CT on Windows x86-64, the median single-thread speed ratios
were **1.991×** for prepared arrays and **1.563×** from source NIfTI through export
relative to PyRadiomics 3.0.1. The [historical snapshot](radiomics-benchmark-v2-results.md)
records 0.400× and 1.225× for those two paths. The separate
[L5 report](deployment-benchmark-v2-results.md) measures only its declared startup
endpoints, one offline payload install and logical footprint. Complete dependency
installation cost and allocator counts remain unmeasured. The separate
[ML/Statistics and Pathology report](learning-pathology-benchmark-v2-results.md)
retains all224 observations and per-row distributions. Its declared workloads
passed the1.10 runtime/1.20 RSS engineering targets; near-equal regression warm
runtime is not advertised as acceleration. Windows launcher supervision limits
are explicit in the reports and do not imply strict process containment.

## Optional file conversion

The [DICOM adapter](user-guide/dicom-rtstruct.md) supports classic uncompressed single-frame CT/MR with a selected closed RTSTRUCT ROI or a same-grid uncompressed binary/fractional SEG segment. The [physical image workflow](user-guide/physical-imaging.md) covers NRRD and MetaImage, N4, rigid/affine/B-spline registration with propagated masks, multi-phase comparisons, streaming and resumption. Registration uses optional SimpleITK.

[ComBat](user-guide/harmonization.md) fits center-specific location and scale on development rows, with empirical priors, reference sites, additive spline effects and explicit new-site calibration.

## Local research wizard

From a checkout or unpacked source distribution, run `python examples/wizard/app.py`
using the installed package and a Python interpreter with Tk. The Chinese wizard
runs file-driven workflows locally, retains their commands and parameters, and
links their outputs. Projects group the file-driven workflows for cohorts, filtered
profiles, single-series DICOM import, paired regions, Delta, ICC, model comparison,
survival and blinded validation. See the [local guide](user-guide/local-wizard.md).

## Deferred, without placeholder implementations

General WSI/KFB/vendor decoding;
complex stain separation; general fractal descriptors;
Fine–Gray regression and time-varying covariates; deep training/automatic segmentation/MIL;
automatic paper generation remains outside this round.

Formal PyPI/crates.io publication and version changes
require separate authorization. The six executable tutorials are documented in
[native Python workflows](python-native.md); the [completion audit](completion-audit.md)
tracks remaining delivery gates rather than redefining completion around this matrix.
