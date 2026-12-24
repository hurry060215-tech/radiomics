# API reference

Import with `import ov_radiomics as rad`. The base wheel uses the Rust core for
`check_images`, `extract`, `FeatureSelector`, `train_models`, `baseline_table`,
`univariate_logistic` and `multivariable_logistic`. On these entries the default
is `backend="rust"`. The explicit `"auto"` choice also requires the native
capability. A missing extension or unsupported option raises an error.

For a previous independent-row analysis, select `backend="python"` on the
selector and training call, and on any clinical and image calls that use
reference libraries. Install the appropriate [optional dependencies](legacy-python.md).
`split_data` and `make_classifier` are Python-only helpers. Omitting the backend
on these two helpers is deprecated. Evaluation and fusion infer the backend
from the supplied result objects. Mixing native and reference components is rejected.

| Operation | Native default | Explicit Python reference |
|---|---|---|
| Image input | NIfTI geometry and ROI checks. Supply `bin_width`, `bin_count` or a native extraction configuration. | SimpleITK checks and PyRadiomics settings or YAML |
| Feature selection | Training-fold median imputation. Binary L1 Logistic with a fixed default `alpha=0.01`. Use `alphas` inside grouped training to tune. | Drop incomplete training columns by default, or set `missing="median"`. Squared-loss LASSO with inner CV by default. |
| Training | Patient-grouped binary, multiclass or regression pipelines. Save typed `.rad` bundles. | Binary classification on independent patient rows with explicit train/test labels. Save trusted sklearn pipelines using joblib. |
| Binary predictions | `probability` is the second ordered class. `probability::<label>` holds each class score. Identified outputs include patient and cohort provenance. | `probability` is the positive-class score. `y_true` uses 0/1. Held-out and apparent rows have `group`, OOF rows have `fold`. |

For binary inputs with labels such as `"case"` and `"other"`, pass
`positive_label="case"` on the selector or training call. A supplied class
order is negative then positive. The selector, model and split plan must agree.
The default positive class is 1 when no order or label is supplied. Fit a direct
selector only on development rows. For performance estimates pass an unfitted
selector to `train_models` so preprocessing is refitted within each fold.

See the [workflow comparison](support-matrix.md) for corresponding OV entry points, examples and dependencies.

## Current native interfaces

Start with [Radiomics and offline datasets](user-guide/python-cohort.md). The
installed Python package also exposes [filtered extraction](user-guide/filters.md),
[binary comparisons](user-guide/study.md) and [survival](user-guide/survival.md).
These workflows use native computation by default. `ov-radiomics --help` lists
the Python console entry points. The standalone Rust executable is `radiomics`.

## Research workflows

Use [`rad.read` and the study object](user-guide/cohort-views.md) for persistent analysis. `rad.settings.Settings` scopes parameters to explicit calls. `rad.tl` selects statistical, training and survival operations. For raw images from an OV reading session use [`rad.io.from_dicom_series`](user-guide/physical-imaging.md).

| Public entry point | Task |
|---|---|
| [`rad.recipes` and `rad.validation`](user-guide/recipes.md) | Generate blank study inputs, run a study, reload predictors or lock external-site results |
| [`rad.io`, `rad.pp`, `rad.features` and `rad.multimodal`](user-guide/physical-imaging.md) | Read scans, prepare an image, resume extraction, align sequences or compare views |
| [`rad.regions`](user-guide/regions.md), [`rad.voxel`](user-guide/voxel.md) and [`rad.habitat`](user-guide/habitat.md) | Extract 2D, pooled 2.5D or 3D features, measure physical rings and fit shared subregions |
| [`rad.harmonization`](user-guide/harmonization.md) and [`rad.delta`](user-guide/physical-imaging.md) | Apply a frozen batch correction or pair visits by lesion |
| [`rad.ml`](user-guide/ml.md), [`rad.explain`](user-guide/explain.md) and [`rad.survival`](user-guide/survival.md) | Compare grouped models, attribute predictions or evaluate censored endpoints |
| [`rad.evaluation`, `rad.pl` and `rad.report`](user-guide/plot-and-compare.md) | Estimate clinical increments, build manuscript figures and export fitted results |

For a custom Matplotlib figure, import `ov_radiomics.plot_style`. Its `style_axes(ax)`
styles a single supplied axis. Use `CATEGORICAL` for groups, `SEQUENTIAL` for magnitudes,
and `DIVERGING` with a neutral midpoint for signed measurements. The `COLORS` dictionary
includes `positive`, `negative`, `neutral`, and `ink` for explicit role mappings.

- [Image preparation and geometry](image-native.md), [feature subset and profiles](features-native.md),
  [cohort extraction](native-extraction.md), [CSV/Parquet roles and joins](table-io-native.md).
- [Grouped three-task learning and portable .rad files](learning-native.md),
  [models/objectives](models-native.md), [screening](preprocessing-native.md),
  [evaluation](evaluation-native.md), [clinical inference](clinical-native.md),
  [baseline tables](baseline-native.md), [typed ICC](reliability-native.md).
- [Thin external/WSIData adapters](interop.md), [native Python workflows](python-native.md)
  and [CLI commands](cli-workflows-native.md).

Native sample IDs are unique; patients may have multiple lesions/slides. Every
fitted stage uses the actual patient sets in the shared SplitPlan, including
inner tuning and fusion. External cohorts remain distinct. Models store ordered
features/classes, preprocessing/selection/model state, threshold and training
provenance. `rad.load_model(path).predict(dataframe)` supports outcome-free
pipeline prediction, including feature-column reordering. Native `evaluate`
defaults to patient aggregation and the saved model threshold; a standalone
binary PredictionTable requires an explicit saved threshold. Macro/micro/weighted
summaries are flattened and complete native reports remain in DataFrame
`attrs['native_reports']`.

Clinical tables on both backends default to `analysis_unit="patient"`. Supply
distinct, nonempty patient identifiers in `patient_id` or specify the column name
with `patient_id="subject"`. Without a patient column, the sample identifier
(`id_col="ID"` by default) must represent an independent patient. Identity checks
precede exclusions. Explicit `analysis_unit="sample"` records a row-level
analysis with no correction for within-patient dependence.

`baseline_table` requires observed outcomes and summarizes each feature's
observed values separately. For each class, columns named `class_<label>_n`
and `class_<label>_missing` give the denominator and excluded count. Numeric
summaries include mean, sample SD, median, Q1 and Q3. Categorical counts and
proportions use the observed denominator. The `test` and `p_value` columns
refer to comparisons within each cohort. A missing group yields an undefined
P value. Automatic tests use Mann–Whitney or Kruskal–Wallis for continuous
features, and Pearson chi-square or Fisher's exact test for sparse 2×2 tables.

Clinical Logistic uses complete cases per fitted model, with `positive_label=1`
by default. Both engines report `term`, `coefficient`, `standard_error`, `z`,
`p_value`, `odds_ratio`, `ci_low` and `ci_high` for the model's Wald interval.
Multivariable results expose `.table`, `.n_used`, `.n_dropped`, `.reference` and
an engine-specific `.model`. The univariate table adds `feature`, `n_used` and
`n_dropped` for each fit.

`plot_nomogram` accepts native binary Logistic fusion results and reloaded fusion
bundles, reading saved coefficients without fitting. `plot_cv_results` accepts
binary AUC, multiclass macro OvR AUC and regression RMSE, with an explicit metric
for generic score tables. These plots need no sklearn/seaborn. Other legacy
selector-path/Rad-score and learning-curve views retain their stated limits; see
the [native capability boundaries](native-boundaries.md).

## Generated public API

The callable and class reference is generated with Sphinx apidoc and autosummary
from `ov_radiomics.__all__`. Documentation generation does not recursively
inspect backend modules. The two lazy optional result aliases retain explicitly
labeled static entries without importing their reference implementations.

```{toctree}
:maxdepth: 1

api/ov_radiomics
```

Generate the maintained sources and public API before building the site:

```bash
python tools/build_website_sources.py
python tools/build_api_sources.py
python -m sphinx -W --keep-going -b html website website/_build/html
```

Native semantics, input roles, saved model contracts and known limitations remain
in the linked native guides and [support matrix](support-matrix.md). The
[legacy Python guide](legacy-python.md) describes optional estimator objects and
its independent-row workflow; historical interfaces are not native promises.
