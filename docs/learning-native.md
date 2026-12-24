# Patient-grouped native learning

## Measurement protocols at prediction

Native study specifications can carry an optional name-keyed input protocol. The same object is
accepted by Python `train_models(..., backend="rust", input_protocol=...)`, `bundle.predict`,
and `bundle.predict_proba`. A loaded study carries the protocol in its DataFrame attributes.
For example, declare a volume measurement as follows.

```json
{"schema_version":1,"features":{"volume":{"definition":"voxel-counting volume","unit":"mm3","roi":{"label":1},"discretization":"not_applicable","normalization":"none","implementation":"study-protocol-v1"}}}
```

The full audit model keeps declarations for required inputs and numerical ranges
and missing counts from training. Current external inference packages omit source
minima and maxima from drift references. The recipient records
`training_range_status="not_verified"` when these bounds are unavailable.
Older packages with bounds remain readable. Review all fitted settings before sharing. Reordering columns or declarations preserves alignment.
`bundle.check_input_protocol(protocol)` returns `compatible`, `conflict`, or `unknown`, with
expected and supplied values for each conflicting or missing field. A known conflict stops
prediction. Missing evidence remains visible and permits historical models and external tables
to be scored. Identified Python predictions expose `input_protocol_report`; CLI `predict`
writes `input_protocol_report.json` for the pipeline or its named fusion components.
For a native feature table the reader imports available definition, unit, and measurement
parameters. Supply unrecorded facts explicitly; a conflicting declaration is rejected.

## Sending a fitted classifier to another site

Keep the full `.rad` at the source site. Export a separate `radiomics.external-inference`
schema-one file and apply it to unlabeled, independently identified patients.

```python
import ov_radiomics as rad

model = rad.load_model("hospital-a.rad")
model.export_inference("hospital-a.rad-inference")
deploy = rad.load_inference("hospital-a.rad-inference")
external = rad.read_study("hospital-b.json", task=deploy.manifest["task"])
prediction = deploy.predict_study(external.to_dict()["data"])
```

The CLI equivalents are `radiomics export-inference --model hospital-a.rad --output hospital-a.rad-inference`
and `radiomics predict --model hospital-a.rad-inference --data hospital-b.json --output predictions`.
For fusion, pass the same named component study map used by the full model. Both formats reuse
the same transform, logistic, aggregation and fusion kernels. This export accepts fitted
Logistic components, including categorical transforms and selected features. A package cannot
check whether an externally named patient actually occurred in training; that check belongs to
the originating institution. See [data handling](../SECURITY.md) before sharing.

`learning::train` and `learning::predict` use the same Rust preprocessing,
selection, model and metric implementations. Python and CLI call this shared
workflow; executable user entry points are described in the [file guide](user-guide/file-workflows.md).
Inputs are typed `StudyData` (sample metadata, cohort assignments, `TabularData`,
and a separate named outcome). IDs, outcome and cohort columns cannot enter
the numerical features. Binary/multiclass class order is explicit.

`SplitPlan` contains actual patient sets for each outer and inner fold, the final
inner folds, sample/patient/class/center mappings and seed/method. Generated plans
use the versioned SHA256 scheme; externally specified partitions use
`explicit-patient-partitions-v1`. Both validate complete, nonoverlapping cohorts
and partitions, class presence and patient exclusion. Equal fold numbers alone
never prove shared training provenance.

`TrainingConfig` contains named finite candidate grids. Each `PipelineSpec`
declares imputation/encoding/scaling, optional selection and an explicit native
model specification. Each inner fold refits the entire pipeline on its training
patients. Each outer fold selects its candidate using only its inner folds,
refits on its outer training patients, then predicts its excluded patients.
Final candidate selection uses the final inner folds within the entire training
cohort. The test and multiple external cohorts remain prediction-only, including
when external outcomes are absent or use labels unknown to the training model.
Evaluation must separately reject unknown observed classes.

Default comparison conventions are binary ROC AUC, multiclass macro OvR ROC AUC,
and regression RMSE. With `scoring_unit=patient`, sample predictions are averaged within each
patient. With `fit_unit=tile`, tile predictions are averaged within each slide and slide means
are averaged within each patient. Inner tuning, outer folds and patient reports share this rule.
Outcomes within each patient must agree. `sample` scoring is explicit for sample-level outcomes. Fold metrics
have equal weight. `selection_tie_atol` is an explicit saved field (the frozen
workflow uses 1e-12); ties retain candidate order. A single fixed candidate does
not invent inner CV scores or perform needless selection. Candidate failures,
zero selected features, missing classes, unknown encoded categories and
nonconvergence are errors, not silently skipped grid points.

Preprocessing preserves original population variances before scaling and passes
them to the selector, so Standard scaling does not rescue low-variance columns.
All univariate tests, BH, correlations, sparse solvers and models use the common
native implementations. No Python/reference library or nested thread pool is
called. `n_jobs` controls only the outer model pool; output ordering is fixed.
Input sample order is canonicalized by sample ID before fitting.

Each inner and outer fit records actual training patients/sample IDs, pipeline
configuration, fitted preprocessing/selection, optimizer report and state digest.
OOF rows identify their patient-excluding source fit. Result validation checks
cohort/sample/class/unit identity, inner and outer partitions, configuration and
tuning provenance, and prediction source hashes. A fitted `.rad` pipeline contains
typed state, required feature order, class order, threshold, complete SplitPlan,
training configuration and implementation digest. Unknown schema/types, missing
features and invalid/nonconverged state are rejected. Input columns can be
reordered by name; fitted values are never recomputed during prediction.

`fit_unit` is saved and cannot be changed into a different prediction level on
load. Patient-level pipelines require one feature row per patient. Slide/tile
units require explicit slide identity. A patient prediction is therefore not a
tile score and cannot be broadcast into a local pathology map. Standalone
external prediction rejects overlap with fitted training patients; apparent
training predictions must retain their actual `train` cohort identity.

The frozen workflow uses 48 training, 12 test and 6 unlabeled external patients,
with two lesions per patient, three outer folds and two inner folds. Independent
Python references were frozen before orchestration implementation. Tests compare
all inner preprocessing statistics, candidate choices, fold metrics, OOF and
final predictions for all three tasks. Altering holdout/external features and
outcomes cannot change fitted state, threshold, selection or OOF. Row reorder and
outer worker counts preserve state/output. Portable model save/load predicts
without outcomes. These are software acceptance data, not clinical performance.

Outer CV scores used for model comparison have selection uncertainty. Training
predictions are apparent. A final held-out cohort remains necessary for evaluation;
this workflow does not turn OOF scores used to fit a fusion model into unbiased
validation of that fusion model. See [Benchmark v2](benchmark-v2.md) for separate
correctness/deployment gates and performance reporting.

`learning::fit_fusion` supports explicit weighted probability averaging and a
native Logistic/softmax meta model. Named components must share the full validated
SplitPlan, including actual inner/outer patient sets; matching outer fold numbers
alone is insufficient. Base OOF predictions become one row per training patient
before meta fitting. Binary meta input uses each positive-class probability;
multiclass input preserves every ordered component/class probability. Weights are
explicit nonnegative relative weights divided by their sum. Meta fitting uses no
extra scaling and never reads held-out outcomes. Its training output is marked
`apparent_meta_training`; fixed-weight OOF output is labeled separately.

Portable fusion state stores fitted base models and training-only OOF provenance,
not held-out feature values or predictions. Changing test/external features and
labels therefore cannot change the saved fusion model. `predict_fusion` takes
the exact named raw component inputs, validates schemas, aggregates genuine base
predictions to patients, and returns patient-level output. Patient probabilities
cannot become local pathology scores. New external cohorts are mutually patient
disjoint as well as disjoint from fitted training patients.
