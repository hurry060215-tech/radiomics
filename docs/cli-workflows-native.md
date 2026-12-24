# Native learning CLI workflows

The `train` and `predict` command adapters call the same Rust table loader,
patient-grouped learning workflow and typed `.rad` loader as the Python boundary.
They do not import or invoke Python, sklearn or a subprocess analysis backend.
Command settings, input load reports and numerical provenance are exported as
separate artifacts.

The native executable also supports [survival requests](user-guide/survival.md)
with `radiomics survival --input request.json --output result.json`. The
Python wheel installs a separate `ov-radiomics` command for file-based
`extract`, `study`, `survival`, `icc` and `dicom` workflows.

## Train

```sh
radiomics train --data study.json --config training.json --output radiomics-models
radiomics train --data study.json --config training.json \
  --split-plan split_plan.json --output radiomics-models
```

`--data` is a schema-one `StudyTableSpec` JSON file. Its CSV/Parquet and auxiliary
paths are resolved relative to that specification, including a bare filename.
`--config` is a full native `TrainingConfig`: task, explicit class order,
fit/scoring units, threshold and finite candidate grids remain explicit.

Without a supplied plan, defaults are five outer folds, three inner folds, seed
zero and one outer worker. `--outer-cv`, `--inner-cv`, `--seed` and `--n-jobs`
make those choices explicit. A supplied plan is validated against the actual
study and used without regeneration; its seed/folds are saved as the effective
settings. Insufficient patient/class counts or an incompatible plan are errors,
not reasons to search for a favorable split.

The output contains:

- `split_plan.json`, full `training.json`, independent `load_report.json` and
  `command_config.json`.
- One `model-NNN.rad` per requested model, with actual model names mapped in
  `summary.json` rather than used as filesystem paths.
- Model-specific OOF and final prediction JSON/CSV, outer CV audit JSON and a
  compact CV CSV linking scores to their fitted training provenance.
- Best model filename, comparison metric and direction, class order and the
  declared fit/scoring units in `summary.json`.

Regression RMSE is minimized, while binary AUC and multiclass macro OvR AUC are
maximized. The CLI does not negate metrics or add a second selection routine.
Full fitted audit states and patient sets remain in the native training result.
Input file SHA values can include held-out data, so they remain in the separate
load report rather than being inserted into the fitted model. Changing held-out
features/labels therefore does not alter fitted `.rad` state.

## Predict

```sh
radiomics predict --model radiomics-models/model-000.rad \
  --data external-study.json --output radiomics-predictions
```

For a pipeline model, `--data` is a `StudyTableSpec`. An omitted outcome column
loads `Outcome::Unlabeled`; prediction does not fit or impute new training
statistics. Required features are aligned through the saved native pipeline.
The model's fitted prediction unit is retained; the command does not broadcast
a patient probability onto samples or tiles.

The manifest's explicit `model_kind` selects the pipeline or fusion typed
loader. Unknown model/schema kinds fail. For a fusion model, the input file is
schema one with a `components` map from exactly the fitted component names to
their study-spec paths. Each nested study resolves its own source paths relative
to that study spec. Duplicate, missing or extra component names are errors.
The core checks component identities, patient overlap and fitted provenance.

Prediction outputs are `predictions.json`, `predictions.csv`, separate load
reports and `prediction_metadata.json`, including task/class order, actual unit,
model threshold and a `fit_performed=false` marker. CSV probability columns are
named with their class labels and escaped by the CSV library. Regression values
and full sample/patient/slide/tile/cohort/fold/training-source identities are
retained. Unlabeled prediction is a normal successful state.

## Output and executable checks

Use a fresh output directory or pass `--overwrite` to update known command files.
Evaluation preflights the output directory before loading tables and checks the
data-dependent filenames before bootstrapping. Writers stage complete files
under unique names on the destination filesystem. New output directories appear
by rename. During an overwrite the CLI retains unrelated files, replaces files
one at a time and attempts to restore prior contents on a publication error.
Readers should wait for the command to finish. Avoid concurrent processes
overwriting the same destination. Single-file creation without overwrite uses
filesystem hard links to prevent a competing writer from losing a result.

Integration tests execute the compiled CLI with PATH restricted to an empty
directory. All three tasks train, save and predict from CSV and Parquet, with
identical `.rad` state across formats and identical labeled/unlabeled predictions.
They also verify preserved supplied plans, scoped overwrite, user-note
preservation, unknown schema/kind errors, bare relative paths and fitted-state
invariance after held-out file changes. These are native subprocess tests, not
Python wrappers or mocked command calls.

## Explicit center evaluation

```sh
radiomics evaluate --predictions predictions.json --data study.json \
  --by-center --prediction-unit patient --output evaluation-by-center
```

The default overall/cohort evaluation is retained. `--by-center` adds indexed
center-specific prediction JSON/CSV, alignment reports, per-cohort metrics,
curves and intervals, with center/cohort names recorded separately in summary
metadata. Center names are data and never become filesystem path components.
Training, test and multiple external cohort identities are preserved rather
than renamed into a center label. Unlabeled cohorts stay prediction-only.

Center partitions are formed from **actual source prediction units before**
the existing native patient aggregation. Genuine sample/tile/slide predictions
can therefore support separate center-level patient scores. They still use the
same tile→slide→equal-slide patient rule and native metrics/bootstrap routines;
there is no second numerical implementation. Each center's patient table is
saved separately, so one patient observed at multiple centers is not duplicated
inside a single canonical patient-unit PredictionTable.

Each predicted source unit needs one nonempty known center in the supplied study
metadata. An already aggregated patient/slide score with mixed or missing center
metadata errors explicitly; it cannot be broadcast or decomposed into center
scores. Patient scores with an unambiguous recorded center are valid and remain
unchanged. Existing outcome/class/cohort/parent checks apply, and a center/cohort
with insufficient observed classes reports the ordinary native error rather
than fabricated zero performance. All validation/calculation completes before
creating new output files. Without the flag, center metadata is not required.
