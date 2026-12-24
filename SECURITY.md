# Security and research-data handling

A supported fitted Logistic pipeline or named Logistic/weighted fusion can be exported to a
new inference-only package with `model.export_inference(path)` or `radiomics export-inference`.
This package carries class order, threshold, required preprocessing, selected feature names,
coefficients, measurement contracts and available aggregate missingness counts. New exports
omit exact training minima and maxima from the drift reference. Historical packages may
contain those bounds and should be reviewed before reuse. Training and holdout membership,
individual labels, folds, OOF predictions and fit reports stay with the full audit model.
KNN retains individual training rows and is refused.

The exporter checks data-bearing text for recorded sample and patient identifiers and
identifying paths. This is a safeguard with limited scope. Encodings such as 0/1 and known
protocol settings can coincide with local IDs. Fitted imputation and scaling constants can
reveal source statistics, including extrema when using min-max scaling. Treat all parameters
as sensitive, especially for small cohorts. Review predictor names, classes, categories,
protocol text and the fitted state before transfer. Recipient and originating site must establish patient independence
separately since the transfer package has no training cohort roster.

Do not post patient images, clinical tables, identifying paths, credentials or
institution secrets in public issues, notebooks or pull requests. Use a small
synthetic reproduction, sanitized headers and explicit configuration.

For a software vulnerability, use GitHub's private vulnerability reporting option
if available on the repository Security tab. If unavailable, open an issue
requesting a private contact without exploit details or data. No response-time
guarantee or formal security certification is claimed.

Native `.rad` files contain typed numerical state and a versioned manifest.
A trained pipeline bundle stores sample-to-patient links in
`manifest.training_configuration.split_plan.sample_patients` and
`fitted.training_samples`. Classification split plans also contain
`patient_classes`. These fields support identity and overlap checks. Review
identifiers and class assignments before sharing a model under a study's data
agreement. Use synthetic identifiers and data to train a model for a public example.

Unknown schemas/features/types are rejected. Legacy optional Python workflows
use pickle/joblib-style persistence: load only trusted files. Typed formats do
not remove the need to validate file sizes, provenance and OS permissions.

This is research software. It does not establish clinical safety, diagnostic
validity, regulatory clearance or patient-data authorization. Apply institutional
access and de-identification controls. Dataset licenses remain separate from
the MIT software license.
