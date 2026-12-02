# External validation input templates

The two records in these files are invented examples. Replace the numeric and categorical
predictor names, class labels and measurement definitions with the fitted model's actual
contract. `features.csv` has one row per scan. `clinical.csv` links one row per patient and is
read during prediction. Reserve `outcomes.csv` for evaluation after the prediction digest is
retained at the receiving site. All CSV files use UTF-8. Preserve identifiers as text.

The optional linkage CSVs illustrate a study-approved shared namespace. Use them together
only when the source and receiving sites can lawfully supply a complete linkage for their
populations. Keep those files at the authorized site. The report retains aggregate counts and
their digests. Replace every example key with a study-scoped token supplied through the actual
linkage process.
