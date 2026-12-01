"""Compare CT, clinical and OOF-fusion models on an existing binary record-level holdout."""

import argparse
from pathlib import Path

import pandas as pd
from _common import output_directory, sha256, write_json

import ov_radiomics as rad

IMAGE_COLUMNS = [
    "original_firstorder_Mean",
    "original_firstorder_Variance",
    "original_firstorder_Entropy",
    "original_glcm_Contrast",
]
CLINICAL_COLUMNS = ["age", "BMI"]


def keyed_table(path, columns):
    table = pd.read_csv(path, dtype={"ID": str}, keep_default_na=False)
    missing = sorted(set(["ID", *columns]).difference(table.columns))
    if missing:
        raise ValueError(f"{path.name} lacks required columns {missing}.")
    if table.ID.str.strip().eq("").any() or table.ID.duplicated().any():
        raise ValueError(f"{path.name} must contain one nonempty, unique ID per source record.")
    return table[["ID", *columns]]


def run(label_path, clinical_path, features, output):
    files = {"labels": label_path, "clinical": clinical_path}
    labels = keyed_table(files["labels"], ["label", "group"])
    clinical = keyed_table(files["clinical"], CLINICAL_COLUMNS)
    image = keyed_table(features, IMAGE_COLUMNS)
    if set(labels.ID) != set(clinical.ID) or set(labels.ID) != set(image.ID):
        raise ValueError("Labels, clinical and image features must have exactly the same ID set.")
    if set(labels.group) != {"train", "val"}:
        raise ValueError("The supplied split must contain the original train and val groups.")
    if any(set(group.label.astype(str)) != {"0", "1"} for _, group in labels.groupby("group")):
        raise ValueError("Both groups require documented binary source labels 0 and 1.")
    data = labels.merge(clinical, on="ID", validate="one_to_one").merge(
        image, on="ID", validate="one_to_one"
    )
    data["label"] = data.label.astype(str)
    for col in [*IMAGE_COLUMNS, *CLINICAL_COLUMNS]:
        data[col] = pd.to_numeric(data[col].replace("", float("nan")), errors="raise")
    data["record_id"] = data.ID
    # The native "test" role represents this named, same-source holdout.
    data["cohort"] = data.group.map({"train": "train", "val": "test"})
    common = dict(
        target="label",
        backend="rust",
        models=["LR"],
        classes=["0", "1"],
        positive_label="1",
        split="cohort",
        patient_id="record_id",
        scale="standard",
        cv=3,
        inner_cv=2,
        random_state=20261130,
        threshold=0.5,
    )
    image_model = rad.train_models(data, features=IMAGE_COLUMNS, **common)
    clinical_model = rad.train_models(
        data, features=CLINICAL_COLUMNS, split_plan=image_model.split_plan, **common
    )
    components = {"image": image_model, "clinical": clinical_model}
    fusion = rad.fit_fusion(rad.fusion_data(components, cohort="oof"), backend="rust")
    truth = labels.loc[labels.group.eq("val"), ["ID", "label"]].set_index("ID")
    pred_rows, metrics = [], []
    for name, model in [*components.items(), ("fusion", fusion)]:
        pred = model.predictions.loc[
            model.predictions.group.eq("test"), ["ID", "probability"]
        ].set_index("ID", verify_integrity=True)
        if set(pred.index) != set(truth.index):
            raise RuntimeError(f"{name} holdout predictions do not match the fixed validation IDs.")
        pred = pred.reindex(truth.index)
        metrics.append(
            dict(
                view=name,
                **rad.binary_metrics(
                    truth.label.astype(str),
                    pred.probability,
                    positive_label="1",
                    threshold=0.5,
                    ci_method="delong",
                    backend="rust",
                ).to_dict(),
            )
        )
        pred_rows.append(pred.reset_index().assign(view=name, group="val"))
    dest = output_directory(output)
    for name, model in components.items():
        model.save(dest / name)
    fusion.save(dest / "fusion.rad")
    predictions = pd.concat(pred_rows, ignore_index=True)[["ID", "view", "probability", "group"]]
    predictions.to_csv(dest / "holdout-predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(dest / "holdout-metrics.csv", index=False)
    counts = pd.crosstab(data.group, data.label)
    write_json(
        dest / "protocol.json",
        dict(
            group_identity="source record ID; patient independence unknown",
            source_group_roles={"train": "train", "val": "same-source held-out records"},
            counts=counts.to_dict(orient="index"),
            image_features=IMAGE_COLUMNS,
            clinical_features=CLINICAL_COLUMNS,
            positive_label="1",
            threshold=common["threshold"],
            preprocessing="numeric median imputation and standard scaling fitted per train fold",
            outer_folds=common["cv"],
            inner_folds=common["inner_cv"],
            seed=common["random_state"],
            fusion="logistic regression fitted to shared-plan out-of-fold base probabilities",
            native_config=image_model.config,
            package_version=rad.__version__,
            input_sha256={
                key: sha256(path) for key, path in {**files, "features": features}.items()
            },
            script_sha256=sha256(__file__),
        ),
    )
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="CSV with ID, label, group")
    parser.add_argument("--clinical", type=Path, required=True, help="CSV with ID, age, BMI")
    parser.add_argument(
        "--features", type=Path, required=True, help="Native extraction CSV with ID"
    )
    parser.add_argument("--output", type=Path, required=True, help="New local results directory")
    args = parser.parse_args()
    print(run(args.labels, args.clinical, args.features, args.output))
