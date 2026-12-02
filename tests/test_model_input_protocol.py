"""Name-keyed measurement contracts across native training, reload and prediction."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad


def protocol():
    common = dict(roi={"label": 1}, normalization="none", implementation="synthetic-v1")
    return dict(
        schema_version=1,
        features={
            "volume": dict(
                common,
                definition="voxel-counting volume",
                unit="mm3",
                discretization="not_applicable",
            ),
            "texture": dict(
                common,
                definition="synthetic contrast",
                unit="1",
                discretization={"method": "fixed_count", "count": 32},
            ),
        },
    )


def example_data():
    return pd.DataFrame(
        [
            dict(
                ID=f"S{i:02d}",
                patient_id=f"P{i:02d}",
                group="train" if i < 24 else "external_site",
                target=str(i % 2),
                volume=float(i % 5),
                texture=float((i * 7) % 13),
            )
            for i in range(28)
        ]
    )


def test_protocol_is_name_keyed_persisted_and_checked_before_prediction(native_backend, tmp_path):
    table = example_data()
    declared = protocol()
    table.attrs["input_protocol"] = declared
    model = rad.train_models(
        table, "target", ["volume", "texture"], backend="rust", classes=["0", "1"], cv=3, inner_cv=2
    ).models["LR"]
    model.save(tmp_path / "test.rad")
    model = rad.load_model(tmp_path / "test.rad")
    external = table.query("group!='train'").drop(columns="target")
    baseline = model.predict(external, input_protocol=declared)
    assert baseline.input_protocol_report["status"] == "compatible"
    reordered = dict(declared, features=dict(reversed(list(declared["features"].items()))))
    observed = model.predict(external[list(reversed(external.columns))], input_protocol=reordered)
    pd.testing.assert_frame_equal(baseline.dataframe, observed.dataframe)
    refs = model.manifest["training_configuration"]["numeric_training_reference"]
    assert refs["volume"]["observed"] == 24
    for feature, field, bad in [
        ("volume", "unit", "cm3"),
        ("texture", "discretization", {"count": 64}),
    ]:
        wrong = deepcopy(declared)
        wrong["features"][feature][field] = bad
        report = model.check_input_protocol(wrong)
        assert report["status"] == "conflict"
        assert report["conflicts"][0] == dict(
            feature=feature,
            field=field,
            expected=declared["features"][feature][field],
            supplied=bad,
        )
        with pytest.raises(ValueError, match=feature):
            model.predict(external, input_protocol=wrong)
        with pytest.raises(ValueError, match=feature):
            model.predict_proba(external, input_protocol=wrong)
    external.attrs.clear()
    assert model.predict(external).input_protocol_report["status"] == "unknown"
    historical = model.to_dict()
    del historical["manifest"]["training_configuration"]["input_protocol"]
    legacy = rad.ModelBundle(historical)
    assert legacy.check_input_protocol(declared)["status"] == "unknown"
    np.testing.assert_array_equal(
        legacy.predict(external).dataframe.probability, baseline.dataframe.probability
    )


def test_loaded_study_retains_input_protocol(native_backend, tmp_path):
    table = example_data()
    table.to_csv(tmp_path / "data.csv", index=False)
    loaded = rad.read_study(
        dict(
            schema_version=1,
            table="data.csv",
            id_column="ID",
            patient_column="patient_id",
            cohort_column="group",
            numeric_features=["texture", "volume"],
            input_protocol=protocol(),
        ),
        base=tmp_path,
    )
    assert loaded.dataframe.attrs["input_protocol"] == protocol()
