"""Shared input semantics for the native API and its opt-in reference implementation."""

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad


@pytest.fixture
def rows():
    random = np.random.RandomState(7)
    n = 120
    y = np.tile([0, 1], n // 2)
    return pd.DataFrame(
        {
            "ID": [f"S{i:03}" for i in range(n)],
            "person": [f"P{i:03}" for i in range(n)],
            "target": np.where(y, "case", "other"),
            "group": ["train"] * 90 + ["test"] * 30,
            "age": 52 + y * 5 + random.normal(size=n) * 9,
            "marker": y * 0.5 + random.normal(size=n),
            "sex": random.choice(["F", "M"], n),
        },
        index=np.arange(200, 200 + n)[::-1],
    )


def _reference():
    pytest.importorskip("statsmodels")
    pytest.importorskip("sklearn")


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_aligned_roles_labels_and_counts(rows, backend, request):
    if backend == "python":
        _reference()
    else:
        request.getfixturevalue("native_backend")
    common = dict(patient_id="person", positive_label="case", backend=backend)
    args = ("target", ["age", "sex"])
    rows.iloc[0, rows.columns.get_loc("age")] = np.nan
    repeated = rows.copy()
    repeated.iloc[1, repeated.columns.get_loc("person")] = rows.person.iloc[0]
    for operation in (rad.baseline_table, rad.multivariable_logistic, rad.univariate_logistic):
        with pytest.raises(ValueError, match="Repeated patients"):
            operation(repeated, *args, categorical=["sex"], **common)
        with pytest.raises(ValueError, match="identities"):
            operation(rows.drop(columns="person"), *args, categorical=["sex"], **common)
        with pytest.raises(ValueError, match="ID"):
            operation(rows, "target", ["person"], **common)
        with pytest.raises(ValueError, match="positive_label"):
            operation(rows, *args, categorical=["sex"], **dict(common, positive_label="absent"))
    descriptive = rad.baseline_table(
        repeated, *args, continuous=["age"], analysis_unit="sample", **common
    )
    assert descriptive.attrs["analysis_unit"] == "sample"
    assert descriptive.class_other_missing.tolist() == [1, 0]
    with pytest.raises(ValueError, match="second"):
        rad.baseline_table(rows, *args, classes=["case", "other"], continuous=["age"], **common)
    rows.iloc[3, rows.columns.get_loc("target")] = None
    with pytest.raises(ValueError, match="nonmissing"):
        rad.baseline_table(rows, *args, categorical=["sex"], **common)
    fitted = rad.multivariable_logistic(rows, *args, categorical=["sex"], **common)
    assert (fitted.n_used, fitted.n_dropped) == (118, 2)
    assert fitted.table.attrs["n_used"] == 118


@pytest.mark.parametrize("test", ["auto", "t", "welch", "kruskal"])
def test_clinical_reference_matches_native_on_observed_rows(rows, test, native_backend):
    _reference()
    rows.loc[rows.index[:3], "age"] = np.nan
    rows.loc[rows.index[5:7], "sex"] = None
    options = dict(patient_id="person", categorical=["sex"], positive_label="case")
    args = (rows, "target", ["age", "sex", "marker"])
    tables, models, univariate = [], [], []
    for engine in ("rust", "python"):
        config = dict(options, backend=engine)
        tables.append(rad.baseline_table(*args, split="group", continuous_test=test, **config))
        if test != "auto":
            continue
        fitted = rad.multivariable_logistic(*args, reference={"sex": "M"}, **config)
        assert (fitted.n_used, fitted.n_dropped) == (115, 5)
        assert fitted.reference == {"sex": "M"}
        models.append(fitted.table)
        single = rad.univariate_logistic(*args, reference={"sex": "M"}, **config)
        assert single.n_used.tolist() == [117, 118, 120]
        univariate.append(single)
    pd.testing.assert_frame_equal(*tables, check_dtype=False, atol=1e-10, rtol=1e-9)
    if test == "auto":
        pd.testing.assert_frame_equal(*models, check_dtype=False, atol=1e-9, rtol=1e-8)
        pd.testing.assert_frame_equal(*univariate, check_dtype=False, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_selector_positive_label_reaches_each_fold(rows, backend, request):
    if backend == "python":
        _reference()
    else:
        request.getfixturevalue("native_backend")
    features = ["age", "marker"]
    train = rows[rows.group == "train"]
    selector = rad.FeatureSelector(
        backend=backend, univariate=None, lasso=False, missing="median", positive_label="case"
    )
    with pytest.raises(ValueError, match="indices"):
        selector.fit(train[features], train.target.iloc[::-1])
    assert selector.fit(train[features], train.target).classes_ == ["other", "case"]
    with pytest.raises(ValueError, match="positive_label"):
        selector.fit(train[features], train.target, positive_label="other")
    settings = dict(backend=backend, patient_id="person", cv=3, selector=selector)
    with pytest.raises(ValueError, match="positive_label"):
        rad.train_models(rows, "target", features, **settings, positive_label="other")
    with pytest.raises(ValueError, match="exclude"):
        rad.train_models(rows, "target", ["person"], **settings)
    result = rad.train_models(rows, "target", features, **settings)
    assert result.config["backend"] == backend
    assert result.config["positive_label"] == "case"
    assert result.config["patient_id"] == "person"
    if backend == "python":
        assert result.config["classes"] == ["other", "case"]
    else:
        assert result.classes == ["other", "case"]
    expected = rows.set_index("ID").target.eq("case").astype(int)
    for table in (result.predictions, result.oof_predictions):
        np.testing.assert_array_equal(table.y_true, expected.loc[table.ID])
    with pytest.raises(ValueError, match="positive_label"):
        rad.train_models(rows, "target", features, **settings, classes=["case", "other"])
    if backend == "rust":
        with pytest.raises(ValueError, match="SplitPlan"):
            rad.train_models(
                rows,
                "target",
                features,
                split_plan=result.split_plan,
                classes=["case", "other"],
                cv=3,
                patient_id="person",
            )


def test_python_only_helpers_and_explicit_selector_pairing(rows, native_backend):
    _reference()
    with pytest.warns(FutureWarning, match="backend"):
        rad.split_data(rows.drop(columns="group"), "target", positive_label="case")
    with pytest.warns(FutureWarning, match="backend"):
        rad.make_classifier()
    legacy = rad.FeatureSelector(backend="python")
    del legacy.positive_label, legacy.task
    assert legacy.get_params()["positive_label"] is None
    assert legacy.get_params()["task"] == "binary"
    with pytest.raises(ValueError, match="SplitPlan"):
        rad.split_data(rows, "target", backend="rust")
    with pytest.raises(ValueError, match="native FeatureSelector"):
        rad.train_models(
            rows,
            "target",
            ["age"],
            selector=rad.FeatureSelector(backend="python"),
            positive_label="case",
            cv=3,
        )
    with pytest.raises(ValueError, match="Python selector"):
        rad.train_models(
            rows,
            "target",
            ["age"],
            selector=rad.FeatureSelector(),
            positive_label="case",
            cv=3,
            backend="python",
        )
