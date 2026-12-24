"""Numerical parity, named views and ownership at the Python and Rust learning boundary."""

import json
import pickle
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad
from ov_radiomics import _native_common as common
from ov_radiomics._matrix_transport import split_matrices
from ov_radiomics.errors import AlignmentError, InvalidInputError, SchemaError

pytestmark = pytest.mark.usefixtures("native_backend")


def _training_data():
    rng = np.random.default_rng(29)
    x = rng.standard_normal((60, 3))
    frame = pd.DataFrame(x, columns=["x", "size", "texture"])
    frame["ID"] = [f"case-{i}" for i in range(len(x))]
    frame["patient_id"] = [f"subject-{i}" for i in range(len(x))]
    frame["group"] = ["train"] * 48 + ["test"] * 12
    frame["target"] = np.arange(len(x)) % 2
    frame["kind"] = np.where(x[:, 0] > 0, "A", "B")
    frame.loc[[0, 13, 51], "texture"] = np.nan
    return frame


def _model(data, features, **kwargs):
    return rad.train_models(
        data, "target", features, cv=3, inner_cv=2, scale="standard", threshold=0.42, **kwargs
    )


def test_training_snapshot_and_portable_fusion_are_interchangeable(native_backend, monkeypatch):
    seen = []
    original = native_backend.matrix_request

    def spy(metadata, arrays):
        payload = json.loads(metadata)["request"]
        if payload["operation"] == "train":
            numeric = payload["study"]["features"]["numeric"]
            assert numeric["values"] == numeric["missing"] == []
            ((name, values, flags),) = arrays
            assert name == "study" and values.dtype == np.float64 and flags.dtype == np.bool_
            assert flags.shape == values.shape == (numeric["rows"], numeric["cols"])
            assert not np.any(values[flags])
            seen.append(flags.sum())
        return original(metadata, arrays)

    data = _training_data()
    monkeypatch.setattr(native_backend, "matrix_request", spy)
    a = _model(data, ["texture", "size"])
    b = _model(data, ["x", "kind"], split_plan=a.split_plan, categorical=["kind"])
    assert seen == [3, 0]
    saved = pickle.loads(pickle.dumps(a))
    assert saved._snapshot is None and a._snapshot is not None
    assert saved.to_dict() == a.to_dict()
    sources = {"texture": a, "clinical": b}
    # The legacy comparison crosses the same JSON contract as a previous archive.
    legacy = SimpleNamespace(request_json=native_backend.request_json)
    with monkeypatch.context() as m:
        m.setattr(common, "resolve_backend", lambda _: legacy)
        old = _model(data, ["texture", "size"])
        assert old.to_dict() == a.to_dict()
        assert old._snapshot is None
        expected = rad.fit_fusion(dict(sources, texture=saved))
        x = data.drop(columns="target").iloc[:8]
        original_proba = old.predict_proba(x)
    pd.testing.assert_series_equal(a.predict_proba(x), original_proba)

    def forbid_record_copy():
        pytest.fail("A live fusion component was serialized back to Python.")

    for model in sources.values():
        monkeypatch.setattr(model, "to_dict", forbid_record_copy)
    actual = rad.fit_fusion(sources)
    assert expected.model.to_dict() == actual.model.to_dict()
    pd.testing.assert_frame_equal(expected.predictions, actual.predictions)


def test_transforms_do_not_serialize_or_retain_matrices(native_backend, monkeypatch):
    frame = _training_data()[["texture", "size"]].iloc[::2]
    table = common.tabular(frame, typed=True)
    config = dict(scaling="standard", all_missing="error")
    state = common.request("preprocess_fit", data=table, config=config)
    query = dict(operation="preprocess_transform", data=table, state=state)
    reference = native_backend.request_json(
        common.encode_json(dict(schema_version=1, request=query))
    )
    expected = common.buffer_array(json.loads(reference))

    def no_json(*args):
        pytest.fail("A typed transformation fell back to the full JSON gateway.")

    monkeypatch.setattr(native_backend, "request_json", no_json)
    actual = common.request("preprocess_transform", data=table, state=state)
    assert isinstance(actual["values"], np.ndarray)
    assert isinstance(actual["missing"], np.ndarray)
    table["numeric"]["values"].fill(-271)
    np.testing.assert_array_equal(common.buffer_array(actual), expected)
    actual["values"].fill(999)
    assert (table["numeric"]["values"] == -271).all()


def test_named_views_do_not_mutate_external_dictionaries():
    frame = _training_data()
    converted = {
        key: common.study(frame, None, [column], task="binary", classes=["0", "1"])[0]
        for key, column in [("z-view", "x"), ("a-view", "size")]
    }
    query = dict(operation="predict_fusion", studies=converted)
    saved = deepcopy(query)
    meta, arrays = split_matrices("predict_fusion", query)
    assert saved == query
    assert {a[0] for a in arrays} == set(converted)
    for name, values, flags in arrays:
        assert not flags.any()
        np.testing.assert_array_equal(
            values[:, 0], converted[name]["features"]["numeric"]["values"]
        )
        assert meta["studies"][name]["features"]["numeric"]["values"] == []
    with pytest.raises(ValueError, match="dimensions"):
        converted["a-view"]["features"]["numeric"]["cols"] = 3
        split_matrices("predict_fusion", query)


def test_untrusted_headers_and_flags_cannot_override_numeric_shape(native_backend):
    table = common.tabular(pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, np.nan]}), typed=True)
    meta, arrays = split_matrices(
        "preprocess_fit",
        dict(
            operation="preprocess_fit",
            data=table,
            config=dict(scaling="standard", all_missing="error"),
        ),
    )

    def send(values, version=1):
        return native_backend.matrix_request(
            json.dumps(dict(schema_version=version, request=meta)), values
        )

    ((key, data, flags),) = arrays
    with pytest.raises(SchemaError):
        send(arrays, 0)
    with pytest.raises(InvalidInputError, match="Duplicate"):
        send(arrays + arrays)
    with pytest.raises(InvalidInputError, match="Missing"):
        send([])
    with pytest.raises(InvalidInputError, match="Unexpected"):
        send(arrays + [("other", data, flags)])
    with pytest.raises(InvalidInputError, match="shapes differ"):
        send([(key, data, flags[:-1])])
    with pytest.raises(InvalidInputError, match="C-contiguous"):
        send([(key, data[::-1], flags)])
    with pytest.raises(AlignmentError):
        send([(key, data.reshape(2, 3), flags.reshape(2, 3))])
    invalid = data.copy()
    invalid[flags] = 1.0
    with pytest.raises(InvalidInputError, match="zero"):
        send([(key, invalid, flags)])
    with pytest.raises(TypeError):
        send([(key, data, flags.astype("uint8"))])
    meta["data"]["numeric"]["values"] = [1.0]
    with pytest.raises(InvalidInputError, match="both transports"):
        send(arrays)


def test_typed_errors_do_not_trigger_silent_json_retry(monkeypatch, native_backend):
    def failure(*args):
        raise AlignmentError("strict shape check")

    monkeypatch.setattr(native_backend, "matrix_request", failure)
    with pytest.raises(AlignmentError, match="strict shape"):
        _model(_training_data(), ["size", "texture"])
