"""Typed binary evaluation parity, ownership and the retained sequence API."""

import gc
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ov_radiomics import _native_common as common
from ov_radiomics import _study_evaluation, metrics, pl, plotting
from ov_radiomics.errors import AlignmentError, InvalidInputError


@pytest.fixture
def vectors():
    # Reversed, stepped slices with ties and a repeated threshold.
    y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
    p = np.array([1, 5, 6, 3, 13, 14, 2, 6, 8, 9, 3, 15]) / 16
    b = np.array([8, 5, 3, 2, 11, 7, 6, 1, 9, 8, 4, 15]) / 16
    t = np.array([0.25, 0.75, 0.375, 0.375])
    return tuple(np.repeat(x, 2)[::-2] for x in (y, p, b, t))


def test_legacy_kernels_preserve_sequences_keywords_and_strides(native_backend, vectors):
    y, a, b, t = vectors
    for name, args in (
        ("auc", (y, a)),
        ("binary_summary", (y, a, 0.375)),
        ("delong_summary", (y, a)),
        ("paired_delong_summary", (y, a, b)),
        ("net_benefit", (y, a, t)),
        ("hl_statistic", (np.array([4, 3, 5, 5], dtype=np.uint64)[::-1], 2 * t, t)),
    ):
        function = getattr(native_backend, name)
        expected = function(*(x.tolist() if isinstance(x, np.ndarray) else x for x in args))
        np.testing.assert_array_equal(function(*args), expected)
        legacy = [tuple(x.tolist()) if isinstance(x, np.ndarray) else x for x in args]
        np.testing.assert_array_equal(function(*legacy), expected)
    assert native_backend.auc(y=y, scores=a) == native_backend.auc(y.astype(np.int64), a)
    assert native_backend.auc(y, np.broadcast_to(0.4, len(y))) == 0.5


@pytest.mark.parametrize("method", [None, "delong", "bootstrap"])
def test_typed_report_matches_portable_gateway_and_seed(native_backend, vectors, method):
    y, p, b, _ = vectors
    threshold = 1.0  # PPV is undefined, including in the stored report
    report = native_backend.binary_report_typed(
        y, p, threshold, 0.9 if method else None, (35, 19) if method == "bootstrap" else None
    )
    inputs = dict(y=y, scores=p)
    expected = common.request("binary_metrics", **inputs, threshold=threshold)
    low, high = report.pop("ci_low"), report.pop("ci_high")
    assert report == expected
    if method is None:
        assert np.isnan(low) and np.isnan(high)
    else:
        interval = (
            common.request("delong_interval", **inputs, confidence=0.9)
            if method == "delong"
            else common.request(
                "bootstrap_binary", **inputs, confidence=0.9, replicates=35, seed=19
            )
        )
        assert (low, high) == (interval["low"], interval["high"])
    paired = native_backend.paired_delong_typed(y, p, b)
    assert paired == common.request("delong_test", y=y, a=p, b=b)


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("roc_curve", {}),
        ("precision_recall_curve", {}),
        ("calibration_curve", dict(n_bins=4, strategy="quantile")),
        ("calibration_curve", dict(n_bins=4, strategy="uniform")),
        ("hosmer_lemeshow", dict(n_bins=4)),
    ],
)
def test_curve_buffers_match_gateway_and_do_not_borrow_inputs(
    native_backend, vectors, name, kwargs
):
    y, p, *_ = vectors
    reference = common.request(name, y=y, scores=p, **kwargs)
    actual = getattr(native_backend, name + "_typed")(y, p, **kwargs)
    assert actual.keys() == reference.keys()
    y.fill(0)
    p.fill(0)
    gc.collect()
    for key, value in reference.items():
        if isinstance(value, list) and key != "table":
            assert isinstance(actual[key], np.ndarray)
            np.testing.assert_array_equal(actual[key], value)
        else:
            assert actual[key] == value


def test_decision_curves_keep_model_major_order_for_strided_matrices(native_backend, vectors):
    y, a, b, t = vectors
    data = np.asfortranarray(np.stack([b, a])[:, ::-1])[::-1, ::-1]
    assert not data.flags.c_contiguous
    out = native_backend.decision_curves_typed(y, data, t)
    assert out["model_net_benefit"].shape == (2, len(t))
    for i, p in enumerate((a, b)):
        expected = common.request("decision_curve", y=y, scores=p, thresholds=t)
        np.testing.assert_array_equal(out["model_net_benefit"][i], expected["model_net_benefit"])
        for key in ("treat_all", "treat_none"):
            np.testing.assert_array_equal(out[key], expected[key])


def test_public_binary_and_plot_paths_do_not_serialize_arrays(native_backend, vectors, monkeypatch):
    y, p, b, t = vectors

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected JSON evaluation")

    monkeypatch.setattr(native_backend, "request_json", unexpected)
    monkeypatch.setattr(common, "encode_json", unexpected)
    monkeypatch.setattr(metrics, "request", unexpected)
    report = metrics.binary_metrics(y, p, ci_method="bootstrap", n_bootstrap=11, random_state=9)
    assert report["n"] == len(y)
    assert 0 <= metrics.delong_test(y, p, b)["p_value"] <= 1
    assert len(metrics.hosmer_lemeshow(y, p, n_bins=4)["table"]) == 4
    assert len(metrics.decision_curve(y, {"p": p, "b": b}, t)) == 4 * len(t)
    assert _study_evaluation._calibration_bins(y, {"p": p}).n.sum() == len(y)
    fig, axes = plt.subplots(2, 2)
    try:
        pl.roc((y, {"p": p}), bootstrap=4, ax=axes[0, 0])
        pl.pr((y, {"p": p}), ax=axes[0, 1])
        plotting.plot_calibration(y, p, n_bins=5, ax=axes[1, 0])
        plotting.plot_confusion_matrix(y, p, ax=axes[1, 1])
    finally:
        plt.close(fig)


def test_malformed_inputs_fail_without_lossy_casting_or_fallback(native_backend, vectors):
    y, p, b, t = vectors
    with pytest.raises(ValueError, match="integer vector"):
        metrics._targets([0, 256, 1])
    with pytest.raises(TypeError):
        native_backend.binary_report_typed(y, p.astype(np.float32))
    with pytest.raises(InvalidInputError, match="binary classes"):
        native_backend.binary_report_typed(y * 2, p)
    with pytest.raises(InvalidInputError, match="confidence"):
        native_backend.binary_report_typed(y, p, bootstrap=(4, 9))
    with pytest.raises(InvalidInputError, match="uniform or quantile"):
        native_backend.calibration_curve_typed(y, p, 5, "other")
    with pytest.raises(AlignmentError):
        native_backend.decision_curves_typed(y, np.column_stack([p, b]), t)
    with pytest.raises(InvalidInputError, match="Probabilities"):
        native_backend.decision_curves_typed(y, np.stack([p, b * np.nan]), t)
    with pytest.raises(InvalidInputError, match="length"):
        native_backend.auc(y, p[:-1])
    raw = np.ndarray(p.shape, dtype=np.float64, buffer=bytearray(p.nbytes + 1), offset=1)
    raw[:] = p
    with pytest.raises(ValueError, match="aligned"):
        native_backend.roc_curve_typed(y, raw)
    assert native_backend.auc(y, raw) == native_backend.auc(y, p)
    assert metrics.binary_metrics(y, raw).auc == metrics.binary_metrics(y, p).auc


def test_request_only_backend_retains_public_results(native_backend, vectors, monkeypatch):
    y, p, b, t = vectors
    expected = metrics.binary_metrics(y, p, ci_method="bootstrap", n_bootstrap=8)
    curve = metrics.decision_curve(y, {"p": p, "b": b}, t)
    monkeypatch.setattr(metrics, "resolve_backend", lambda _: SimpleNamespace())
    result = metrics.binary_metrics(y, p, ci_method="bootstrap", n_bootstrap=8)
    pd.testing.assert_series_equal(result, expected)
    pd.testing.assert_frame_equal(metrics.decision_curve(y, {"p": p, "b": b}, t), curve)
