"""Patient-level survival regressions, including external R and scikit-survival oracles."""

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from ov_radiomics import survival as sur


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_demo_independent_survival_references(backend, request):
    if backend == "rust":
        request.getfixturevalue("native_backend")
    # R survival 3.8.3 coxph(ties="breslow"), survfit(conf.type="log-log"),
    # survdiff and concordance(reverse=TRUE), on the unmodified synthetic.csv.
    data = sur.demo_cohort()
    report = sur.analyze_survival(data, ["age", "score"], backend=backend)
    assert report.summary["backend"] == backend
    effects = report.model.effects
    np.testing.assert_allclose(
        effects.coefficient, [0.02703382285905267, 0.603989899476338], rtol=1e-8
    )
    np.testing.assert_allclose(
        effects.standard_error, [0.00864935696734796, 0.11660856905542645], rtol=1e-8
    )
    np.testing.assert_allclose(
        effects[["lower_95", "upper_95"]],
        [[1.010132383174192, 1.044967987529502], [1.455633649615074, 2.299147713961045]],
        rtol=1e-8,
    )
    val = data[data.split == "val"]
    predictions = report.model.predict(val[["score", "age"]], [12, 24, 36])
    np.testing.assert_allclose(
        predictions.filter(like="survival_").iloc[:2],
        [
            [0.6171289110219482, 0.463405007505578, 0.2967292344908284],
            [0.8495150892412073, 0.7711396628433453, 0.6633127087255355],
        ],
        rtol=1e-8,
    )
    km = sur.kaplan_meier(val.duration, val.event, backend=backend)
    positions = np.searchsorted(km.time, [12, 24, 36], side="right") - 1
    np.testing.assert_allclose(
        km.iloc[positions][["survival", "lower_95", "upper_95"]],
        [
            [0.6544138123085492, 0.5372576734042321, 0.7487230831780383],
            [0.5137823359228613, 0.3914488451260562, 0.6232165003917547],
            [0.3518084256611617, 0.2275499598461567, 0.4784542576846733],
        ],
        rtol=1e-9,
    )
    metrics = report.summary["validation"]
    assert metrics["logrank"]["chi_square"] == pytest.approx(6.602453546955501)
    assert metrics["concordance"]["c_index"] == pytest.approx(0.5995454545454546)
    # Independent CoxPHSurvivalAnalysis and scikit-survival 0.25.0. Shift observed
    # failures 0.25 earlier on this integer grid for IPCW only, preserving the
    # original training fit and horizons while making G(T-) explicit.
    np.testing.assert_allclose(
        [m["auc"] for m in metrics["roc"]],
        [0.6427815977359825, 0.6637465946707437, 0.6658382077805862],
        rtol=1e-9,
    )


def test_ties_censoring_support_and_unavailable_metrics(native_backend):
    km = sur.kaplan_meier([1, 2, 2, 3], [0, 1, 0, 1])
    assert km.at_risk.tolist() == [4, 3, 1]
    np.testing.assert_allclose(km.survival, [1, 2 / 3, 0])
    assert km.lower_95.iloc[0] == 1 and km.upper_95.iloc[-1] == 0
    assert sur.logrank([1, 2], [0, 0], [1, 0])["p_value"] is None
    assert sur.logrank([1, 2], [1, 1], [0, 0])["status"] == "one_group"
    assert sur.concordance_index([1, 1], [1, 1], [1, 2])["c_index"] is None
    assert sur.concordance_index([1, 1], [1, 0], [3, 3])["c_index"] == 0.5
    # At t=2, one event precedes one censoring among four at risk.
    # G(2-)=1. Both events have weight 1 and only the first beats the control.
    info, curve = sur.time_dependent_roc(
        [1, 2, 2, 3, 4], [1, 1, 0, 1, 1], [1, 2, 4, 2], [1, 1, 1, 0], [1, 0, 0.5, 3], 2
    )
    assert info["auc"] == pytest.approx(0.5)
    np.testing.assert_allclose(curve.tpr, [0, 0.5, 0.5, 1])
    tied, _ = sur.time_dependent_roc([1, 3], [1, 1], [1, 2], [1, 1], [5, 5], 1)
    assert tied["auc"] == 0.5
    for horizon, reason in [
        (0.5, "no_cases"),
        (3, "no_censoring_support"),
        (4, "outside_training_followup"),
    ]:
        info, curve = sur.time_dependent_roc([1, 3], [1, 0], [1, 4], [1, 0], [0, 1], horizon)
        assert info["status"] == reason and info["auc"] is None and curve.empty


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_separate_score_levels_and_reverse_km_at_event_time(backend, request):
    if backend == "rust":
        request.getfixturevalue("native_backend")
    time = np.arange(1, 1001, dtype=float)
    event = np.ones(len(time), dtype=int)
    # Below the historical tolerance every adjacent pair would have been merged.
    for factor in (1.0, 1e-10, 1e-120):
        risk = -factor * time
        roc, curve = sur.time_dependent_roc(time, event, time, event, risk, 500, backend=backend)
        assert len(curve) == 1001 and roc["auc"] == 1.0
        assert sur.concordance_index(time, event, risk, backend=backend)["c_index"] == 1.0
    data = ([1, 2, 2, 3, 4], [1, 1, 0, 1, 1], [1, 2, 4, 2], [1, 1, 1, 0], [1, 0, 0.5, 3])
    info, curve = sur.time_dependent_roc(*data, 2.0, backend=backend)
    assert info["auc"] == pytest.approx(0.5)
    np.testing.assert_allclose(curve.tpr, [0.0, 0.5, 0.5, 1.0])


def test_unstable_trial_in_python_cox_halves_the_step(monkeypatch):
    from ov_radiomics import _survival_stats as stats

    d = sur.demo_cohort().iloc[:160]
    X = d[["score", "age"]]
    before = sur.fit_cox(X, d.duration, d.event, backend="python")
    original = stats._partial_likelihood
    attempted = []

    def reject_once(x, event, at, deaths, beta):
        attempted.append(beta.copy())
        if len(attempted) == 2:
            raise stats._UnstableTrial("Rejected trial point.")
        return original(x, event, at, deaths, beta)

    monkeypatch.setattr(stats, "_partial_likelihood", reject_once)
    after = sur.fit_cox(X, d.duration, d.event, backend="python")
    np.testing.assert_array_equal(attempted[2], attempted[1] / 2)
    np.testing.assert_allclose(before.effects.coefficient, after.effects.coefficient, atol=1e-9)


def test_validation_values_and_outcomes_cannot_change_training(native_backend):
    data = sur.demo_cohort()
    first = sur.analyze_survival(data, ["age", "score"])
    changed = data.split.eq("val")
    data.loc[changed, "event"] = 0
    data.loc[changed, "score"] += 300
    second = sur.analyze_survival(data, ["age", "score"])
    pd.testing.assert_frame_equal(first.model.effects, second.model.effects)
    pd.testing.assert_frame_equal(first.model.baseline, second.model.baseline)
    assert first.model.risk_cutoff == second.model.risk_cutoff
    assert second.summary["training"] == first.summary["training"]
    validation = second.summary["validation"]
    assert validation["concordance"]["c_index"] is None
    assert validation["logrank"]["p_value"] is None
    assert all(metric["status"] == "no_cases" for metric in validation["roc"])
    assert second.predictions.loc[changed, "risk_group"].eq("High").all()


def test_complete_cases_and_custom_labels(native_backend):
    data = sur.demo_cohort()
    data["arm"] = np.where(data.index % 2, "B", "A")
    data["split"] = data.split.map({"train": "A site", "val": "B site"}).astype("category")
    data.loc[2, "duration"] = np.nan
    data.loc[201, ["event", "score"]] = np.nan
    result = sur.analyze_survival(
        data.sample(frac=1, random_state=5),
        ["age", "score"],
        group="arm",
        train_label="A site",
        validation_label="B site",
        endpoint="PFS",
        horizons=[5, 200],
    )
    assert result.summary["n_input"] == 240 and result.summary["n_included"] == 238
    assert result.summary["n_excluded"] == 2
    assert result.exclusions.set_index("patient_id").reason.to_dict() == {
        "SIM-002": "missing: duration",
        "SIM-201": "missing: event, score",
    }
    assert set(result.km.group) == {"A", "B"}
    assert result.predictions.survival_200.isna().all()
    assert result.summary["validation"]["roc"][-1]["status"] == "outside_training_followup"


@pytest.mark.parametrize(
    ("column", "invalid"),
    [
        ("patient_id", " SIM-000 "),
        ("patient_id", " "),
        ("event", 2),
        ("duration", -2),
        ("age", np.inf),
        ("split", "other"),
    ],
)
def test_invalid_metadata_rejected_before_complete_case_filter(column, invalid):
    data = sur.demo_cohort()
    data["age"] = data.age.astype(float)
    data.loc[201, column] = invalid
    data.loc[201, "score"] = np.nan
    with pytest.raises(ValueError):
        sur.analyze_survival(data, ["age", "score"])


def test_unidentifiable_models_or_wrong_roles_are_rejected(native_backend):
    data = sur.demo_cohort()
    for features in (["age", "event"], ["score", "score"], ["split"], ["duration"], ["patient_id"]):
        with pytest.raises(ValueError, match="distinct columns"):
            sur.analyze_survival(data, features)
    with pytest.raises(ValueError, match="indexes"):
        sur.fit_cox(data[["age"]], data.duration, data.event.iloc[::-1])
    with pytest.raises(ValueError, match="rank"):
        sur.fit_cox(
            data.assign(duplicate=data.age)[["age", "duplicate"]], data.duration, data.event
        )
    with pytest.raises(ValueError, match="Cox"):
        sur.fit_cox(pd.DataFrame({"x": range(10)}), range(10), np.ones(10))
    with pytest.raises(ValueError, match="observed"):
        sur.fit_cox(data[["age"]], data.duration, np.zeros(len(data)))


def test_demo_cli_report_and_prevent_overwrite(tmp_path, native_backend):
    output = tmp_path / "results"
    sur.main(["--demo", "--output", str(output)])
    info = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert info["synthetic"] and info["validation"]["n"] == 80
    assert info["input_source"] == "synthetic_demo"
    assert (
        info["input_sha256"] == hashlib.sha256((output / "synthetic.csv").read_bytes()).hexdigest()
    )
    page = (output / "index.html").read_text(encoding="utf-8")
    assert "模拟数据" in page
    for link in re.findall(r'(?:href|src)="([^"]+)"', page):
        assert (output / link).stat().st_size > 0
    points = pd.read_csv(output / "nomogram.csv").set_index("feature")
    model = pd.read_csv(output / "hazard_ratios.csv").set_index("feature")
    x = pd.read_csv(output / "synthetic.csv")[points.index]
    saved = json.loads((output / "cox_model.json").read_text(encoding="utf-8"))
    loaded = sur.CoxModel.from_dict(saved)
    reloaded = loaded.predict(x[["score", "age"]], [12, 24, 36])
    reference = pd.read_csv(output / "predictions.csv")
    pd.testing.assert_frame_equal(reloaded, reference[reloaded.columns], rtol=1e-10, atol=1e-12)
    saved["baseline"][0]["cumulative_hazard"] = -1
    with pytest.raises(ValueError, match="baseline"):
        sur.CoxModel.from_dict(saved).predict(x, [12])
    total = ((x - points.zero_at) * points.points_per_unit).sum(axis=1)
    offset = ((points.zero_at - model.center) * model.coefficient).sum()
    scale = points.points_per_unit.iloc[0] / model.coefficient.iloc[0]
    np.testing.assert_allclose(
        offset + total / scale, pd.read_csv(output / "predictions.csv").risk_score
    )
    with pytest.raises(FileExistsError):
        sur.run_study(None, output)


def test_local_csv_keeps_ids_escapes_html_and_rejects_duplicate_headers(tmp_path, native_backend):
    src = tmp_path / "cases.csv"
    data = sur.demo_cohort()
    data.loc[0, "patient_id"] = "0003"
    data.loc[1, "patient_id"] = "NA"
    data.loc[2, "event"] = np.nan
    data.to_csv(src, index=False, encoding="utf-8-sig")
    output = tmp_path / "results"
    result = sur.run_study(src, output, ["age", "score"], endpoint="<b>DFS</b>", horizons=[500])
    assert result.predictions.patient_id.iloc[:2].tolist() == ["0003", "NA"]
    assert not result.summary["synthetic"]
    assert result.summary["input_source"] == "csv"
    assert result.summary["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert result.summary["n_excluded"] == 1
    assert "&lt;b&gt;DFS&lt;/b&gt;" in (output / "index.html").read_text(encoding="utf8")
    assert not (output / "roc.png").exists()
    src.write_text("patient_id,event,event\n01,1,0\n", encoding="utf8")
    with pytest.raises(ValueError, match="unique"):
        sur.run_study(src, tmp_path / "other", ["age"])
    assert not (tmp_path / "other").exists()


def test_save_fitted_dataframe_and_predict_without_refitting(tmp_path, native_backend, monkeypatch):
    data = sur.demo_cohort()
    result = sur.analyze_survival(data, ["age", "score"], horizons=[6, 18])
    features = data.loc[data.split == "val", ["score", "age"]]

    def no_refit(*args, **kwargs):
        pytest.fail("Saving and predicting must reuse the fitted model.")

    monkeypatch.setattr(sur, "fit_cox", no_refit)
    summary = result.save(tmp_path / "memory")
    assert summary["input_source"] == "dataframe" and summary["input_sha256"] is None
    assert summary["synthetic"]
    stored = json.loads((tmp_path / "memory/summary.json").read_text(encoding="utf8"))
    assert stored == summary
    page = (tmp_path / "memory/index.html").read_text(encoding="utf8")
    assert "DataFrame" in page and "synthetic.csv" not in page
    expected = result.predictions.loc[
        features.index, ["risk_score", "risk_group", "survival_6", "survival_18"]
    ]
    pd.testing.assert_frame_equal(result.predict(features), expected)
    model = sur.CoxModel.from_dict(
        json.loads((tmp_path / "memory/cox_model.json").read_text(encoding="utf8"))
    )
    pd.testing.assert_frame_equal(
        result.predict(features, horizons=[8]), model.predict(features, horizons=[8])
    )
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "memory")


def test_native_matches_python_for_every_table_and_preserves_backend_errors(native_backend):
    cohort = sur.demo_cohort().sample(frac=1, random_state=70)
    kwargs = dict(features=["score", "age"], horizons=[1, 6, 32, 300])
    native = sur.analyze_survival(cohort, backend="auto", **kwargs)
    reference = sur.analyze_survival(cohort, backend="python", **kwargs)
    assert native.summary["backend"] == "rust"
    for actual, expected in (
        (native.model.effects, reference.model.effects),
        (native.model.baseline, reference.model.baseline),
        (native.predictions, reference.predictions),
        (native.km, reference.km),
        (native.roc, reference.roc),
    ):
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="backend"):
        sur.kaplan_meier([1, 2], [0, 1], backend="other")
