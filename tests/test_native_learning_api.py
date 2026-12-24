"""Public Python/native boundary checks, using independently frozen task inputs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")
GOLDEN = Path(__file__).resolve().parents[1] / "golden/python_golden_v1"


def dataset(task):
    source = json.loads((GOLDEN / "model_inputs.json").read_text())["datasets"][task]
    rows = []
    for row in source["records"]:
        target = (
            row["target"]
            if task == "regression" or row["target"] is None
            else source["classes"][row["target"]]
        )
        rows.append(
            dict(
                ID=row["sample_id"],
                patient_id=row["patient_id"],
                group=row["cohort"],
                center=row["center"],
                target=target,
                **dict(zip(source["feature_names"], row["values"])),
            )
        )
    return pd.DataFrame(rows), source["feature_names"], source["classes"]


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_public_native_task_prediction_persistence_and_patient_evaluation(task, tmp_path):
    frame, features, classes = dataset(task)
    result = rad.train_models(
        frame,
        "target",
        features,
        backend="rust",
        task=task,
        classes=classes,
        positive_label=classes[-1] if classes else 1,
        cv=3,
        inner_cv=2,
        scale="standard",
    )
    assert len(result.oof_predictions) == sum(frame.group == "train")
    assert len(result.predictions) == len(frame)
    assert result.oof_predictions.groupby("patient_id").fold.nunique().max() == 1
    report = rad.evaluate(result, backend="rust", ci_method=None)
    assert set(report.group) == set(frame.group)
    assert report.n.sum() == frame.patient_id.nunique()
    assert set(report.prediction_unit) == {"patient"}
    assert set(report.status) <= {"evaluated", "prediction_only"}
    assert (report.status == "evaluated").any()
    result.save(tmp_path / "result")
    bundle = rad.load_model(tmp_path / "result/model-000.rad")
    external = frame.loc[frame.group != "train"].drop(columns="target").copy()
    original = result.predict(external)
    # A different process and deliberately reordered columns load the .rad file.
    (tmp_path / "external.json").write_text(
        json.dumps(external[list(reversed(external.columns))].to_dict(orient="list")),
        encoding="utf-8",
    )
    code = (
        """
import json,pandas as pd,ov_radiomics as rad
from ov_radiomics._native_common import study
bundle=rad.load_model(__import__('sys').argv[1]);frame=pd.DataFrame(json.load(open(__import__('sys').argv[2],encoding='utf-8')))
converted,_=study(frame,None,FEATURES,task=TASK,classes=CLASSES)
print(json.dumps(bundle.predict_study(converted).to_dict(),sort_keys=True))
""".replace("FEATURES", repr(features))
        .replace("TASK", repr(task))
        .replace("CLASSES", repr(classes))
    )
    observed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(tmp_path / "result/model-000.rad"),
            str(tmp_path / "external.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    restored = rad.PredictionTable(json.loads(observed.stdout))
    a, b = original.dataframe, restored.dataframe
    assert a.ID.tolist() == b.ID.tolist()
    columns = ["prediction"] if task == "regression" else ["probability::" + c for c in classes]
    np.testing.assert_array_equal(a[columns], b[columns])
    with pytest.raises(FileExistsError):
        result.save(tmp_path / "result")
    assert bundle.manifest["task"] == task
    assert "prediction_type" in report
    if task == "multiclass":
        assert {"macro_f1", "micro_f1", "weighted_f1"} <= set(report)
        assert "confusion" in report.attrs["native_reports"][0]["report"]
    import matplotlib.pyplot as plt

    axis = rad.plot_cv_results(result.cv_results)
    assert (
        axis.get_ylabel()
        == {"binary": "AUC", "multiclass": "Macro OvR AUC", "regression": "RMSE"}[task]
    )
    if task == "regression":
        assert axis.get_ylim()[1] >= result.cv_results.rmse.max()
    else:
        assert axis.get_ylim() == (0, 1)
    plt.close(axis.figure)


def test_patient_plan_fusion_leakage_and_test_perturbation():
    frame, features, classes = dataset("binary")
    config = dict(
        backend="rust",
        classes=classes,
        positive_label=classes[-1],
        cv=3,
        inner_cv=2,
        scale="standard",
    )
    first = rad.train_models(frame, "target", features[:2], **config)
    second = rad.train_models(frame, "target", features[2:], split_plan=first.split_plan, **config)
    parts = {"Rad": first, "Clinical": second}
    oof = rad.fusion_data(parts)
    fused = rad.fit_fusion(oof, backend="rust")
    held = rad.fusion_data(parts, cohort="test")
    probabilities = fused.predict_proba(held)
    assert probabilities.between(0, 1).all()
    assert len(rad.evaluate(fused, ci_method=None)) == frame.group.nunique()
    with pytest.raises(ValueError, match="OOF"):
        rad.fit_fusion(held, backend="rust")
    changed = frame.copy()
    test = changed.group != "train"
    changed.loc[test, features] = 9999.0
    changed.loc[test, "target"] = classes[0]
    another = rad.train_models(
        changed, "target", features[:2], split_plan=first.split_plan, **config
    )
    assert first.models["LR"].to_dict() == another.models["LR"].to_dict()
    pd.testing.assert_frame_equal(first.oof_predictions, another.oof_predictions)


@pytest.mark.parametrize("task", ["regression", "binary"])
def test_tile_cv_scores_match_patient_report_with_unequal_slide_sizes(task):
    classes = ["negative", "positive"] if task == "binary" else []
    records = []
    for patient in range(30):
        y = patient % 2 if task == "binary" else patient - 10
        for slide, count, offset in [("A", 4, 0), ("B", 1, 4 * (patient % 5 - 2))]:
            for tile in range(count):
                records.append(
                    dict(
                        ID=f"P{patient}-{slide}-T{tile}",
                        patient_id=f"P{patient}",
                        slide_id=f"P{patient}-{slide}",
                        group="train",
                        outcome=classes[y] if classes else y,
                        x=y + offset,
                    )
                )
    data = pd.DataFrame(records)
    trained = rad.train_models(
        data,
        "outcome",
        ["x"],
        backend="rust",
        task=task,
        classes=classes,
        cv=3,
        inner_cv=2,
        fit_unit="tile",
        scoring_unit="patient",
    )
    run = trained.to_dict()["models"][0]
    for fold in run["outer_folds"]:
        table = dict(run["oof"], rows=[r for r in run["oof"]["rows"] if r["fold"] == fold["fold"]])
        report = rad.evaluate(
            rad.PredictionTable(table),
            data=data,
            target="outcome",
            prediction_unit="patient",
            ci_method=None,
            threshold=run["model"]["manifest"]["threshold"],
        )
        metric = "auc" if classes else "rmse"
        assert fold["score"] == pytest.approx(report.iloc[0][metric], abs=1e-12)


def test_native_fusion_nomogram_matches_actual_predictions_after_reload(tmp_path):
    import matplotlib.pyplot as plt

    from ov_radiomics.plotting import expit

    frame, features, classes = dataset("binary")
    config = dict(
        backend="rust",
        classes=classes,
        positive_label=classes[-1],
        cv=3,
        inner_cv=2,
        scale="standard",
    )
    first = rad.train_models(frame, "target", features[:2], **config)
    second = rad.train_models(frame, "target", features[2:], split_plan=first.split_plan, **config)
    parts = {"Rad": first, "Clinical": second}
    fused = rad.fit_fusion(rad.fusion_data(parts), backend="rust")
    held = rad.fusion_data(parts, cohort="test")
    expected = fused.predict_proba(held).to_numpy()
    before = fused.model.to_dict()
    fused.save(tmp_path / "fusion.rad")
    for value in (fused, rad.load_model(tmp_path / "fusion.rad")):
        fig = rad.plot_nomogram(value)
        mapping = fig.nomogram_mapping
        # Read the actual plotted probability-axis tick coordinates. The linear
        # points interpolation must reproduce native held-out probabilities.
        points = np.zeros(len(held))
        for name, axis in zip(fused.score_columns, fig.axes[1:-2]):
            coordinates = axis.get_xticks()
            points += coordinates[0] + held[name].to_numpy() * (coordinates[-1] - coordinates[0])
        actual = expit(mapping["baseline_logit"] + points * mapping["logit_per_point"])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
        fig.savefig(
            tmp_path / ("restored.png" if isinstance(value, rad.ModelBundle) else "fitted.png")
        )
        plt.close(fig)
    assert fused.model.to_dict() == before
    weighted = rad.fit_fusion(
        rad.fusion_data(parts), backend="rust", method="weighted", weights=[0.4, 0.6]
    )
    for unsupported in (weighted, first.models["LR"]):
        with pytest.raises(ValueError, match="binary Logistic probability fusion"):
            rad.plot_nomogram(unsupported)


def test_native_multiclass_fusion_is_not_a_binary_nomogram():
    frame, features, classes = dataset("multiclass")
    config = dict(backend="rust", task="multiclass", classes=classes, cv=3, inner_cv=2)
    first = rad.train_models(frame, "target", features[:2], **config)
    second = rad.train_models(frame, "target", features[2:], split_plan=first.split_plan, **config)
    fused = rad.fit_fusion(rad.fusion_data({"A": first, "B": second}), backend="rust")
    with pytest.raises(ValueError, match="binary Logistic probability fusion"):
        rad.plot_nomogram(fused)


def test_cv_plot_retains_regression_range_and_rejects_metric_relabeling():
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(
        {"model": ["Ridge"] * 3, "score": [2.5, 3.0, 4.0], "rmse": [2.5, 3.0, 4.0]}
    )
    axis = rad.plot_cv_results(frame)
    assert axis.get_ylabel() == "RMSE" and axis.get_ylim()[1] > 4
    plt.close(axis.figure)
    with pytest.raises(ValueError, match="does not match"):
        rad.plot_cv_results(frame, metric="auc")
    with pytest.raises(ValueError, match="Declare metric"):
        rad.plot_cv_results(frame.drop(columns="rmse"))
    axis = rad.plot_cv_results(frame.drop(columns="rmse"), metric="rmse")
    plt.close(axis.figure)


def test_native_import_and_training_never_load_optional_reference_packages():
    code = """
import importlib.abc,sys
class RejectReference(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {
            'sklearn','statsmodels','scipy','radiomics','SimpleITK',
            'joblib','ov','wsidata','seaborn',
        }:
            raise AssertionError('Native workflow imported optional package '+fullname)
sys.meta_path.insert(0,RejectReference())
import ov_radiomics as rad
import runpy
namespace=runpy.run_path(TESTFILE)
frame,features,classes=namespace['dataset']('binary')
result=rad.train_models(frame,'target',features,backend='rust',classes=classes,positive_label=classes[-1],cv=3,inner_cv=2)
rad.evaluate(result,backend='rust',ci_method=None)
implicit=rad.train_models(frame,'target',features,classes=classes,cv=3,inner_cv=2)
assert result.to_dict()==implicit.to_dict()
assert rad.evaluate(implicit,ci_method=None).equals(rad.evaluate(result,ci_method=None))
import numpy as np
import pandas as pd
rng=np.random.RandomState(67)
table=pd.DataFrame(dict(ID=range(40),value=rng.normal(size=40),event=['case','other']*20))
selected=rad.FeatureSelector(univariate=None,lasso=False,positive_label='case')
assert selected.fit(table[['value']],table.event).classes_==['other','case']
assert 'native_report' in rad.baseline_table(table,'event',['value']).attrs
fitted=rad.multivariable_logistic(table,'event',['value'],positive_label='case')
assert fitted.model['report']['converged'] and fitted.n_used==40
assert rad.univariate_logistic(table,'event',['value'],positive_label='case').n_used.tolist()==[40]
rad.plot_roc([0,0,1,1],[.1,.4,.35,.8])
rad.plot_cv_results(result.cv_results)
rad.plot_calibration([0,0,1,1],[.1,.4,.35,.8],n_bins=2)
rad.plot_confusion_matrix([0,0,1,1],[.1,.4,.35,.8])
print('native_only_passed')
""".replace("TESTFILE", repr(str(Path(__file__).resolve())))
    completed = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert "native_only_passed" in completed.stdout


def test_native_selector_does_not_relax_all_missing_or_zero_feature_errors():
    data = pd.DataFrame(
        dict(a=[0.0, 1.0, 2.0, 3.0], b=[0.0, -1.0, -2.0, -3.0], all_missing=[np.nan] * 4)
    )
    selector = rad.FeatureSelector(backend="rust", univariate=None, lasso=False)
    with pytest.raises(ValueError, match="missing"):
        selector.fit(data, [0, 0, 1, 1])
    selector = rad.FeatureSelector(
        backend="rust", univariate=None, lasso=False, all_missing="drop"
    ).fit(data, [0, 0, 1, 1])
    assert selector.selected_features_ == ["a"]
    assert selector.transform(data[["b", "a", "all_missing"]]).shape == (4, 1)
    with pytest.raises(ValueError, match="Multiclass"):
        rad.FeatureSelector(
            backend="rust", task="multiclass", sparse_method="squared_lasso"
        ).configurations()


def test_native_evaluation_uses_saved_threshold_and_preserves_full_report():
    frame, features, classes = dataset("binary")
    result = rad.train_models(
        frame,
        "target",
        features,
        backend="rust",
        classes=classes,
        positive_label=classes[-1],
        cv=3,
        inner_cv=2,
        threshold=0.73,
    )
    report = rad.evaluate(result, ci_method=None)
    assert report.loc[report.status == "evaluated", "threshold"].eq(0.73).all()
    assert {"average_precision", "log_loss_eps1e15"} <= set(report)
    assert report.attrs["native_reports"][0]["report"]["confusion"]["size"] == 2
    assert (
        result.predict(frame.loc[frame.group != "train"].drop(columns="target")).to_dict()
        == result.models["LR"]
        .predict(frame.loc[frame.group != "train"].drop(columns="target"))
        .to_dict()
    )
