"""An independent recipient checks raw artifact bytes before joining outcome labels."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad


def workflow():
    path = Path(__file__).resolve().parents[1] / "examples/real/external_validation.py"
    spec = importlib.util.spec_from_file_location("blinded_validation_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    return example


def test_two_external_centers_retain_separate_patient_flows(tmp_path, native_backend):
    api = workflow()
    args, _ = train_and_setup(tmp_path, True)
    path = tmp_path / "features.csv"
    data = pd.read_csv(path, dtype={"patient_id": str})
    data["center"] = ["simulated_B"] * 4 + ["simulated_C"] * 4
    data.to_csv(path, index=False)
    anchor = api.predict(args)
    labels = tmp_path / "received.csv"
    labels.write_text("ID,target\n004,\n003,1\n002,0\n001,1\n", encoding="utf8")
    ev = SimpleNamespace(
        run=args.output,
        expected_lock_sha256=anchor,
        labels=labels,
        expected_labels_sha256=None,
        output=tmp_path / "scored",
    )
    api.evaluate(ev)
    metrics = json.loads((ev.output / "metrics.json").read_bytes())
    assert metrics["study_type"] == "synthetic"
    assert set(metrics["by_center"]) == {"simulated_B", "simulated_C"}
    assert metrics["by_center"]["simulated_B"]["scored"] == 2
    assert metrics["by_center"]["simulated_C"]["missing_labels"] == 1
    assert metrics["by_center"]["simulated_C"]["status"] == "single_observed_class"
    assert metrics["by_center"]["simulated_C"]["auc"] is None


def measurement():
    return dict(
        schema_version=1,
        features={
            "size": {
                "definition": "synthetic volume",
                "unit": "mm3",
                "normalization": "none",
                "discretization": "not_applicable",
                "roi": "synthetic region",
                "implementation": "demo-v1",
            }
        },
    )


def train_and_setup(tmp, portable):
    source = pd.DataFrame(
        [
            dict(
                ID=f"dev-{i}",
                patient_id=f"dev-{i}",
                group="train",
                target=str(i % 2),
                size=np.nan if i == 0 else i % 5 + 0.3 * (i % 2),
            )
            for i in range(24)
        ]
    )
    bundle = rad.train_models(
        source,
        "target",
        ["size"],
        task="binary",
        classes=["0", "1"],
        backend="rust",
        cv=3,
        inner_cv=2,
        scale="standard",
        threshold=0.42,
        input_protocol=measurement(),
    ).models["LR"]
    model = tmp / ("external.rad-inference" if portable else "audited.rad")
    if portable:
        bundle.export_inference(model)
    else:
        bundle.save(model)
    external = pd.DataFrame(
        [
            dict(
                sample_id=f"e{i}",
                patient_id=f"{i // 2 + 1:03}",
                cohort="external_hospital",
                center="blind-site",
                size=val,
            )
            for i, val in enumerate([0, 1, np.nan, 2, 3, 30, 4, 1])
        ]
    )
    path = tmp / "study.json"
    spec = dict(
        schema_version=1,
        table="features.csv",
        id_column="sample_id",
        patient_column="patient_id",
        cohort_column="cohort",
        outcome_column=None,
        numeric_features=["size"],
        categorical_features=[],
        input_protocol=measurement(),
    )
    external.to_csv(tmp / "features.csv", index=False)
    path.write_text(json.dumps(spec), encoding="utf8")
    return SimpleNamespace(
        model=model, study=path, output=tmp / "blind", study_type="synthetic"
    ), spec


@pytest.mark.parametrize("portable", [False, True])
def test_blinded_prediction_and_anchored_evaluation(tmp_path, portable, native_backend):
    api = workflow()
    args, spec = train_and_setup(tmp_path, portable)
    anchor = api.predict(args)
    audit = json.loads((args.output / "input-report.json").read_text())
    assert audit["protocol"]["status"] == "compatible"
    drift = audit["numeric_drift"]["pipeline"]["size"]
    assert drift["outside_training_range"] == 1 and drift["external_missing"] == 1
    assert drift["training_missing_rate"] == pytest.approx(1 / 24)
    flow = json.loads((args.output / "patient-flow.json").read_text())
    assert flow["components"]["pipeline"] == dict(rows=8, patients=4)
    labels = tmp_path / "labels.csv"
    labels.write_bytes(b"ID,target\r\n004,1\r\n003,\r\n001,0\r\n002,1\r\n")
    eval_args = SimpleNamespace(
        run=args.output,
        labels=labels,
        expected_lock_sha256=anchor,
        expected_labels_sha256=None,
        output=tmp_path / "eval",
    )
    eval_anchor = api.evaluate(eval_args)
    metrics = json.loads((eval_args.output / "metrics.json").read_text())
    assert metrics["positive_class"] == "1" and metrics["threshold"] == 0.42
    assert (
        metrics["overall"]["predicted"],
        metrics["overall"]["scored"],
        metrics["overall"]["events"],
    ) == (4, 3, 2)
    assert (eval_args.output / "labels.csv").read_bytes() == labels.read_bytes()
    verify = SimpleNamespace(
        run=args.output, evaluation=eval_args.output, expected_evaluation_sha256=eval_anchor
    )
    api.verify(verify)
    for folder, filename in [(args.output, "predictions.csv"), (eval_args.output, "labels.csv")]:
        file = folder / filename
        old = file.read_bytes()
        file.write_bytes(old + b"\n")
        with pytest.raises(ValueError, match="changed"):
            api.verify(verify)
        file.write_bytes(old)
    # Coordinately rewriting both payloads and both in-directory checksum manifests is
    # still detected because the recipient retained the original evaluation digest.
    predlock = args.output / "prediction-lock.json"
    evallock = eval_args.output / "evaluation-lock.json"
    predfile = args.output / "predictions.csv"
    predfile.write_bytes(predfile.read_bytes() + b"\n")
    changed = json.loads(predlock.read_bytes())
    changed["files"]["predictions.csv"] = api.file_sha(predfile)
    predlock.write_bytes(api.encoded(changed))
    labelfile = eval_args.output / "labels.csv"
    labelfile.write_bytes(labelfile.read_bytes().replace(b"004,1", b"004,0"))
    changed = json.loads(evallock.read_bytes())
    changed["prediction_lock_sha256"] = api.file_sha(predlock)
    changed["files"]["labels.csv"] = api.file_sha(labelfile)
    evallock.write_bytes(api.encoded(changed))
    with pytest.raises(ValueError, match="Externally retained"):
        api.verify(verify)


def test_conflicting_units_labeled_study_and_nonidentical_label_populations_fail(
    tmp_path, native_backend
):
    api = workflow()
    args, spec = train_and_setup(tmp_path, True)
    original = args.study.read_bytes()
    spec["input_protocol"]["features"]["size"]["unit"] = "cm3"
    args.study.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="size.unit"):
        api.predict(args)
    assert not args.output.exists()
    spec["outcome_column"] = "outcome"
    args.study.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="outcome_column=null"):
        api.predict(args)
    args.study.write_bytes(original)
    anchor = api.predict(args)
    labels = tmp_path / "bad.csv"
    labels.write_text("ID,target\n001,1\n001,0\n")
    ev = SimpleNamespace(
        run=args.output,
        labels=labels,
        expected_lock_sha256=anchor,
        expected_labels_sha256=None,
        output=tmp_path / "eval",
    )
    with pytest.raises(ValueError, match="unique and exactly"):
        api.evaluate(ev)
    labels.write_text("ID,target\n001,1\n002,1\n003,1\nextra,0\n")
    with pytest.raises(ValueError, match="unique and exactly"):
        api.evaluate(ev)
    assert (
        not ev.output.exists()
        and hashlib.sha256((args.output / "prediction-lock.json").read_bytes()).hexdigest()
        == anchor
    )
