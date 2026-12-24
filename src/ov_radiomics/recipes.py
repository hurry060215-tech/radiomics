"""Sixteen reproducible study flows for the independent wheel and optional OV adapter."""

import argparse
import json
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluation, ml, multimodal, pl, study, survival, validation
from ._native_common import measurement_protocol, string_value
from ._recipe_data import NAMES, NOTES, SEQUENCES, RecipeInputs, patient_columns, prepare
from ._recipe_measurements import Measurements, measure
from ._region_io import new_directory, write_json
from ._validation import verified_index
from .cohort import Radiomics
from .harmonization import ComBat
from .inference import load_inference

__all__ = [
    "catalog",
    "load",
    "templates",
    "prepare",
    "measure",
    "run",
    "predict",
    "RecipeInputs",
    "Measurements",
    "Run",
]


def catalog():
    """Return the available tasks, named image inputs and interpretation notes."""
    return pd.DataFrame(
        [
            dict(
                number=i,
                title=title,
                sequences=", ".join(SEQUENCES.get(i, ("CT",))),
                method=NOTES[i],
            )
            for i, title in enumerate(NAMES, 1)
        ]
    )


def templates(number, output):
    """Write starter CSV headers and a relative command for one local research design."""
    names = patient_columns(number)
    if number == 15:
        names.append("calibration")
    if number in (14, 15):
        names.extend(("rad_001", "rad_002"))
    sequences = SEQUENCES.get(number, ("CT",))
    fields = ["sample_id", "patient_id", "image", "mask", "roi_label"]
    if number == 10:
        fields.extend(("lesion_id", "modality", "region"))
    command = f"ov-radiomics recipe {number} --data patients.csv"
    with new_directory(output) as folder:
        pd.DataFrame(columns=names).to_csv(folder / "patients.csv", index=False)
        for name in sequences:
            pd.DataFrame(columns=fields).to_csv(folder / (name + ".csv"), index=False)
            command += f" --sequence {name} {name}.csv"
        if number == 2:
            command += " --study-type CHOOSE_DESIGN"
        command += " --output study"
        help_text = [
            f"# {number:02d} · {NAMES[number - 1]}",
            NOTES[number],
            "Use one row per patient. Set split to train or val. Preserve ID text.",
            "For a simulation append --synthetic. For local data use the following command "
            "from this folder after filling the CSV files.",
            command,
        ]
        if number == 2:
            help_text.append(
                "Replace CHOOSE_DESIGN with independent_site or "
                "retrospective_temporal. For a simulation use --synthetic "
                "and omit --study-type."
            )
        if number in (14, 15):
            help_text.append("Replace rad_001 and rad_002 with the full set of rad_ columns.")
        if number == 15:
            help_text.append("calibration=1 denotes a separate development calibration sample.")
        if sequences:
            help_text.append(
                "Use relative NIfTI paths and a positive integer roi_label "
                "(blank selects 1). Match the image and mask grid."
            )
        (folder / "README.md").write_text("\n\n".join(help_text) + "\n", encoding="utf8")
    return Path(output)


@dataclass
class Run:
    path: Path
    summary: dict
    tables: dict
    figures: dict

    @property
    def metrics(self):
        return self.tables["metrics"]

    @property
    def predictions(self):
        """Per-record predictions, including a stage or split for analysis."""
        return self.tables["predictions"]

    @property
    def models(self):
        """Paths to local model artifacts. Clinical outcomes stay in the study directory."""
        names = (
            "development/model.rad",
            "recipient/model.rad-inference",
            "model.rad-inference",
            "stacked.rad",
            "model/model.json",
            "model/models.json",
            "model/manifest.json",
            "combat.json",
            "habitat.json",
            "clinical-model/model.json",
            "unadjusted-model/model.json",
        )
        result = {n: self.path / n for n in names if (self.path / n).is_file()}
        for p in self.path.glob("view-*.rad"):
            result[p.name] = p
        return result

    def patient_scores(self, group=None, target_class=None):
        """Return paired predictions by patient without re-fitting or reading new outcomes."""
        from ._result_io import patient_scores

        return patient_scores(self, group, target_class)

    def predict(self, data):
        return predict(self.path, data)

    def save(self, output):
        """Copy the complete verified study into a new directory."""
        from ._result_io import copy_run

        return copy_run(self.path, output)


def load(folder, *, expected_sha256=None):
    """Open a completed study without refitting. Verify the independent digest if supplied."""
    from ._result_io import restore

    return restore(folder, expected_sha256)


def _blank(frame, names):
    return frame[["patient_id", *names]].copy()


def _external(m, folder, study_type):
    train = m.data.query("split == 'train'")
    site = m.data.query("split == 'val'")
    if train.outcome.isna().any() or m.data.center.isna().any():
        raise ValueError("Training outcomes and center assignments are required.")
    if study_type == "independent_site" and set(train.center) & set(site.center):
        raise ValueError("External-site recipe requires disjoint site labels.")
    features = m.views["image"]
    development = Radiomics(train, features=features).train(
        cv=3, inner_cv=2, random_state=m.inputs.seed
    )
    developer = folder / "development"
    recipient = folder / "recipient"
    developer.mkdir()
    recipient.mkdir()
    model = development.models["LR"]
    model.save(developer / "model.rad")
    model.export_inference(recipient / "model.rad-inference")
    blinded = site[["patient_id", "center", *features]].copy()
    blinded["sample_id"] = blinded.patient_id
    blinded["cohort"] = "external"
    blinded.to_csv(recipient / "features.csv", index=False)
    spec = dict(
        schema_version=1,
        table="features.csv",
        id_column="sample_id",
        patient_column="patient_id",
        cohort_column="cohort",
        outcome_column=None,
        numeric_features=features,
        categorical_features=[],
    )
    protocol = measurement_protocol(site)
    if protocol:
        spec["input_protocol"] = {
            "schema_version": 1,
            "features": {k: v for k, v in protocol["features"].items() if k in features},
        }
    write_json(recipient / "study.json", spec)
    lock = validation.freeze(
        recipient / "model.rad-inference",
        recipient / "study.json",
        recipient / "predictions",
        study_type=study_type,
    )
    # Publish the local outcome file only after the prediction archive is sealed.
    labels = pd.DataFrame({"ID": site.patient_id, "target": site.outcome.map(string_value)})
    labels.iloc[::-1].to_csv(recipient / "outcomes.csv", index=False)
    ev = validation.score_site(
        recipient / "predictions",
        recipient / "outcomes.csv",
        recipient / "evaluation",
        expected_lock_sha256=lock,
    )
    validation.verify_archive(
        recipient / "predictions", recipient / "evaluation", expected_evaluation_sha256=ev
    )
    report = json.loads((recipient / "evaluation/metrics.json").read_bytes())
    scores = pd.read_csv(
        recipient / "predictions/predictions.csv", dtype={"ID": str}, keep_default_na=False
    ).rename(columns={"ID": "patient_id"})
    merged = scores.merge(site[["patient_id", "outcome"]], validate="one_to_one", on="patient_id")
    m.tables["predictions"] = merged.copy()
    known = merged.loc[merged.outcome.notna()]
    if len(known) and known.outcome.nunique() == 2:
        truth = known.outcome.map(string_value).eq(report["positive_class"]).astype(int)
        m.figures["External ROC"] = pl.roc((truth, known[["probability"]])).figure
    rows = [dict(center="Overall", **report["overall"])]
    rows.extend(dict(center=k, **v) for k, v in report["by_center"].items())
    m.tables["metrics"] = pd.DataFrame(rows).drop(columns="calibration", errors="ignore")
    m.tables["locks"] = pd.DataFrame([dict(study_type=study_type, predictions=lock, evaluation=ev)])
    return "external", scores[["patient_id", "probability"]]


def _views(m, folder):
    result = multimodal.compare(
        m.data, m.views, seed=m.inputs.seed, combinations_mode="joint", late_fusion=True
    )
    m.tables.update(metrics=result.metrics, predictions=result.predictions)
    paths = {}
    for i, (name, fitted) in enumerate(result.models.items()):
        paths[name] = f"view-{i:02d}.rad"
        fitted.models["LR"].save(folder / paths[name])
    if result.fusion is None:
        raise RuntimeError("Missing fitted out-of-fold fusion model.")
    result.fusion.save(folder / "stacked.rad")
    write_json(folder / "views.json", paths)
    joint = "+".join(m.views)
    result.models[joint].models["LR"].export_inference(folder / "model.rad-inference")
    truth, scores = result.patient_scores()
    if truth.nunique() == 2:
        m.figures["Paired holdout ROC"] = pl.roc((truth, scores)).figure
    m.tables["patient_probabilities"] = scores.reset_index()
    return "joint", scores[[joint]].rename(columns={joint: "probability"}).reset_index()


def _classical(m, folder):
    task = "regression" if m.inputs.number == 5 else "multiclass"
    first = "Ridge" if task == "regression" else "LR"
    config = dict(
        features=m.views["image"],
        models=[first, "RandomForest"],
        model_params={"RandomForest": {"trees": 40}},
        cv=3,
        inner_cv=2,
        seed=m.inputs.seed,
    )
    comparison = ml.compare(m.data, task=task, **config)
    comparison.save(folder / "model")
    m.tables.update(
        metrics=comparison.metrics, predictions=comparison.predictions, folds=comparison.folds
    )
    held = comparison.predictions.loc[comparison.predictions.model == comparison.best_model].copy()
    if task == "multiclass":
        contrasts = ml.compare_ovr(m.data, **config)
        m.tables["ovr"] = comparison.ovr
        m.tables["refitted_contrasts"] = pd.concat(
            [fit.metrics.assign(contrast=label) for label, fit in contrasts.items()],
            ignore_index=True,
        )
        m.figures["One versus rest"] = pl.roc(comparison, target_class=comparison.classes[0]).figure
        score_columns = ["probability::" + label for label in comparison.classes]
    else:
        from matplotlib.figure import Figure

        from .plot_style import COLORS, style_axes

        fig = Figure(figsize=(6, 4), constrained_layout=True)
        ax = style_axes(fig.subplots())
        ax.scatter(held.prediction, held.y_true - held.prediction, color=COLORS["primary"])
        ax.axhline(0, ls="--", lw=1, color=COLORS["neutral"])
        ax.set(
            xlabel="Predicted value", ylabel="Observed minus predicted", title="Holdout residuals"
        )
        m.figures["Residuals"] = fig
        score_columns = ["prediction"]
    return "comparison", held[["patient_id", *score_columns]]


def _time_to_event(m, folder, models, horizons, endpoint, unit):
    groups = dict(m.views, combined=m.views["image"] + m.views["clinical"])
    high_dim = m.inputs.number == 14
    methods = (("lasso", "elastic_net") if high_dim else ("cox",)) if models is None else models
    result = survival.compare_survival(
        m.data,
        groups,
        models=methods,
        seed=m.inputs.seed,
        screen_k=20 if high_dim else None,
        folds=3,
        horizons=horizons,
        endpoint=endpoint,
        unit=unit,
    )
    result.save(folder / "model")
    m.tables.update(
        metrics=result.metrics,
        predictions=result.predictions,
        km=result.km,
        roc=result.roc,
        coefficients=result.coefficients,
        diagnostics=result.diagnostics,
        cv=result.cv,
        calibration=result.calibration,
        dca=result.dca,
        exclusions=result.exclusions,
    )
    if not high_dim:
        basic = survival.analyze_survival(
            m.data, groups["combined"], horizons=horizons, endpoint=endpoint, unit=unit
        )
        m.figures["Kaplan–Meier"] = pl.survival(basic)
        m.figures["Hazard ratios"] = pl.forest(basic).figure
    else:
        from matplotlib.figure import Figure

        from .plot_style import style_axes

        fig = Figure(figsize=(6, 4), constrained_layout=True)
        ax = style_axes(fig.subplots())
        if result.cv.empty:
            validation_rows = result.metrics.loc[result.metrics.split == "val"]
            labels = validation_rows.feature_set + " / " + validation_rows.model
            ax.barh(labels, validation_rows.harrell_c)
            ax.set(xlabel="Harrell C", xlim=(0, 1), title="Held-out concordance")
            m.figures["Concordance"] = fig
        else:
            for (name, method), part in result.cv.groupby(["feature_set", "model"]):
                ax.plot(np.arange(1, len(part) + 1), part.mean_loss, label=f"{name} · {method}")
            ax.set(
                xlabel="Penalty index (strong to weak)",
                ylabel="Validation loss",
                title="Patient folds",
            )
            ax.legend(fontsize=8, frameon=False)
            m.figures["Penalty selection"] = fig
    held = result.predictions.query("split == 'val'")
    fields = [
        "patient_id",
        "feature_set",
        "model",
        "risk_score",
        *[name for name in held if name.startswith("survival_")],
    ]
    return "survival", held[fields]


def _binary(m, folder):
    names = [column for group in m.views.values() for column in group]
    fixed = m.inputs.number == 16
    result = study.analyze_study(
        m.data,
        features=names,
        folds=3,
        top_k=len(names) if fixed else min(6, len(names)),
        method="filter" if fixed else "mrmr",
        correlation=1.0 if fixed else 0.9,
        seed=m.inputs.seed,
    )
    result.save(folder / "model")
    m.tables.update(
        metrics=result.metrics,
        selection=result.tables["selection"],
        predictions=result.predictions,
        exclusions=result.exclusions,
    )
    held = result.predictions.query("stage == 'holdout'")
    if held.outcome.nunique() == 2:
        m.figures["Holdout ROC"] = pl.roc(result).figure
    if m.inputs.number == 16:
        base = study.analyze_study(
            m.data,
            features=m.views["clinical"],
            folds=3,
            seed=m.inputs.seed,
            method="filter",
            correlation=1.0,
        )
        base.save(folder / "clinical-model")
        old = base.predictions.query("stage == 'holdout'").set_index("patient_id")
        current = held.set_index("patient_id")
        if set(old.index) != set(current.index):
            raise ValueError(
                "Resolve incomplete clinical predictors to obtain identical patient sets."
            )
        paired = current[["outcome", "Logistic"]].rename(columns={"Logistic": "combined"})
        paired["clinical"] = old.Logistic
        m.tables.update(
            increment=evaluation.compare_risk(
                paired.reset_index(), "clinical", "combined", cutoffs=[0.2, 0.5], seed=m.inputs.seed
            ),
            contributions=result.tables["shap"],
            coefficients=result.tables["coefficients"],
        )
        m.figures["Contributions"] = pl.shap(result).figure
        m.figures["Paired ROC"] = pl.roc(
            (paired.outcome, paired[["clinical", "combined"]]), bootstrap=200, seed=m.inputs.seed
        ).figure
    if m.inputs.number == 15:
        original = m.inputs.data.loc[m.inputs.data.patient_id.isin(m.data.patient_id)]
        raw = study.analyze_study(
            original,
            features=names,
            folds=3,
            top_k=min(6, len(names)),
            method="mrmr",
            seed=m.inputs.seed,
        )
        raw.save(folder / "unadjusted-model")
        m.tables["metrics"] = pd.concat(
            [raw.metrics.assign(correction="none"), result.metrics.assign(correction="ComBat")],
            ignore_index=True,
        )
    return "binary", held[["patient_id", "Logistic"]].rename(columns={"Logistic": "probability"})


def _check_predictions(expected, actual):
    keys = [k for k in ("patient_id", "feature_set", "model") if k in expected]
    left = verified_index(expected, keys).sort_index()
    right = verified_index(actual, keys).sort_index()
    if not left.index.equals(right.index):
        raise ValueError("Reloaded model returned different patients or model IDs.")
    x = left.to_numpy(dtype=float)
    y = right[list(left)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.allclose(x, y, atol=1e-11, rtol=1e-10):
        raise ValueError("Reloaded model scores differ from the original validation outputs.")
    return dict(
        verified_rows=len(left), score_columns=list(left), maximum_error=float(np.max(abs(x - y)))
    )


def predict(folder, data):
    """Reload the saved primary model and score new unlabeled, already measured records."""
    folder = Path(folder)
    config = json.loads((folder / "recipe.json").read_bytes())
    if config.get("schema") != "ov-radiomics.recipe.v1":
        raise ValueError("Unsupported recipe format.")
    if isinstance(data, (str, Path)):
        from .cohort import _frame

        data = _frame(data)
    kind = config["model_type"]
    if "outcome" in data or "event" in data or "duration" in data:
        raise ValueError("Use an unlabeled feature table for replay.")
    if kind == "binary":
        if config["number"] == 15:
            data = ComBat.load(folder / "combat.json").transform(data)
        return study.predict_logistic(data, folder / "model/model.json")
    if kind == "survival":
        return survival.load_survival_models(folder / "model").predict(data)
    if kind == "comparison":
        return ml.load(folder / "model").predict(data)
    if kind not in ("joint", "external"):
        raise ValueError("Unknown model type.")
    path = folder / (
        "recipient/model.rad-inference" if kind == "external" else "model.rad-inference"
    )
    return (
        load_inference(path).predict(data, id_col="patient_id", patient_id="patient_id").dataframe
    )


def _index(folder, summary, tables, figures):
    import matplotlib.pyplot as plt

    from . import report

    title = f"{summary['number']:02d} · {summary['title']}"
    if summary["synthetic"]:
        title += " · Synthetic data"
    folder_tables = {k: v for k, v in tables.items() if isinstance(v, pd.DataFrame) and not v.empty}
    report.export(
        folder_tables, folder / "results", figures=figures, formats=("html",), title=title, dpi=150
    )
    for fig in figures.values():
        plt.close(fig)
    links = [
        ("results/index.html", "Tables and figures"),
        ("recipe.json", "Parameters and replay check"),
        ("unlabeled.csv", "Unlabeled inputs"),
        ("replay.py", "Prediction code"),
        ("model/index.html", "Detailed model report"),
        ("clinical-model/index.html", "Clinical report"),
        ("recipient/evaluation/metrics.json", "External evaluation"),
        ("recipient/predictions/prediction-lock.json", "Prediction lock"),
    ]
    body = "".join(
        f'<li><a href="{file}">{name}</a></li>' for file, name in links if (folder / file).exists()
    )
    reviews = summary.get("image_checks", {})
    warning = ""
    if reviews.get("repeated_sequences") or reviews.get("shared_across_patients"):
        warning = (
            "<p><strong>Review repeated input images.</strong> "
            f"{reviews['repeated_sequences']} sequences match an earlier scan for the same ID. "
            f"{reviews['shared_across_patients']} IDs share image values with other IDs. "
            "Check image_audit before interpreting the comparison.</p>"
        )
    (folder / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>body{{max-width:56rem;margin:auto;padding:5vw;"
        "font:17px/1.7 system-ui;color:#203342}a{color:#176b75}h1{line-height:1.2}</style>"
        f"<h1>{escape(title)}</h1>{warning}<p>{escape(summary['method'])}</p>"
        f"<p>{summary['input_rows']} input records · {summary['verified_rows']} verified "
        f"patient/model predictions after reload.</p><ul>{body}</ul></html>",
        encoding="utf8",
    )


def run(
    number,
    output,
    *,
    data=None,
    images=None,
    seed=42,
    synthetic=False,
    study_type=None,
    models=None,
    horizons=(12, 24, 36),
    endpoint="OS",
    unit="months",
    max_header_drift_mm=0.0,
    **options,
):
    """Execute a prepared analysis or choose a number (1–16) for the offline simulation.

    Supply data and matching images to replace the simulation. Call prepare
    and measure separately to inspect identities and intermediate products.
    """
    if isinstance(number, Measurements):
        if data is not None or images is not None or options or synthetic:
            raise ValueError("Use the prepared measurements or provide fresh inputs.")
        m = number
    else:
        inputs = prepare(
            number,
            data=data,
            images=images,
            seed=seed,
            max_header_drift_mm=max_header_drift_mm,
            synthetic=synthetic,
        )
        m = measure(inputs, **options)
    m = replace(m, tables=dict(m.tables), figures=dict(m.figures))
    inputs = m.inputs
    number = inputs.number
    if study_type is not None and number != 2:
        raise ValueError("study_type applies only to recipe 2.")
    if number == 2 and inputs.synthetic and study_type not in (None, "synthetic"):
        raise ValueError("Synthetic examples cannot establish an independent or temporal cohort.")
    if models is not None and number not in (13, 14):
        raise ValueError(
            "Recipe models is a survival option. Use ml.compare for arbitrary estimators."
        )
    output = Path(output).resolve()
    with new_directory(output) as folder:
        for key, model in m.fitted.items():
            model.save(folder / (key + ".json"))
        if number == 2:
            if not inputs.synthetic and study_type not in (
                "retrospective_temporal",
                "independent_site",
            ):
                raise ValueError("Provide the validation design for the external study.")
            kind, expected = _external(m, folder, "synthetic" if inputs.synthetic else study_type)
        elif number in (3, 6, 7, 8, 9, 10, 11, 12):
            kind, expected = _views(m, folder)
        elif number in (4, 5):
            kind, expected = _classical(m, folder)
        elif number in (13, 14):
            kind, expected = _time_to_event(m, folder, models, horizons, endpoint, unit)
        else:
            kind, expected = _binary(m, folder)
        columns = [column for group in m.views.values() for column in group]
        source = inputs.data if number == 15 else m.data
        if number == 15:
            columns += ["age", "sex", "center"]
        use = source.patient_id.isin(expected.patient_id)
        test = _blank(source.loc[use], columns).iloc[::-1]
        test.to_csv(folder / "unlabeled.csv", index=False)
        summary = dict(
            schema="ov-radiomics.recipe.v1",
            number=number,
            title=inputs.title,
            synthetic=inputs.synthetic,
            seed=inputs.seed,
            method=NOTES[number],
            views=m.views,
            measurement=m.settings,
            model_type=kind,
            input_rows=len(inputs.data),
            analysis_rows=len(m.data),
            validation_rows=len(test),
            training_rows=int(m.data.split.eq("train").sum()),
        )
        if "image_audit" in m.tables:
            audit = m.tables["image_audit"]
            summary["image_checks"] = dict(
                repeated_sequences=int(audit.identical_image_to.ne("").sum()),
                shared_across_patients=int(
                    audit.loc[audit.shared_across_patients, "patient_id"].nunique()
                ),
            )
        if kind == "survival":
            summary["survival"] = dict(
                horizons=list(horizons),
                endpoint=endpoint,
                unit=unit,
                models=list(m.tables["metrics"].model.unique()),
            )
        if kind == "external":
            summary["validation"] = m.tables["locks"].iloc[0].to_dict()
        write_json(folder / "recipe.json", summary)
        replay = predict(folder, test[test.columns[::-1]])
        summary.update(_check_predictions(expected, replay))
        from .cohort import _frame

        restored = predict(folder, _frame(folder / "unlabeled.csv"))
        persisted = _check_predictions(expected, restored)
        summary["maximum_error"] = max(summary["maximum_error"], persisted["maximum_error"])
        write_json(folder / "recipe.json", summary)
        (folder / "replay.py").write_text(
            "from pathlib import Path\nimport ov_radiomics as rad\n\n"
            "directory = Path(__file__).resolve().parent\n"
            'predictions = rad.recipes.predict(directory, directory / "unlabeled.csv")\n'
            "print(predictions.to_string(index=False))\n",
            encoding="utf8",
        )
        _index(folder, summary, m.tables, m.figures)
        from ._result_io import freeze_results

        freeze_results(folder, m.tables, m.figures)
    return Run(output, summary, m.tables, m.figures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", nargs="?", type=int, choices=range(1, 17))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--templates", action="store_true", help="Write blank CSV inputs and exit")
    parser.add_argument("--synthetic", action="store_true", help="Mark supplied data as simulated")
    parser.add_argument("--sequence", action="append", nargs=2, metavar=("NAME", "COHORT_CSV"))
    parser.add_argument("--study-type", choices=["independent_site", "retrospective_temporal"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.number is None:
        print(catalog().to_string(index=False))
        return
    if args.output is None:
        parser.error("Choose a fresh --output directory.")
    if args.templates:
        if args.sequence or args.data or args.study_type:
            parser.error("Use --templates without study data.")
        print(templates(args.number, args.output))
        return
    pairs = args.sequence or []
    if len(dict(pairs)) != len(pairs):
        parser.error("Each sequence must appear exactly once.")
    result = run(
        args.number,
        args.output,
        data=args.data,
        images=dict(pairs) or None,
        seed=args.seed,
        synthetic=args.synthetic,
        study_type=args.study_type,
    )
    print(json.dumps(result.summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
