"""Paired curves and publication output must use the original fitted study."""

import numpy as np
import pandas as pd
import pytest

import ov_radiomics as rad

pytestmark = pytest.mark.usefixtures("native_backend")


@pytest.fixture(scope="module")
def clinical():
    return rad.study.analyze_study(None, demo=True)


def test_research_figures_use_saved_rows_without_global_style_leakage(clinical):
    from matplotlib import pyplot as plt

    default = plt.rcParams["font.size"]
    before = clinical.predictions.copy()
    with rad.pl.style(palette=["#ac4211", "#057177"], font_size=12, dpi=120):
        ax = rad.pl.roc(clinical, bootstrap=15)
        assert ax.lines[0].get_color() == "#ac4211" and len(ax.collections) == 2
        assert ax.xaxis.label.get_fontsize() == 12
        assert ax.figure.dpi == 120
        assert len(rad.pl.site_roc(clinical).axes) == 3
        for fn in (
            rad.pl.pr,
            rad.pl.calibration,
            rad.pl.dca,
            rad.pl.radar,
            rad.pl.heatmap,
            rad.pl.shap,
            rad.pl.nomogram,
            rad.pl.forest,
        ):
            assert fn(clinical).figure
    assert plt.rcParams["font.size"] == default
    assert rad.pl.roc(clinical).lines[0].get_color() == rad.plot_style.CATEGORICAL[0]
    curves = rad.pl.panel(
        [lambda ax: rad.pl.roc(clinical, ax=ax), lambda ax: rad.pl.pr(clinical, ax=ax)]
    )
    assert len(curves.axes) == 2
    pd.testing.assert_frame_equal(clinical.predictions, before)
    plt.close("all")


def test_patient_views_nested_cv_and_stability_plots():
    from matplotlib import pyplot as plt

    data = rad.datasets.binary().dropna(subset=["outcome"])
    study = rad.Radiomics(data, features=["age", "texture", "volume", "noise"])
    result = study.compare(cv=3, selection="mrmr", top_k=2, models=["LR", "RandomForest"])
    assert result.best_model in result.models
    rad.pl.roc(result)
    rad.pl.calibration(result)
    rad.pl.stability(result)
    repeated = rad.evaluation.stability(data, study.features, cv=3, repeats=2, top_k=2)
    assert rad.pl.stability(repeated, matrix=True).images[0].get_array().shape == (4, 6)
    views = rad.multimodal.compare(data, {"image": ["volume", "texture"], "clinical": ["age"]})
    comparison = views.increment("clinical", "image+clinical", n_bootstrap=20)
    assert len(comparison) == 6 and comparison.n.eq(len(data.query("split=='val'"))).all()
    assert len(rad.pl.roc(views).lines) >= 4
    with pytest.raises(ValueError, match="held-out"):
        views.patient_scores("train")
    plt.close("all")


def test_survival_figures_and_covariate_identity():
    from matplotlib import pyplot as plt

    data = rad.datasets.survival()
    cohort = rad.Radiomics(data, features=["age", "score"])
    result = cohort.survival()
    assert len(rad.pl.survival(result).axes) == 4
    assert rad.pl.forest(result).get_xscale() == "log"
    assert rad.pl.nomogram(result).figure
    x = data[["patient_id", "age", "score"]]
    fig = rad.pl.risk_panel(result, x.sample(frac=1))
    assert fig.axes[2].images[0].get_array().shape == (2, 80)
    with pytest.raises(ValueError):
        rad.pl.risk_panel(result, pd.concat([x, x]))
    assert rad.pl.raincloud(result.predictions.risk_score, result.predictions.split).collections
    assert len(rad.pl.waterfall(result.predictions.risk_score).patches) == len(data)
    plt.close("all")


def test_publication_tables_and_named_figures_are_local_and_non_destructive(tmp_path, clinical):
    from matplotlib import pyplot as plt

    out = tmp_path / "manuscript"
    rad.report.export(clinical, out, figures={"ROC": rad.pl.roc(clinical)}, dpi=80)
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "figures/figure-01.svg").exists()
    assert not list(out.glob("tables/*predictions*"))
    assert "Synthetic data" in (out / "index.html").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        rad.report.export(clinical, out)
    plt.close("all")


def test_office_preserves_text_ids_and_does_not_execute_formulas(tmp_path):
    excel = pytest.importorskip("openpyxl")
    docx = pytest.importorskip("docx")
    table = pd.DataFrame(dict(case=["001", "=1+1"], risk=[0.3, 0.6]))
    out = rad.report.export({"scores": table}, tmp_path / "office", formats=["docx", "xlsx"])
    sheet = excel.load_workbook(out / "tables.xlsx").active
    assert sheet["A2"].value == "001"
    assert sheet["A3"].value == "=1+1" and sheet["A3"].data_type == "s"
    assert docx.Document(out / "report.docx").tables[0].cell(1, 0).text == "001"
    assert np.isclose(sheet["B3"].value, 0.6)
