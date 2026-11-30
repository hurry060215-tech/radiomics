import importlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

import ov_radiomics as rad


def test_public_style_is_local_and_preserves_existing_artists():
    figure, (left, right) = plt.subplots(1, 2)
    try:
        before = matplotlib.rcParams.copy()
        old_line = left.plot([2, 3], [-1, 3], color="magenta")[0]
        right_color = right.spines["bottom"].get_edgecolor()
        style = importlib.import_module("ov_radiomics.plot_style")
        assert style.style_axes(left) is left
        assert not left.spines["top"].get_visible()
        assert right.spines["bottom"].get_edgecolor() == right_color
        assert old_line.get_color() == "magenta"
        assert before == matplotlib.rcParams.copy()
        assert to_hex(style.DIVERGING(0.0)) == style.COLORS["negative"].lower()
        assert to_hex(style.DIVERGING(1.0)) == style.COLORS["positive"].lower()
    finally:
        plt.close(figure)


def test_curve_and_matrix_style_preserve_semantics_and_user_overrides(native_backend):
    style = rad.plot_style
    figure, axes = plt.subplots(2, 2)
    try:
        y = [0, 0, 1, 1]
        p = [0.1, 0.4, 0.35, 0.8]
        roc, matrix, dca, probabilities = axes.flat
        assert rad.plot_roc(y, {"A": p}, ax=roc, palette={"A": "#6B4190"}) is roc
        rad.plot_roc(y, {"B": p}, ax=roc, palette=["#38999E"])
        models = [line for line in roc.lines if "AUC=" in line.get_label()]
        assert [line.get_color() for line in models] == ["#6B4190", "#38999E"]
        assert len(roc.lines) == 3
        np.testing.assert_array_equal(models[0].get_xydata(), models[1].get_xydata())
        assert "0.750" in models[0].get_label()

        rad.plot_confusion_matrix(y, p, threshold=0.4, ax=matrix, cmap="cividis", normalize=True)
        image = matrix.images[0]
        assert image.get_cmap().name == "cividis"
        np.testing.assert_allclose(image.get_array(), [[0.5, 0.5], [0.5, 0.5]])
        assert all(not line.get_visible() for line in matrix.get_ygridlines())

        curve = rad.decision_curve(y, p, thresholds=[0.2, 0.4], backend="rust")
        rad.plot_dca(curve, ax=dca, ylim=(-0.5, 0.75))
        lines = {line.get_label(): line for line in dca.lines}
        for name, frame in curve.groupby("model"):
            np.testing.assert_array_equal(lines[name].get_ydata(), frame.net_benefit)
        assert lines["Treat all"].get_linestyle() != lines["Treat none"].get_linestyle()
        assert dca.get_ylim() == (-0.5, 0.75)
        rad.plot_prediction_scores(y, p, ax=probabilities)
        for bars, name in zip(probabilities.containers, ["negative", "positive"]):
            assert to_hex(bars[0].get_facecolor()) == style.COLORS[name].lower()
    finally:
        plt.close(figure)


def test_heatmap_and_embedding_maps_distinguish_signed_values_and_groups():
    pytest.importorskip("seaborn")
    pytest.importorskip("sklearn")
    figure, (heatmap, embedding) = plt.subplots(1, 2)
    try:
        correlation = pd.DataFrame([[1, -0.4], [-0.4, 1]], columns=["A", "B"], index=["A", "B"])
        rad.plot_correlation(correlation, ax=heatmap)
        assert heatmap.collections[0].get_cmap().name == rad.plot_style.DIVERGING.name
        assert heatmap.collections[0].get_clim() == (-1, 1)
        data = np.array([[1, 2], [2, 0], [3, 5], [5, 5]])
        rad.plot_embedding(data, ["B", "A", None, "B"], ax=embedding)
        figure.canvas.draw()
        points = embedding.collections[0]
        assert len(points.get_offsets()) == len(data)
        assert [text.get_text() for text in embedding.get_legend().get_texts()] == [
            "A",
            "B",
            "Missing",
        ]
        assert [to_hex(color) for color in points.get_facecolors()] == [
            rad.plot_style.CATEGORICAL[1].lower(),
            rad.plot_style.CATEGORICAL[0].lower(),
            rad.plot_style.COLORS["neutral"].lower(),
            rad.plot_style.CATEGORICAL[1].lower(),
        ]
    finally:
        plt.close(figure)
