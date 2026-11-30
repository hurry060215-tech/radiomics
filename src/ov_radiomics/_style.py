"""Shared, axes-local defaults for scientific figures."""

from matplotlib.colors import LinearSegmentedColormap

COLORS = {
    "primary": "#176B75",
    "secondary": "#AF582D",
    "neutral": "#536477",
    "ink": "#203342",
    "grid": "#D8E1E5",
    "positive": "#AF582D",
    "negative": "#176B75",
}
CATEGORICAL = (
    COLORS["primary"],
    COLORS["secondary"],
    "#52669C",
    "#758646",
    "#8B6185",
    "#A77B2D",
    "#488C9D",
    "#735746",
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "radiomics_sequential", ["#F4F8F7", "#9DCBCD", "#468F96", "#105862", "#113D47"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "radiomics_diverging",
    [COLORS["negative"], "#A5CDCD", "#FAF9F5", "#E1B9A1", COLORS["positive"]],
    N=257,
)


def style_axes(ax):
    """Apply the shared axis treatment without modifying Matplotlib's global settings."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["neutral"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=COLORS["ink"], length=3)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    ax.title.set_color(COLORS["ink"])
    ax.title.set_fontweight("semibold")
    ax.grid(False, axis="x")
    ax.grid(True, axis="y", color=COLORS["grid"], linewidth=0.6)
    return ax
