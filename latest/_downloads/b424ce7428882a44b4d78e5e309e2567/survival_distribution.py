"""Describe right-censored follow-up by source group with Kaplan–Meier curves."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import output_directory, sha256, write_json
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ov_radiomics.plot_style import CATEGORICAL, COLORS, style_axes


def survival_table(group):
    from statsmodels.duration.survfunc import SurvfuncRight

    times = group.duration.to_numpy(dtype=float)
    event = group.event.to_numpy(dtype=int)
    km = SurvfuncRight(times, event)
    counts = group.groupby("duration", sort=True).event.agg(["size", "sum"])
    table = pd.DataFrame(index=counts.index)
    table["at_risk_before"] = counts["size"].iloc[::-1].cumsum().iloc[::-1]
    table["events"] = counts["sum"].astype(int)
    table["censored"] = (counts["size"] - table.events).astype(int)
    # At event/censor ties, censor ticks use S(t) after the event at t.
    positions = np.searchsorted(km.surv_times, table.index, side="right")
    table["survival"] = np.r_[1.0, km.surv_prob][positions]
    np.testing.assert_array_equal(table.loc[km.surv_times, "at_risk_before"], km.n_risk)
    np.testing.assert_array_equal(table.loc[km.surv_times, "events"], km.n_events)
    return table.reset_index()


def run(input_path, output, time_unit="source units"):
    import statsmodels

    data = pd.read_csv(input_path, dtype={"ID": str, "group": str}, keep_default_na=False)
    required = {"ID", "duration", "event", "group"}
    if not required.issubset(data.columns) or data.empty:
        raise ValueError("Supply a nonempty CSV with ID, duration, event and group.")
    if (
        data.ID.str.strip().eq("").any()
        or data.ID.duplicated().any()
        or data.group.str.strip().eq("").any()
    ):
        raise ValueError("Each source record requires a unique, nonempty ID and a group.")
    for column in ("event", "duration"):
        data[column] = pd.to_numeric(data[column], errors="raise")
    if not data.event.isin([0, 1]).all():
        raise ValueError("Use 1 for an observed event and 0 for right censoring.")
    if not np.isfinite(data.duration).all() or data.duration.lt(0).any():
        raise ValueError("Follow-up times must be finite and nonnegative.")
    groups = sorted(data.group.unique())
    maximum = float(data.duration.max())
    span = max(maximum, 1.0)
    ticks = MaxNLocator(nbins=5).tick_values(0, span)
    ticks = ticks[(ticks >= 0) & (ticks <= maximum)]
    fig, (ax, risk_ax) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8, 4.8 + 0.30 * len(groups)),
        gridspec_kw={"height_ratios": (4.5, 0.55 + 0.30 * len(groups))},
        layout="constrained",
    )
    style_axes(ax)
    tables, risks, totals = [], [], {}
    for i, label in enumerate(groups):
        rows = data.loc[data.group.eq(label)]
        table = survival_table(rows)
        color = CATEGORICAL[i % len(CATEGORICAL)]
        ax.step(
            np.r_[0, table.duration],
            np.r_[1.0, table.survival],
            where="post",
            color=color,
            lw=2,
            label=str(label),
        )
        censored = table.loc[table.censored.gt(0)]
        ax.plot(censored.duration, censored.survival, "+", color=color, markersize=6)
        risk_counts = (
            len(rows) - np.searchsorted(np.sort(rows.duration), ticks, side="left")
        ).tolist()
        for time, at_risk in zip(ticks, risk_counts):
            risks.append(dict(group=label, time=time, at_risk_before=at_risk))
            risk_ax.text(time, i, str(at_risk), color=COLORS["ink"], ha="center", va="center")
        risk_ax.text(
            -0.04,
            i,
            label,
            transform=risk_ax.get_yaxis_transform(),
            ha="right",
            va="center",
            weight="bold",
            color=color,
        )
        tables.append(table.assign(group=label))
        totals[label] = dict(
            records=len(rows), events=int(table.events.sum()), censored=int(table.censored.sum())
        )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="+", linestyle="none", color=COLORS["neutral"]))
    ax.legend(handles, [*labels, "Censored"], frameon=False)
    ax.set(
        xlim=(-span * 0.02, span * 1.02),
        ylim=(-0.015, 1.025),
        ylabel="Event-free probability",
        xlabel=f"Follow-up ({time_unit})",
    )
    ax.set_xticks(ticks)
    ax.tick_params(labelbottom=True)
    ax.set_title("Kaplan–Meier estimates by source group", loc="left", weight="bold")
    risk_ax.set_ylim(len(groups) - 0.5, -0.5)
    risk_ax.set_axis_off()
    risk_ax.set_title(
        "Records at risk", loc="left", fontsize=10, weight="bold", color=COLORS["ink"]
    )
    dest = output_directory(output)
    pd.concat(tables, ignore_index=True).to_csv(dest / "survival-table.csv", index=False)
    pd.DataFrame(risks).to_csv(dest / "risk-table.csv", index=False)
    write_json(
        dest / "summary.json",
        dict(
            groups=totals,
            event=1,
            censor=0,
            time_unit=time_unit,
            estimator="Kaplan-Meier; statsmodels SurvfuncRight",
            statsmodels=statsmodels.__version__,
            input_sha256=sha256(input_path),
            script_sha256=sha256(__file__),
        ),
    )
    for ext in ("png", "svg", "pdf"):
        fig.savefig(dest / f"survival.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="CSV with ID, group, duration, event"
    )
    parser.add_argument("--output", required=True, type=Path, help="New local results directory")
    parser.add_argument("--time-unit", default="source units", help="Documented follow-up unit")
    args = parser.parse_args()
    print(run(args.input, args.output, args.time_unit))
