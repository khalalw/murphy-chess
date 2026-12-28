"""Calibration of the selected mistake-chance models over the full probability range."""

import numpy as np
import pandas as pd


MODELS = ("G", "G-lite")
MARKERS = {
    "Lichess": dict(marker="o", color="#285cbc", edgecolors="white", linewidths=0.7),
    "Local": dict(marker="D", facecolors="none", edgecolors="#b74915", linewidths=1.5),
    "G": dict(marker="o", color="#285cbc", edgecolors="white", linewidths=0.7),
    "G-lite": dict(marker="D", facecolors="none", edgecolors="#b74915", linewidths=1.5),
    "Murphy 1": dict(marker="+", color="#007567", linewidths=1.8),
    "G-slim": dict(marker="+", color="#007567", linewidths=1.8),
}


def calibration_table(test, predictions, config, *, models=MODELS):
    """Keep empty bins and use positional alignment even for a filtered validation frame."""
    models = tuple(models)
    if not models or len(set(models)) != len(models) or not set(models).issubset(MARKERS):
        raise ValueError("Choose distinct registered model names")
    step = config["report"]["calibration_step"]
    cut = config["report"]["low_rating_cut"]
    if not 0 < step <= 1 or not np.isclose(step * round(1 / step), 1):
        raise ValueError("The calibration step must divide the unit interval evenly")
    count = round(1 / step)
    # Direct division keeps boundaries such as 0.15 at the same float as a
    # forecast of 0.15. Multiplying 3 * 0.05 would put it in the preceding bin.
    edges = np.arange(count + 1) / count
    y = test.mistake.to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Expected binary mistake labels")
    cohorts = {"overall": np.ones(len(test), dtype=bool), f"under_{cut}": test.rating.to_numpy() < cut}
    tables = []
    for cohort, mask in cohorts.items():
        for model in models:
            p = np.asarray(predictions[model], dtype=float)
            if p.shape != y.shape or not ((0 <= p) & (p <= 1)).all():
                raise ValueError(f"Expected one {model} forecast in [0, 1] per position")
            frame = pd.DataFrame({"forecast": p[mask], "mistake": y[mask]})
            # Only the internal edges partition the rows. An exact 1 stays in the last bin.
            bins = np.searchsorted(edges[1:-1], frame.forecast, side="right")
            stats = frame.groupby(bins).agg(n=("mistake", "size"), mistakes=("mistake", "sum"),
                                            predicted=("forecast", "mean"), observed=("mistake", "mean"))
            stats = stats.reindex(range(count))
            stats[["n", "mistakes"]] = stats[["n", "mistakes"]].fillna(0).astype(int)
            tables.append(stats.assign(cohort=cohort, model=model, lower=edges[:-1], upper=edges[1:]))
    columns = ["cohort", "model", "lower", "upper", "n", "mistakes", "predicted", "observed"]
    return pd.concat(tables, ignore_index=True)[columns]


def _plot(table, headings, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    # Show the first four bins in more detail, with the same axes for both cohorts.
    limits = [1.0]
    edges = table.upper.unique()
    if len(edges) > 4:
        limits.append(edges[3])
    fig = Figure(figsize=(11, 4 * len(limits)), layout="constrained")
    axes = fig.subplots(len(limits), 2, squeeze=False, sharey="row")
    ink = "#172e43"
    models = table.model.unique()
    for i, limit in enumerate(limits):
        shown = table[(table.n > 0) & (table.upper <= limit)]
        ymax = max(limit, np.ceil(20 * shown.observed.max()) / 20)
        tick = 0.05 if ymax <= 0.3 else 0.1 if ymax <= 0.6 else 0.2
        for j, (cohort, title) in enumerate(headings.items()):
            ax = axes[i, j]
            ax.set_title(title if i == 0 else f"Forecasts below {limit:.0%}",
                         loc="left", color=ink, weight="bold")
            ax.set_axisbelow(True)
            ax.grid(color="#e1e9f0")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=ink, pad=5)
            ax.set_xticks(np.linspace(0, limit, 6 if i == 0 else 5))
            ax.set_yticks(np.arange(0, ymax + 1e-8, tick))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set(xlim=(-0.025 * limit, 1.025 * limit), ylim=(-0.04 * ymax, 1.04 * ymax))
            ax.plot([0, limit], [0, limit], "--", color="#8190a0", lw=1.3, label="Perfect calibration",
                    zorder=1)
            group = shown[shown.cohort == cohort]
            for model in models:
                rows = group[group.model == model]
                ax.scatter(rows.predicted, rows.observed, s=24 + 1.6 * np.sqrt(rows.n),
                           label=model, zorder=3, **MARKERS[model])
            if group.empty:
                ax.text(0.05, 0.8, "No forecasts in this range", transform=ax.transAxes, color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)
    fig.supxlabel("Mean predicted mistake probability   ·   Larger markers represent more positions",
                  color=ink, fontsize=11)
    fig.supylabel("Observed mistake rate", color=ink, fontsize=11)
    fig.savefig(path, dpi=160)


def _cells(row):
    if not row.n:
        return ["0 of 0", "—", "—"]
    return [f"{row.mistakes:,} of {row.n:,}", f"{row.predicted:.2%}", f"{row.observed:.2%}"]


def write_calibration(out, test, predictions, config, *, models=MODELS, sample="validation"):
    """Write aggregate data and a reliability diagram. Return the corresponding Markdown section."""
    table = calibration_table(test, predictions, config, models=models)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "range_calibration.csv", index=False)
    cut = config["report"]["low_rating_cut"]
    headings = {"overall": f"All {sample} positions · {len(test):,}",
                f"under_{cut}": f"Mover rating below {cut:,} · {(test.rating < cut).sum():,}"}
    _plot(table, headings, out / "range_calibration.png")
    lines = ["## Calibration across the full probability range", "",
             "Each model groups positions by its own forecast. Bins include their lower edge and "
             "exclude their upper edge, except the last bin includes 100%. The mean is the average "
             "forecast in the bin. The observed rate is the share of positions labeled as mistakes. "
             "A dash marks an empty bin. Rates based on few positions can vary sharply.", "",
             "![Calibration for all positions and lower-rated movers](range_calibration.png)", "",
             "[Download the counts and rates](range_calibration.csv)"]
    headers = [f"{name} {field}" for name in table.model.unique()
               for field in ("mistakes", "mean", "observed")]
    for cohort, title in headings.items():
        group = table[table.cohort == cohort]
        lines += ["", f"### {title}", "",
                  "| Forecast bin | " + " | ".join(headers) + " |",
                  "|---|" + "---:|" * len(headers)]
        for (low, high), rows in group.groupby(["lower", "upper"]):
            label = f"{low:.0%}–{'<' if high < 1 else ''}{high:.0%}"
            cells = [cell for row in rows.itertuples() for cell in _cells(row)]
            lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines) + "\n"
