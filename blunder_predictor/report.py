"""October validation or November final results, with pre-move audit links."""

import matplotlib
import numpy as np
import pandas as pd

from .models import band

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

NAMES = {
    "A": "Training mean",
    "B": "Smoothed bands",
    "C": "Logistic regression",
    "C+": "Boosting with win chance",
    "D": "Boosting with board features",
}
INK, BLUE, TEAL = "#172e43", "#285cbc", "#007567"


def reliability(y, predictions, step):
    # Bins centered at 0%, 5%, …, 30%, …, 100%. Keep the actual mean forecast.
    tables = []
    for model, p in predictions.items():
        frame = pd.DataFrame({"forecast": p, "mistake": np.asarray(y)})
        centers = np.floor(p / step + 0.5) * step
        bins = frame.groupby(centers).agg(predicted=("forecast", "mean"),
                                         observed=("mistake", "mean"), n=("mistake", "size"))
        tables.append(bins.rename_axis("center").reset_index().assign(model=model))
    return pd.concat(tables, ignore_index=True)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=6)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)


def plot_calibration(table, out, caption):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained", sharex=True, sharey=True)
    fig.suptitle(f"Forecasts and observed mistakes   ·   {caption}", color=INK, weight="bold")
    upper = min(1, max(0.4, np.ceil(table[["predicted", "observed"]].max().max() * 5) / 5))
    for ax, (model, name) in zip(axes.flat, NAMES.items()):
        bins = table[table.model == model]
        style(ax)
        ax.set_title(f"{model}    {name}", loc="left", color=INK, weight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlim=(-0.02, upper + 0.02), ylim=(-0.02, upper + 0.02))
        ax.grid(color="#e6ecf4")
        ax.plot([0, upper], [0, upper], "--", color="#8f9ead", lw=1.2)
        ax.scatter(bins.predicted, bins.observed, s=17 + 4 * np.sqrt(bins.n),
                   color=BLUE, alpha=0.8, edgecolors="white", linewidths=0.7, zorder=3)
    detail = axes[-1, -1]
    detail.set_axis_off()
    detail.set_title("Forecasts near 30%", loc="left", color=INK, weight="bold")
    close = table[np.isclose(table.center, 0.30)]
    entries = [("Model", "Predicted", "Observed", "Count")]
    entries.extend((r.model, f"{r.predicted:.1%}", f"{r.observed:.1%}", f"{r.n:,}")
                   for r in close.itertuples())
    for i, row in enumerate(entries):
        for j, cell in enumerate(row):
            detail.text([0, 0.45, 0.76, 0.99][j], 0.86 - i * 0.14, cell,
                        transform=detail.transAxes, ha="right" if j else "left",
                        color=TEAL if i and j == 2 else INK, weight="bold" if not i else "normal")
    fig.supxlabel("Mean predicted probability   ·   Larger dots represent more positions", fontsize=11)
    fig.supylabel("Observed mistake rate", fontsize=11)
    fig.savefig(out / "calibration.png", dpi=160)
    plt.close(fig)


def plot_rates(test, config, out, caption):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharex=True)
    fig.suptitle(f"Observed mistake rates   ·   {caption}", color=INK, weight="bold")
    groups = []
    for ax, feature, cuts, label in [
        (axes[0], "rating", "rating_cuts", "Mover rating"),
        (axes[1], "time_left", "time_cuts", "Seconds remaining"),
    ]:
        bands = band(test[feature], config["model"][cuts])
        rates = test.groupby(bands, observed=True).mistake.agg(["mean", "size"])
        groups.append(rates.rename_axis("band").reset_index().assign(feature=feature))
        style(ax)
        ax.set_title(label, color=INK, loc="left", weight="bold")
        ax.grid(axis="x", color="#e6ecf4")
        bars = ax.barh(rates.index.astype(str), rates["mean"], height=0.55, color=TEAL)
        ax.bar_label(bars, labels=[f"{p:.1%}  ({n:,})" for p, n in rates.itertuples(index=False)],
                     padding=5, color=INK, fontsize=9)
        ax.invert_yaxis()
        ax.margins(x=0.5)
    fig.supxlabel("Mistake rate   ·   Position counts in parentheses", fontsize=11)
    fig.savefig(out / "rates.png", dpi=160)
    plt.close(fig)
    pd.concat(groups).to_csv(out / "rates.csv", index=False)


def write_report(out, train, test, predictions, metrics, config, *, final):
    report = config["report"]
    evaluation = "November final test" if final else "October validation"
    caption = f"{evaluation}, {test.game_id.nunique():,} games"
    metrics.to_csv(out / "metrics.csv", index=False)
    bins = reliability(test.mistake, predictions, report["calibration_step"])
    bins.to_csv(out / "calibration.csv", index=False)
    plot_calibration(bins, out, caption)
    plot_rates(test, config, out, caption)

    lines = [f"# {caption}", ""]
    for month, frame in [("October training", train), (evaluation, test)]:
        lines.append(f"- {month} had {len(frame):,} positions from {frame.game_id.nunique():,} games, "
                     f"{frame.mistake.mean():.2%} mistakes and {frame.blunder.mean():.2%} blunders.")
    lines += ["", f"95% intervals use {report['resamples']:,} whole-game bootstrap draws.", "",
              "| Model | Brier | Log loss | ROC AUC | Average precision |",
              "|---|---|---|---|---|"]
    for key, name in [*NAMES.items(), ("D - C+", "Paired difference")]:
        fmt = ".4f" if key in NAMES else "+.5f"
        cells = [f"{r.estimate:{fmt}} [{r.lower:{fmt}}, {r.upper:{fmt}}]"
                 for r in metrics[metrics.model == key].itertuples()]
        lines.append(f"| {key} · {name} | " + " | ".join(cells) + " |")
    lines += ["", "D minus C+ is computed within each draw. Negative differences favor D for "
              "Brier and log loss. Positive differences favor D for ROC AUC and average precision.",
              "", "![Calibration](calibration.png)", ""]
    for row in bins[np.isclose(bins.center, 0.30)].itertuples():
        lines.append(f"- For the {row.n:,} forecasts near 30% from model {row.model}, "
                     f"the mean prediction was {row.predicted:.1%} and the observed rate was {row.observed:.1%}.")
    lines += ["", "![Rates by rating and time left](rates.png)", "", f"## Random {evaluation} positions", "",
              "Each link opens just before the move. Loss is in percentage points. "
              "Every blunder also counts as a mistake.", "",
              "All clocks are in seconds. The initial and opponent clocks are saved for review only.", "",
              "| Position | Rating | Initial | Mover | Opponent | Win chance | Loss | Label |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    sample = test.sample(n=report["examples"], random_state=config["seed"])
    # Arrow reads lists back as arrays. Use identical UCI text on fresh and cached runs.
    sample.assign(last_8_moves=sample.last_8_moves.map(" ".join)).to_csv(out / "examples.csv", index=False)
    for r in sample.itertuples():
        side = "White" if r.ply % 2 else "Black"
        label = "Blunder" if r.blunder else "Mistake" if r.mistake else "Neither"
        link = f"https://lichess.org/game/{r.game_id}#{r.ply - 1}"
        opponent = "—" if pd.isna(r.opponent_time_left) else f"{r.opponent_time_left:g}"
        lines.append(f"| [{side} {r.move_number}]({link}) | {r.rating} | {r.initial_time} "
                     f"| {r.time_left:g} | {opponent} "
                     f"| {r.win_chance:.1f}% | {r.loss:+.2f} | {label} |")
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    print(summary)
