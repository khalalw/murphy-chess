"""October validation or November final results, with pre-move audit links."""

from itertools import pairwise

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import METRICS, decile_intervals, evaluate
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
    "E": "D with clocks, ratings and SEE",
    "F": "E with Maia-3 5M",
    "G": "F with mistake chance",
    "G-lite": "G without clock inputs",
    "G-slim": "Seven inputs",
    "Murphy 1": "Seven inputs",
}
INK, BLUE, TEAL = "#172e43", "#285cbc", "#007567"
RISK_MODELS = ("D", "E", "F", "G", "G-lite", "G-slim", "Murphy 1")
G_PAIRS = (("G", "F"), ("G-lite", "G"), ("G-slim", "G-lite"))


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


def _decile_counts(y, p):
    """Count mistakes in two equally sized tails, breaking ties by input order."""
    n = len(y) // 10
    if n == 0:
        return 0, 0, 0
    order = np.argsort(p, kind="stable")
    return n, int(y[order[:n]].sum()), int(y[order[-n:]].sum())


def risk_rates(y, predictions, *, models=RISK_MODELS):
    """Equal-sized, disjoint tails of each model's held-out forecasts."""
    y = np.asarray(y)
    rows = []
    for model in models:
        if model not in predictions:
            continue
        n, low, high = _decile_counts(y, predictions[model])
        if n:
            for name, mistakes in [("safest", low), ("riskiest", high)]:
                rows.append((model, name, n, mistakes, mistakes / n))
    return pd.DataFrame(rows, columns=["model", "group", "n", "mistakes", "rate"])


def rating_risk(test, predictions, cuts):
    """Compute ROC AUC and rerank forecasts within each mover rating band."""
    bands = band(test.rating, cuts)
    rows = []
    for label, idx in test.groupby(bands, observed=True).indices.items():
        # Forecasts use positional indices, even when the holdout has gaps in its index.
        y = test.mistake.to_numpy()[idx]
        both_classes = np.unique(y).size == 2
        for model in RISK_MODELS:
            if model not in predictions:
                continue
            p = np.asarray(predictions[model])[idx]
            auc = roc_auc_score(y, p) if both_classes else np.nan
            n, low, high = _decile_counts(y, p)
            rows.append((label, model, len(y), auc, n, low, low / n if n else np.nan,
                         high, high / n if n else np.nan))
    return pd.DataFrame(rows, columns=["band", "model", "n", "roc_auc", "decile_n",
                                       "safest_mistakes", "safest_rate",
                                       "riskiest_mistakes", "riskiest_rate"])


def rating_tables(test, predictions, config, pairs):
    """Condition on the mover's rating, keeping the full set of games in every draw."""
    bands = band(test.rating, config["model"]["rating_cuts"])
    options = dict(resamples=config["report"]["resamples"], seed=config["seed"],
                   differences=pairs, all_game_ids=test.game_id.to_numpy())
    scores, calibration = [], []
    for label, idx in test.groupby(bands, observed=True).indices.items():
        y = test.mistake.to_numpy()[idx]
        ids = test.game_id.to_numpy()[idx]
        forecasts = {name: np.asarray(p)[idx] for name, p in predictions.items()}
        models = {name: forecasts[name] for name in RISK_MODELS if name in forecasts}
        metrics = evaluate(y, models, ids, **options)
        tails = decile_intervals(y, models, ids, **options).rename(columns={"group": "metric"})
        tails["metric"] += "_rate"
        scores.append(pd.concat([metrics, tails]).assign(band=label))
        bins = reliability(y, forecasts, config["report"]["calibration_step"])
        calibration.append(bins.assign(band=label))
    score_columns = ["band", "model", "metric", "estimate", "lower", "upper"]
    bin_columns = ["band", "center", "predicted", "observed", "n", "model"]
    return (pd.concat(scores, ignore_index=True)[score_columns],
            pd.concat(calibration, ignore_index=True)[bin_columns])


def _interval(r, *, rate=False, change=True):
    """Display scores in their original units and rates as percentages or point changes."""
    if pd.isna(r.estimate):
        return "—"
    fmt = ("+" if change else "") + (".2f" if rate else ".5f")
    factor = 100 if rate else 1
    estimate = format(factor * r.estimate, fmt)
    if pd.isna(r.lower):
        return estimate
    return f"{estimate} [{factor * r.lower:{fmt}}, {factor * r.upper:{fmt}}]"


def _paired_report(out, test, predictions, config):
    """Show global decile intervals and compare model changes within each band."""
    pairs = [(a, b) for a, b in G_PAIRS if a in predictions and b in predictions]
    if not pairs:
        return []
    models = {name: predictions[name] for name in RISK_MODELS if name in predictions}
    tails = decile_intervals(test.mistake, models, test.game_id, resamples=config["report"]["resamples"],
                             seed=config["seed"], differences=pairs)
    tails.to_csv(out / "decile_intervals.csv", index=False)
    scores, calibration = rating_tables(test, predictions, config, pairs)
    scores.to_csv(out / "rating_metrics.csv", index=False)
    calibration.to_csv(out / "rating_calibration.csv", index=False)

    lines = ["", "## Decile rates and paired differences", "",
             "Rates are percentages. Differences are in percentage points. "
             "Brackets show 95% intervals. Each draw ranks positions again within each model.",
             "", "| Model or difference | Safest 10% | Riskiest 10% |", "|---|---:|---:|"]
    for name, group in tails.groupby("model", sort=False):
        cells = [_interval(r, rate=True, change=name not in models) for r in group.itertuples()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences within each mover rating band", "",
              "All bands use the same whole-game draws as the overall comparison. "
              "The rankings and 10% cutoffs are specific to each band and draw. "
              "Decile differences are in percentage points. "
              "See [scores](rating_metrics.csv) and [calibration](rating_calibration.csv) for each model."]
    for a, b in pairs:
        name = f"{a} - {b}"
        differences = scores[scores.model == name]
        lines += ["", f"### {name}"]
        for metrics, header in [(METRICS, "Brier | Log loss | ROC AUC | Average precision"),
                                (("safest_rate", "riskiest_rate"), "Safest 10% | Riskiest 10%")]:
            lines.extend(["", f"| Rating | {header} |", "|---|" + "---:|" * len(metrics)])
            for label, group in differences.groupby("band", sort=False):
                values = group.set_index("metric")
                cells = [_interval(values.loc[m], rate=m.endswith("_rate")) for m in metrics]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if "G-lite" in predictions:
        from .range_calibration import write_calibration

        names = tuple(k for k in ("G", "G-lite", "G-slim") if k in predictions)
        lines.extend(["", write_calibration(out, test, predictions, config, models=names)])
    if "G-slim" in predictions:
        from .calibration_error import calibration_errors

        errors = calibration_errors(test, predictions, config)
        errors.to_csv(out / "calibration_error.csv", index=False)
        lines += ["", "## G-slim calibration compared with G-lite", "",
                  "Expected calibration error (ECE) weights each bin’s absolute error by its count. "
                  "The last column measures the absolute gap below 5% for each model’s own forecasts. "
                  "Values are percentage points with 95% intervals from the same whole-game draws.",
                  "", "| Cohort | Model or difference | ECE | Below 5% error |", "|---|---|---:|---:|"]
        for (cohort, name), group in errors.groupby(["cohort", "model"], sort=False):
            cells = [_interval(r, rate=True, change=name not in predictions) for r in group.itertuples()]
            lines.append(f"| {cohort} | {name} | " + " | ".join(cells) + " |")
    return lines


def time_share_rates(test, cuts):
    """Increments may push the clock above 100%. Zero base time has no ratio."""
    base = test.initial_time.where(test.initial_time > 0)
    share = test.time_left / base
    labels = [f"<{cuts[0]:.0%}", *(f"[{a:.0%}, {b:.0%})" for a, b in pairwise(cuts)),
              f"≥{cuts[-1]:.0%}"]
    bands = pd.cut(share, [-np.inf, *cuts, np.inf], labels=labels, right=False)
    bands = bands.cat.add_categories("Undefined").fillna("Undefined")
    rates = test.groupby(bands, observed=True).mistake.agg(n="size", mistakes="sum", rate="mean")
    return rates.rename_axis("band").reset_index()


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=6)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)


def plot_calibration(table, out, caption):
    models = table.model.unique()
    rows = 3 if len(models) == 8 else 2  # Eight forecasts plus the 30% table fit three by three.
    columns = (len(models) + rows) // rows
    size = (8.5, 6.0) if len(models) == 1 else (4.4 * columns, 4 * rows)
    ratios = [5, 1] if len(models) == 1 else None
    fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", height_ratios=ratios,
                             sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"Forecasts and observed mistakes   ·   {caption}", color=INK, weight="bold")
    upper = min(1, max(0.4, np.ceil(table[["predicted", "observed"]].max().max() * 5) / 5))
    for ax, model in zip(axes.flat, models):
        bins = table[table.model == model]
        style(ax)
        ax.set_title(f"{model}    {NAMES[model]}", loc="left", color=INK, weight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(xlim=(-0.02, upper + 0.02), ylim=(-0.02, upper + 0.02))
        ax.grid(color="#e6ecf4")
        ax.plot([0, upper], [0, upper], "--", color="#8f9ead", lw=1.2)
        ax.scatter(bins.predicted, bins.observed, s=17 + 4 * np.sqrt(bins.n),
                   color=BLUE, alpha=0.8, edgecolors="white", linewidths=0.7, zorder=3)
    for ax in axes.flat[len(models):]:
        ax.set_axis_off()
    detail = axes.flat[len(models)]
    detail.set_title("Forecasts near 30% (27.5% to <32.5%)", loc="left", color=INK, weight="bold")
    close = table[np.isclose(table.center, 0.30)]
    entries = [("Model", "Predicted", "Observed", "Count")]
    entries.extend((r.model, f"{r.predicted:.1%}", f"{r.observed:.1%}", f"{r.n:,}")
                   for r in close.itertuples())
    spacing = 0.88 / len(entries)
    for i, row in enumerate(entries):
        for j, cell in enumerate(row):
            detail.text([0, 0.45, 0.76, 0.99][j], 0.9 - i * spacing, cell,
                        transform=detail.transAxes, ha="right" if j else "left",
                        color=TEAL if i and j == 2 else INK, weight="bold" if not i else "normal")
    fig.supxlabel("Mean predicted probability   ·   Larger dots represent more positions", fontsize=11)
    fig.supylabel("Observed mistake rate", fontsize=11)
    fig.savefig(out / "calibration.png", dpi=160)
    plt.close(fig)


def plot_rates(test, config, shares, out, caption):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained", sharex=True)
    fig.suptitle(f"Observed mistake rates   ·   {caption}", color=INK, weight="bold")
    groups = []
    for feature, cuts in [("rating", "rating_cuts"), ("time_left", "time_cuts")]:
        bands = band(test[feature], config["model"][cuts])
        rates = test.groupby(bands, observed=True).mistake.agg(["mean", "size"])
        groups.append(rates.rename_axis("band").reset_index().assign(feature=feature))
    panels = [*groups, shares.rename(columns={"rate": "mean", "n": "size"})]
    for ax, rates, label in zip(axes, panels, ["Mover rating", "Seconds remaining", "Share of initial time left"]):
        style(ax)
        ax.set_title(label, color=INK, loc="left", weight="bold")
        ax.grid(axis="x", color="#e6ecf4")
        bars = ax.barh(rates.band.astype(str), rates["mean"], height=0.55, color=TEAL)
        ax.bar_label(bars, labels=[f"{p:.1%}  ({n:,})" for p, n in zip(rates["mean"], rates["size"])],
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
    risks = risk_rates(test.mistake, predictions)
    risks.to_csv(out / "risk.csv", index=False)
    shares = time_share_rates(test, report["time_share_cuts"])
    shares.to_csv(out / "time_share.csv", index=False)
    bins = reliability(test.mistake, predictions, report["calibration_step"])
    bins.to_csv(out / "calibration.csv", index=False)
    plot_calibration(bins, out, caption)
    plot_rates(test, config, shares, out, caption)

    lines = [f"# {caption}", ""]
    for month, frame in [("October training", train), (evaluation, test)]:
        if frame is None:
            continue
        lines.append(f"- {month} had {len(frame):,} positions from {frame.game_id.nunique():,} games, "
                     f"{frame.mistake.mean():.2%} mistakes and {frame.blunder.mean():.2%} blunders.")
    lines += ["", f"95% intervals use {report['resamples']:,} whole-game bootstrap draws.", "",
              "| Model | Brier | Log loss | ROC AUC | Average precision |",
              "|---|---|---|---|---|"]
    for key in metrics.model.unique():
        name = NAMES.get(key, "Paired difference")
        fmt = ".4f" if key in NAMES else "+.5f"
        cells = [f"{r.estimate:{fmt}} [{r.lower:{fmt}}, {r.upper:{fmt}}]"
                 for r in metrics[metrics.model == key].itertuples()]
        lines.append(f"| {key} · {name} | " + " | ".join(cells) + " |")
    if len(predictions) > 1:
        lines += ["", "Paired differences subtract the second model from the first within each draw. "
                  "Negative differences favor the first model for Brier and log loss. "
                  "Positive differences favor it for ROC AUC and average precision."]
    lines += ["", "![Calibration](calibration.png)", ""]
    for row in bins[np.isclose(bins.center, 0.30)].itertuples():
        lines.append(f"- For the {row.n:,} forecasts near 30% (27.5% to <32.5%) from model {row.model}, "
                     f"the mean prediction was {row.predicted:.1%} and the observed rate was {row.observed:.1%}.")
    if not risks.empty:
        lines += ["", "## Mistake rates at the extremes", "",
                  "Within each model, the safest and riskiest 10% each contain one tenth of "
                  "the held-out positions rounded down. Ties follow the original row order.", "",
                  "| Model | Group | Positions | Mistakes | Observed rate |",
                  "|---|---|---:|---:|---:|"]
        for r in risks.itertuples():
            lines.append(f"| {r.model} | {r.group} | {r.n:,} | {r.mistakes:,} | {r.rate:.2%} |")
    if any(model in predictions for model in RISK_MODELS):
        by_rating = rating_risk(test, predictions, config["model"]["rating_cuts"])
        by_rating.to_csv(out / "rating_risk.csv", index=False)
        lines += ["", "## Risk within each mover rating band", "",
                  "ROC AUC uses every position in the band. Each model ranks the positions "
                  "again within that band. The two observed mistake rates use equal-sized "
                  "groups rounded down as above. A dash marks an undefined statistic.", "",
                  "| Rating | Model | Positions | ROC AUC | Positions per group | Safest 10% | Riskiest 10% |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in by_rating.itertuples():
            auc = f"{r.roc_auc:.4f}" if pd.notna(r.roc_auc) else "—"
            low = f"{r.safest_rate:.2%}" if r.decile_n else "—"
            high = f"{r.riskiest_rate:.2%}" if r.decile_n else "—"
            lines.append(f"| {r.band} | {r.model} | {r.n:,} | {auc} | "
                         f"{r.decile_n:,} | {low} | {high} |")
        lines.extend(_paired_report(out, test, predictions, config))
    lines += ["", "## Mistake rates by share of initial time left", "",
              "Divide the mover's previous clock reading by the starting time. "
              "Increments can raise this above 100%. A zero starting time gives an undefined share. "
              "Intervals include the lower bound and exclude the upper bound.", "",
              "| Share | Positions | Mistakes | Observed rate |", "|---|---:|---:|---:|"]
    for r in shares.itertuples():
        lines.append(f"| {r.band} | {r.n:,} | {r.mistakes:,} | {r.rate:.2%} |")
    lines += ["", "![Rates by rating, time left and share of initial time](rates.png)",
              "", f"## Random {evaluation} positions", "",
              "Each link opens just before the move. Loss is in percentage points. "
              "Every blunder also counts as a mistake.", "",
              "All clocks are in seconds.", "",
              "| Position | Rating | Initial | Mover | Opponent | Win chance | Loss | Label |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    audit = ["game_id", "ply", "fen", "history_fen", "last_8_moves", "rating", "opponent_rating",
             "time_left", "initial_time", "opponent_time_left", "increment", "move_number",
             "win_chance", "legal_moves", "material", "in_check", "loss", "mistake", "blunder"]
    sample = test[test.columns.intersection(audit)].sample(n=report["examples"], random_state=config["seed"])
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
