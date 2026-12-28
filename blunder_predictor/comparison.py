"""Compare the raw Maia/Stockfish probability with two boosters on one October sample."""

from pathlib import Path

import pandas as pd

from .metrics import decile_intervals as _decile_intervals, evaluate
from .models import F_FEATURES, boosted


PAIRS = [("F", "Chance"), ("F + chance", "F"), ("F + chance", "Chance")]


def predict(train, validation, config):
    """Keep the validation labels and all post-move information out of the features."""
    if train.game_id.isna().any() or validation.game_id.isna().any():
        raise ValueError("Each position needs a game ID")
    if train.game_id.isin(validation.game_id).any():
        raise ValueError("Training and validation games overlap")
    for frame in (train, validation):
        if not frame.mistake_chance.between(0, 1).fillna(False).all():
            raise ValueError("Mistake chance must be a probability")
    return {
        "Chance": validation.mistake_chance.to_numpy(),
        "F": boosted(train, validation, F_FEATURES, config),
        "F + chance": boosted(train, validation, [*F_FEATURES, "mistake_chance"], config),
    }


def decile_intervals(y, predictions, game_ids, *, resamples, seed):
    """Apply the three sample comparisons to the shared decile bootstrap."""
    return _decile_intervals(y, predictions, game_ids, resamples=resamples, seed=seed,
                             differences=PAIRS)


def run(train: pd.DataFrame, validation: pd.DataFrame, config: dict, out: Path):
    """Refit F with and without mistake chance and score both against the raw estimate."""
    from .report import risk_rates

    forecasts = predict(train, validation, config)
    draws = config["report"]["resamples"]
    metrics = evaluate(validation.mistake, forecasts, validation.game_id,
                       resamples=draws, seed=config["seed"], differences=PAIRS)
    risk = risk_rates(validation.mistake, forecasts, models=forecasts)
    intervals = decile_intervals(validation.mistake, forecasts, validation.game_id,
                                 resamples=draws, seed=config["seed"])
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    risk.to_csv(out / "risk.csv", index=False)
    intervals.to_csv(out / "decile_intervals.csv", index=False)

    lines = ["# Maia and Stockfish on the October sample", ""]
    for name, frame in [("Training", train), ("Validation", validation)]:
        lines.append(f"- {name} had {len(frame):,} positions from {frame.game_id.nunique():,} games "
                     f"with mistakes on {frame.mistake.mean():.2%} of positions.")
    lines += [
        "",
        "Chance sums Maia’s probabilities for the selected moves that Stockfish marks as mistakes "
        "and divides by the total probability of the selected moves. It has no fitted calibration. "
        "Both boosters were trained from scratch on the same sample. "
        "All three use the original October mistake labels for evaluation.",
        "",
        f"95% intervals use {draws:,} whole-game bootstrap draws of validation games. "
        "Each paired difference subtracts the second score from the first within each draw. "
        "Negative changes improve Brier and log loss. Positive changes improve ROC AUC and average precision.",
        "",
        "| Model or difference | Brier | Log loss | ROC AUC | Average precision |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in metrics.groupby("model", sort=False):
        fmt = ".4f" if name in forecasts else "+.5f"
        cells = [f"{r.estimate:{fmt}} [{r.lower:{fmt}}, {r.upper:{fmt}}]" for r in group.itertuples()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Observed mistakes in the safest and riskiest 10%",
        "",
        "Each model ranks the same validation positions. Ties follow sample order.",
        "",
        "| Model | Group | Positions | Mistakes | Observed rate |",
        "|---|---|---:|---:|---:|",
    ]
    for r in risk.itertuples():
        lines.append(f"| {r.model} | {r.group} | {r.n:,} | {r.mistakes:,} | {r.rate:.2%} |")
    lines += [
        "",
        "Each bootstrap draw reranks the sampled positions for each model, rounding the size of "
        "each 10% group down. Rates are percentages and paired differences are percentage points. "
        "Brackets show 95% intervals.",
        "",
        "| Model or difference | Safest 10% | Riskiest 10% |",
        "|---|---:|---:|",
    ]
    for name, group in intervals.groupby("model", sort=False):
        fmt = ".2f" if name in forecasts else "+.2f"
        cells = [f"{100*r.estimate:{fmt}} [{100*r.lower:{fmt}}, {100*r.upper:{fmt}}]"
                 for r in group.itertuples()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    print(summary)
    return metrics, risk
