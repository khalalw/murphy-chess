"""Paired whole-game intervals for two models calibration errors."""

import numpy as np
import pandas as pd

from .metrics import _game_weights, _intervals


def calibration_errors(test, predictions, config, *, models=("G-lite", "G-slim")) -> pd.DataFrame:
    """Compute ECE in 20 equal-width bins and absolute error below 5%.

    Bin edges belong to the higher bin, with 1.0 included in the last bin.
    Each model defines its own below-5% subset. Empty subsets have undefined
    error and contribute no observation to that draw's paired comparison.
    """
    cut = config["report"]["low_rating_cut"]
    draws = config["report"]["resamples"]
    y = test.mistake.to_numpy()
    if not np.isin(y, [0, 1]).all() or test[["rating", "game_id"]].isna().any().any():
        raise ValueError("Every position needs a binary label, rating and game ID")
    previous, current = models
    # Dividing integer boundaries avoids drifting past decimal ties like 0.15.
    edges = np.arange(1, 20) / 20
    cohorts = {"overall": slice(None), f"under_{cut}": np.flatnonzero(test.rating < cut)}
    inputs = {group: {} for group in cohorts}
    for model in models:
        p = np.asarray(predictions[model], dtype=float)
        if p.shape != y.shape or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Expected one probability in [0, 1] per position")
        bins = np.searchsorted(edges, p, side="right")
        residuals = y - p
        for group, idx in cohorts.items():
            inputs[group][model] = bins[idx], residuals[idx], np.flatnonzero(bins[idx] == 0)

    scores = {group: {m: np.full((draws + 1, 2), np.nan) for m in models} for group in cohorts}
    weights = _game_weights(test.game_id.to_numpy(), draws, config["seed"], None)
    for i, counts in enumerate(weights):
        for group, idx in cohorts.items():
            w = counts[idx]
            n = w.sum()
            if not n:
                continue
            for model, (bins, residuals, below) in inputs[group].items():
                # Each absolute bin sum equals its size times its absolute mean error.
                sums = np.bincount(bins, weights=w * residuals, minlength=20)
                scores[group][model][i, 0] = np.abs(sums).sum() / n
                n_below = w[below].sum()
                if n_below:
                    scores[group][model][i, 1] = abs(sums[0]) / n_below

    results = []
    for group, values in scores.items():
        values[f"{current} - {previous}"] = values[current] - values[previous]
        table = _intervals(values, ("ece", "below_5_error"), "metric")
        table.insert(0, "cohort", group)
        results.append(table)
    return pd.concat(results, ignore_index=True)
