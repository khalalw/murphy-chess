"""Test whether the gain from adding mistake chance differs by mover rating."""

import numpy as np
import pandas as pd

from .metrics import METRICS, _game_weights, _intervals, _Scorer


def interaction(test, predictions, config) -> pd.DataFrame:
    """Report gains for each group and their paired low-minus-high contrast.

    ROC AUC is the primary endpoint. All gains favor G when positive, so loss
    metrics use F minus G. Each bootstrap draw resamples the full set of games
    once, including games contributing positions to both rating groups.
    """
    cut = config["report"]["low_rating_cut"]
    draws = config["report"]["resamples"]
    y = test.mistake.to_numpy()
    if not np.isin(y, [0, 1]).all() or test[["rating", "game_id"]].isna().any().any():
        raise ValueError("Every position needs a binary label, rating and game ID")
    y = y.astype(int)
    groups = {
        f"<{cut}": np.flatnonzero(test.rating < cut),
        f"≥{cut}": np.flatnonzero(test.rating >= cut),
    }
    gains = {group: np.full((draws + 1, len(METRICS)), np.nan) for group in groups}
    scorers = {
        group: [_Scorer(y[idx], np.asarray(predictions[m])[idx]) for m in ("F", "G")]
        for group, idx in groups.items() if idx.size
    }
    direction = np.array([-1 if name in ("brier", "log_loss") else 1 for name in METRICS])
    weights = _game_weights(test.game_id.to_numpy(), draws, config["seed"], None)
    for i, counts in enumerate(weights):
        for group, (f, g) in scorers.items():
            w = counts[groups[group]].astype(float)
            gains[group][i] = direction * np.subtract(g.score(w), f.score(w))

    # Subtract gains within each draw, before computing percentile endpoints.
    low, high = gains.values()
    gains["low - high"] = low - high
    metrics = ("roc_auc", "brier", "log_loss", "average_precision")
    order = [METRICS.index(name) for name in metrics]
    ordered = {group: values[:, order] for group, values in gains.items()}
    return _intervals(ordered, metrics, "metric").rename(columns={"model": "group"})
