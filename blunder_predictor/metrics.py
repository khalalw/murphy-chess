"""Position-level test scores with uncertainty estimated by resampling games."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


METRICS = ("brier", "log_loss", "roc_auc", "average_precision")


class _Scorer:
    """Compute the losses and rank equal probabilities together once per model."""

    def __init__(self, y: np.ndarray, probabilities: ArrayLike):
        p = np.asarray(probabilities, dtype=np.float64)
        if p.shape != y.shape or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Expected one probability in [0, 1] per position")

        self.brier = (y - p) ** 2
        eps = np.finfo(p.dtype).eps
        clipped = np.clip(p, eps, 1 - eps)
        self.log_loss = -np.where(y, np.log(clipped), np.log1p(-clipped))

        # Bin predictions in descending order, splitting each tie by true label.
        thresholds, rank = np.unique(-p, return_inverse=True)
        self.bin = 2 * rank + y
        self.n_bins = 2 * len(thresholds)

    def score(self, weights: np.ndarray) -> tuple[float, float, float, float]:
        counts = np.bincount(self.bin, weights=weights, minlength=self.n_bins)
        neg, pos = counts.reshape(-1, 2).T
        tp, fp = pos.cumsum(), neg.cumsum()
        positives, negatives = tp[-1], fp[-1]
        n = positives + negatives

        # Each negative gets credit for higher-scored positives and half of ties.
        auc = ap = np.nan
        if positives and negatives:
            auc = np.dot(neg, tp - pos / 2) / (positives * negatives)
        if positives:
            # Empty bins in a bootstrap draw have zero recall gain.
            precision = tp / np.maximum(tp + fp, 1)
            ap = np.dot(pos, precision) / positives
        return self.brier @ weights / n, self.log_loss @ weights / n, auc, ap


def evaluate(
    y: ArrayLike,
    predictions: Mapping[str, ArrayLike],
    game_ids: ArrayLike,
    *,
    resamples: int,
    seed: int,
    difference: tuple[str, str] | None = None,
    differences: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Score fixed predictions and return 95% percentile intervals.

    Each draw samples the original number of games with replacement. Each row
    receives its game's multiplicity, shared across models. ROC AUC requires
    both classes and AP requires positives. Undefined draws are omitted only
    for the affected metric. Each requested (a, b) reports a minus b,
    subtracting paired scores within each draw before taking quantiles.
    """
    y = np.asarray(y)
    ids = np.asarray(game_ids)
    if y.ndim != 1 or not y.size or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected a non-empty vector of binary labels")
    if ids.shape != y.shape or pd.isna(ids).any():
        raise ValueError("Expected one game ID per position")
    if resamples < 1 or not predictions:
        raise ValueError("At least one resample and one model are required")
    pairs = ([difference] if difference is not None else []) + list(differences)
    if any(a not in predictions or b not in predictions for a, b in pairs):
        raise ValueError("Both models in the difference must have predictions")

    games, row_game = np.unique(ids, return_inverse=True)
    y = y.astype(int)
    scorers = {name: _Scorer(y, p) for name, p in predictions.items()}
    rng = np.random.default_rng(seed)
    scores = {name: np.empty((resamples + 1, len(METRICS))) for name in scorers}
    weights = np.ones(len(y))
    for i in range(resamples + 1):
        if i:
            draw = rng.integers(len(games), size=len(games))
            multiplicity = np.bincount(draw, minlength=len(games))
            weights = multiplicity[row_game].astype(float)
        for name, scorer in scorers.items():
            scores[name][i] = scorer.score(weights)

    for a, b in pairs:
        scores[f"{a} - {b}"] = scores[a] - scores[b]

    rows = []
    for model, values in scores.items():
        for k, metric in enumerate(METRICS):
            draws = values[1:, k]
            valid = draws[np.isfinite(draws)]
            lo, hi = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
            rows.append((model, metric, values[0, k], lo, hi))
    return pd.DataFrame(rows, columns=["model", "metric", "estimate", "lower", "upper"])
