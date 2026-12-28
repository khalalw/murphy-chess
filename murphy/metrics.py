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
        if not n:  # A whole-game draw may contain no positions in a small rating band.
            return (np.nan,) * len(METRICS)

        # Each negative gets credit for higher-scored positives and half of ties.
        auc = ap = np.nan
        if positives and negatives:
            auc = np.dot(neg, tp - pos / 2) / (positives * negatives)
        if positives:
            # Empty bins in a bootstrap draw have zero recall gain.
            precision = tp / np.maximum(tp + fp, 1)
            ap = np.dot(pos, precision) / positives
        return self.brier @ weights / n, self.log_loss @ weights / n, auc, ap


def _game_weights(ids, resamples, seed, all_game_ids):
    """Yield the original sample, then identical whole-game draws for every band."""
    if all_game_ids is None:
        games, row_game = np.unique(ids, return_inverse=True)
    else:
        # Use the full pool so a game represented in two rating bands receives
        # the same multiplicity in both, and in the overall evaluation.
        games = np.unique(all_game_ids)
        row_game = pd.Index(games).get_indexer(ids)
        if (row_game < 0).any():
            raise ValueError("Game missing from the bootstrap sample pool")
    yield np.ones(len(ids), dtype=int)
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        draw = rng.integers(len(games), size=len(games))
        yield np.bincount(draw, minlength=len(games))[row_game]


def _intervals(scores, measures, label):
    rows = []
    for model, values in scores.items():
        for k, metric in enumerate(measures):
            draws = values[1:, k]
            valid = draws[np.isfinite(draws)]
            lo, hi = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
            rows.append((model, metric, values[0, k], lo, hi))
    return pd.DataFrame(rows, columns=["model", label, "estimate", "lower", "upper"])


def evaluate(
    y: ArrayLike,
    predictions: Mapping[str, ArrayLike],
    game_ids: ArrayLike,
    *,
    resamples: int,
    seed: int,
    difference: tuple[str, str] | None = None,
    differences: Sequence[tuple[str, str]] = (),
    all_game_ids: ArrayLike | None = None,
) -> pd.DataFrame:
    """Score fixed predictions and return 95% percentile intervals.

    Each draw samples the original number of games with replacement. Each row
    receives its game's multiplicity, shared across models. ROC AUC requires
    both classes and AP requires positives. Undefined draws are omitted only
    for the affected metric. Each requested (a, b) reports a minus b,
    subtracting paired scores within each draw before taking quantiles. For a
    subset, supply all_game_ids to use the same draws as the overall scores.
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

    y = y.astype(int)
    scorers = {name: _Scorer(y, p) for name, p in predictions.items()}
    scores = {name: np.empty((resamples + 1, len(METRICS))) for name in scorers}
    for i, counts in enumerate(_game_weights(ids, resamples, seed, all_game_ids)):
        weights = counts.astype(float)
        for name, scorer in scorers.items():
            scores[name][i] = scorer.score(weights)

    for a, b in pairs:
        scores[f"{a} - {b}"] = scores[a] - scores[b]
    return _intervals(scores, METRICS, "metric")


def decile_intervals(y, predictions, game_ids, *, resamples, seed, differences=(), all_game_ids=None):
    """Recompute each model's two tails on the same whole-game draws as evaluate."""
    y = np.asarray(y)
    order = {name: np.argsort(p, kind="stable") for name, p in predictions.items()}
    rates = {name: np.full((resamples + 1, 2), np.nan) for name in predictions}
    for i, weights in enumerate(_game_weights(game_ids, resamples, seed, all_game_ids)):
        size = weights.sum()
        n = size // 10
        if not n:
            continue
        # Copies of each row stay consecutive in its original stable ranking.
        # Count only the copies inside each tail, even if the cutoff splits a row.
        for name, idx in order.items():
            w = weights[idx]
            end = np.cumsum(w)
            low = np.clip(n - (end - w), 0, w)
            high = np.clip(end - (size - n), 0, w)
            labels = y[idx]
            rates[name][i] = (labels @ low / n, labels @ high / n)

    for a, b in differences:
        rates[f"{a} - {b}"] = rates[a] - rates[b]
    return _intervals(rates, ("safest", "riskiest"), "group")
