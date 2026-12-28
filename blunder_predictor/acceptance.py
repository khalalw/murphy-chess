"""Predeclared acceptance checks on a single set of fixed mistake probabilities."""

import numpy as np
import pandas as pd

from .metrics import _Scorer, _game_weights


def _calibration_error(residuals, weights, groups):
    """Position-weighted absolute gaps. One group gives the unbinned forecast gap."""
    count = 0
    total = 0.0
    for idx in groups:
        count += weights[idx].sum()
        # Sum of residuals = bin size × (mean forecast − observed rate).
        total += abs(residuals[idx].sum())
    return total / count if count else np.nan


def evaluate_checks(test, probabilities, config):
    """Return five point decisions and 95% whole-game percentile intervals.

    The point estimate alone determines acceptance. An undefined check fails.
    Each draw uses the full evaluation pool before applying the rating and forecast masks.
    """
    report, limits = config["report"], config["acceptance"]
    step, cut, draws = report["calibration_step"], report["low_rating_cut"], report["resamples"]
    if not 0 < step <= 1 or not np.isclose(step * round(1 / step), 1):
        raise ValueError("The calibration step must divide the unit interval evenly")
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    p = np.asarray(probabilities, dtype=float)
    y = test.mistake.to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Expected binary mistake labels")
    if test.game_id.isna().any() or test.rating.isna().any():
        raise ValueError("Expected a game ID and rating for each position")
    y = y.astype(int)
    scorer = _Scorer(y, p)

    # Internal edges only, matching range_calibration. A forecast of 1 stays in the last bin.
    bins = round(1 / step)
    bucket = np.searchsorted(np.arange(1, bins) / bins, p, side="right")
    overall = np.arange(len(y))
    low = np.flatnonzero(test.rating.to_numpy() < cut)
    in_band = (p >= limits["forecast_min"]) & (p < limits["forecast_max"])
    cohort = f"under_{cut}"
    checks = [
        ("roc_auc", "overall", overall, limits["auc_min"]),
        ("ece", "overall", overall, limits["ece_overall_max"]),
        ("ece", cohort, low, limits["ece_under_1200_max"]),
        ("calibration_30_40", "overall", overall[in_band], limits["gap_max"]),
        ("calibration_30_40", cohort, low[in_band[low]], limits["gap_max"]),
    ]
    # Group membership depends only on precomputed forecasts and ratings, so reuse it across draws.
    groups = []
    for criterion, _, idx, _ in checks[1:]:
        if criterion == "ece":
            indices = bucket[idx]
            groups.append([idx[indices == b] for b in range(bins)])
        else:
            groups.append([idx])
    scores = np.full((draws + 1, len(checks)), np.nan)
    if len(y):
        errors = p - y
        weights = _game_weights(test.game_id.to_numpy(), draws, config["seed"], all_game_ids=None)
        for i, w in enumerate(weights):
            scores[i, 0] = scorer.score(w.astype(float))[2]
            residuals = errors * w
            for j, bins_in_check in enumerate(groups, start=1):
                scores[i, j] = _calibration_error(residuals, w, bins_in_check)

    rows = []
    for (criterion, name, idx, limit), values in zip(checks, scores.T, strict=True):
        estimate = values[0]
        valid = values[1:][np.isfinite(values[1:])]
        lower, upper = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
        predicted = observed = np.nan
        if criterion == "calibration_30_40" and len(idx):
            predicted, observed = p[idx].mean(), y[idx].mean()
        # Only absorb floating-point noise at an inclusive threshold, never presentation rounding.
        margin = estimate - limit if criterion == "roc_auc" else limit - estimate
        passed = bool(np.isfinite(estimate) and margin >= -1e-15)
        rows.append(dict(criterion=criterion, cohort=name, n=len(idx), predicted=predicted,
                         observed=observed, estimate=estimate, limit=limit, passed=passed,
                         lower=lower, upper=upper))
    return pd.DataFrame(rows)
