"""Acceptance checks on synthetic, interleaved games only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from blunder_predictor.acceptance import evaluate_checks


@pytest.fixture
def settings():
    return {
        "seed": 42,
        "report": dict(resamples=60, calibration_step=0.05, low_rating_cut=1200),
        "acceptance": dict(auc_min=0.82, ece_overall_max=0.01, ece_under_1200_max=0.02,
                           forecast_min=0.30, forecast_max=0.40, gap_max=0.03),
    }


def frame(y, rating=1100):
    return pd.DataFrame({"mistake": y, "rating": rating, "game_id": np.arange(len(y))},
                        index=11 + np.arange(len(y)) * 9)


def test_exact_rating_and_forecast_cutoffs_and_result_schema(settings):
    test = frame([1, 0, 1, 0, 1, 1], [1199, 1200, 1100, 900, 1300, 1250])
    p = pd.Series([0.30, 0.35, 0.40, np.nextafter(0.40, 0), np.nextafter(0.30, 0), 0.9])
    checks = evaluate_checks(test, p, settings)
    assert checks.columns.tolist() == [
        "criterion", "cohort", "n", "predicted", "observed", "estimate", "limit", "passed", "lower", "upper"
    ]
    assert list(zip(checks.criterion, checks.cohort)) == [
        ("roc_auc", "overall"), ("ece", "overall"), ("ece", "under_1200"),
        ("calibration_30_40", "overall"), ("calibration_30_40", "under_1200"),
    ]
    assert checks.n.tolist() == [6, 6, 3, 3, 2]
    assert checks.limit.tolist() == [0.82, 0.01, 0.02, 0.03, 0.03]
    assert checks.loc[:2, ["predicted", "observed"]].isna().all().all()
    np.testing.assert_allclose(checks.predicted.iloc[3:], [0.35, 0.35])
    np.testing.assert_allclose(checks.observed.iloc[3:], [1 / 3, 1 / 2])
    np.testing.assert_allclose(checks.estimate.iloc[3:], [0.35 - 1 / 3, 0.5 - 0.35])
    assert checks.passed.iloc[3:].tolist() == [True, False]


def test_ece_uses_twenty_bins_and_weights_by_positions_including_one(settings):
    # Put one miss and one hit either side of every internal edge. Within-bin
    # cancellation differs from taking the absolute error for each position.
    edges = np.arange(1, 20) / 20
    p = np.r_[0, np.nextafter(edges, 0), edges, 1, 1]
    y = np.r_[0, np.ones(19), np.zeros(19), 1, 0]
    result = evaluate_checks(frame(y), p, settings)
    expected = sum(abs((p[mask] - y[mask]).sum()) for mask in _masks(p)) / len(p)
    np.testing.assert_allclose(result.estimate.iloc[1:3], expected)


def _masks(p):
    for i in range(20):
        yield (p >= i / 20) & ((p < (i + 1) / 20) if i < 19 else (p <= 1))


def test_use_unrounded_estimates_for_inclusive_limits(settings):
    # The single positive outranks 41 of 50 negatives.
    test = frame([1] + [0] * 50)
    auc = evaluate_checks(test, [0.5] + [0.1] * 41 + [0.9] * 9, settings).iloc[0]
    assert auc.estimate == 0.82 and auc.passed
    assert auc.lower < auc.limit  # The interval is descriptive, not a decision rule.
    settings["acceptance"]["auc_min"] += 1e-9
    assert not evaluate_checks(test, [0.5] + [0.1] * 41 + [0.9] * 9, settings).passed.iloc[0]

    test = frame([0, 0], [1199, 1200])
    checks = evaluate_checks(test, [0.02, 0], settings)
    assert checks.passed.iloc[1:3].all()
    assert not evaluate_checks(test, [0.02000001, 0], settings).passed.iloc[1:3].any()

    test = frame([1] * 3 + [0] * 7)
    for p, expected in [(0.33, True), (0.33000001, False)]:
        gaps = evaluate_checks(test, [p] * 10, settings).iloc[3:]
        assert gaps.passed.tolist() == [expected, expected]


def test_undefined_estimates_fail_instead_of_becoming_zero(settings):
    checks = evaluate_checks(frame([0, 0], 1200), [0.1, 0.2], settings)
    missing = checks.iloc[[0, 2, 3, 4]]
    assert missing.n.tolist() == [2, 0, 0, 0]
    assert not missing.passed.any()
    assert missing[["estimate", "lower", "upper"]].isna().all().all()
    empty = evaluate_checks(frame([]), [], settings)
    assert len(empty) == 5 and (empty.n == 0).all()
    assert not empty.passed.any()


def _reference(y, p, rating):
    """Straightforward recalculation after physically repeating the sampled rows."""
    overall = np.ones(len(y), dtype=bool)
    low = rating < 1200
    values = [roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan]
    for group in [overall, low]:
        total = 0
        for mask in _masks(p):
            rows = mask & group
            if rows.any():
                total += rows.sum() * abs(p[rows].mean() - y[rows].mean())
        values.append(total / group.sum() if group.any() else np.nan)
    for group in [overall, low]:
        mask = group & (p >= 0.30) & (p < 0.40)
        values.append(abs(p[mask].mean() - y[mask].mean()) if mask.any() else np.nan)
    return values


def test_percentiles_match_explicit_whole_game_resampling_across_all_checks(settings):
    # Unequal games cross the rating boundary. Only game b contributes low-rated
    # forecasts in the target range, and draws missing b have an undefined gap.
    ids = np.array(list("abccacbdddbca"))
    ratings = np.array([1250, 1100, 1400, 1200, 900, 1350, 1199, 1300, 900, 900, 1250, 1200, 1400])
    p = np.array([0.32, 0.39, 0.13, 0.19, 0.95, 0.34, 0.30, 0.22, 0.01, 0.01, 0.32, 0.41, 0.99])
    y = np.array([1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0])
    checks = evaluate_checks(frame(y, ratings).assign(game_id=ids), p, settings)
    rng = np.random.default_rng(settings["seed"])
    games = np.unique(ids)
    estimates = []
    for _ in range(settings["report"]["resamples"]):
        draw = rng.choice(games, size=len(games), replace=True)
        rows = np.concatenate([np.flatnonzero(ids == g) for g in draw])
        estimates.append(_reference(y[rows], p[rows], ratings[rows]))
    assert np.isnan(np.asarray(estimates)[:, -1]).any()
    np.testing.assert_allclose(checks.estimate, _reference(y, p, ratings), atol=1e-15)
    np.testing.assert_allclose([checks.lower, checks.upper],
                               np.nanquantile(estimates, [0.025, 0.975], axis=0), atol=1e-15)


@pytest.mark.parametrize("probabilities", [[np.nan], [1.1], [-0.01], [0.1, 0.4]])
def test_invalid_forecasts_rejected(settings, probabilities):
    with pytest.raises(ValueError, match="probability"):
        evaluate_checks(frame([1]), probabilities, settings)
