"""Check the calibration bootstrap against explicit copies of sampled games."""

import numpy as np
import pandas as pd
import pytest

from blunder_predictor.calibration_error import calibration_errors


def _errors(y, p):
    # Direct weighted mean of per-bin errors, including 1 in the last bin.
    ece = 0.0
    for i in range(20):
        keep = (p >= i / 20) & ((p < (i + 1) / 20) | (i == 19))
        if keep.any():
            ece += keep.mean() * abs(y[keep].mean() - p[keep].mean())
    low = p < 0.05
    return np.array([ece, abs(y[low].mean() - p[low].mean()) if low.any() else np.nan])


def test_calibration_matches_explicit_resampling_at_bin_edges(config):
    config["report"].update(low_rating_cut=1200, resamples=50)
    # Interleaved, unequal games with players on both sides of the rating cutoff.
    ids = np.array(["b", "a", "c"] * 4 + ["b", "a", "a"])
    ratings = np.array([1199, 900, 1000, 1200, 1300, 1400] * 2 + [1199, 900, 1300])
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1])
    test = pd.DataFrame({"game_id": ids, "rating": ratings, "mistake": y},
                        index=np.arange(len(y)) * 7)
    lite = np.array([0, .02, .04, .05, .05, .15, .15, .16, .95, 1, .95, .03, .10, .05, .99])
    slim = np.array([.05, .03, .02, 0, .05, .16, .04, .15, .15, .95, 1, .02, .05, .10, .95])
    result = calibration_errors(test, {"G-lite": lite, "G-slim": slim}, config)

    def reference(idx):
        rows = []
        for pos in (idx, idx[ratings[idx] < 1200]):
            a, b = [_errors(y[pos], p[pos]) for p in (lite, slim)]
            rows.extend([a, b, b - a])
        return np.concatenate(rows)

    rng = np.random.default_rng(config["seed"])
    draws = []
    for _ in range(config["report"]["resamples"]):
        games = rng.choice(np.unique(ids), size=3, replace=True)
        draws.append(reference(np.concatenate([np.flatnonzero(ids == game) for game in games])))
    assert list(result) == ["cohort", "model", "metric", "estimate", "lower", "upper"]
    assert result.cohort.tolist() == ["overall"] * 6 + ["under_1200"] * 6
    models = ["G-lite", "G-slim", "G-slim - G-lite"]
    assert result.model.tolist() == np.repeat(models, 2).tolist() * 2
    assert result.metric.tolist() == ["ece", "below_5_error"] * 6
    np.testing.assert_allclose(result.estimate, reference(np.arange(len(y))), atol=1e-14)
    expected = np.quantile(draws, [0.025, 0.975], axis=0)
    np.testing.assert_allclose([result.lower, result.upper], expected, atol=1e-14)


def test_missing_forecast_bin_or_cohort_is_undefined(config):
    config["report"].update(low_rating_cut=1500, resamples=20)
    test = pd.DataFrame({"game_id": ["a", "b"], "rating": [1500, 1800], "mistake": [0, 1]})
    p = {"G-lite": [.05, 1.0], "G-slim": [np.nextafter(.05, 0), .95]}
    result = calibration_errors(test, p, config).set_index(["cohort", "model", "metric"])
    assert result.loc["under_1500"].isna().all().all()
    assert result.loc["overall", "G-lite", "below_5_error"].isna().all()
    assert result.loc["overall", "G-slim - G-lite", "below_5_error"].isna().all()
    np.testing.assert_allclose(result.loc["overall", "G-slim", "below_5_error"], 0.05)
    assert result.loc["overall", "G-slim - G-lite", "ece"].notna().all()


@pytest.mark.parametrize("bad", [[0.2], [0.3, 1.1], [np.nan, 0.5]])
def test_invalid_probabilities_rejected(config, bad):
    config["report"].update(low_rating_cut=1200, resamples=5)
    test = pd.DataFrame({"game_id": ["a", "a"], "rating": [1200, 900], "mistake": [0, 1]})
    with pytest.raises(ValueError, match="probability"):
        calibration_errors(test, {"G-lite": bad, "G-slim": [0.1, 0.2]}, config)
