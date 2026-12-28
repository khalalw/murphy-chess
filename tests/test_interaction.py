"""Reference calculations for gains across the two rating groups."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from blunder_predictor.interaction import interaction


def _reference(y, p):
    # Larger values are better on this common improvement scale.
    return np.array([roc_auc_score(y, p), -brier_score_loss(y, p),
                     -log_loss(y, p), average_precision_score(y, p)])


def test_interaction_matches_whole_game_duplication_across_rating_cut(config):
    config["report"].update(low_rating_cut=1200, resamples=40)
    # All three games have players on opposite sides of the cutoff. The extra
    # positions give games different weights within and across groups.
    game_ids = np.array(["b", "a", "c"] * 4 + ["c", "b", "b"])
    ratings = np.array([1199, 1200, 900, 1200, 1000, 1300] * 2 + [900, 1200, 1199])
    y = np.array([0] * 6 + [1] * 6 + [1, 0, 1])
    test = pd.DataFrame({"game_id": game_ids, "rating": ratings, "mistake": y},
                        index=np.arange(len(y)) * 3)
    f, g = np.random.default_rng(71).uniform(0.1, 0.9, size=(2, len(y))).round(1)
    result = interaction(test, {"F": f, "G": g}, config)

    def reference(idx):
        gains = []
        for mask in (ratings[idx] < 1200, ratings[idx] >= 1200):
            rows = idx[mask]
            gains.append(_reference(y[rows], g[rows]) - _reference(y[rows], f[rows]))
        return np.array([*gains, gains[0] - gains[1]])

    rng = np.random.default_rng(config["seed"])
    draws = []
    for _ in range(config["report"]["resamples"]):
        sample = rng.choice(np.unique(game_ids), size=3, replace=True)
        idx = np.concatenate([np.flatnonzero(game_ids == game) for game in sample])
        draws.append(reference(idx))
    assert list(result.group.unique()) == ["<1200", "≥1200", "low - high"]
    assert result.metric.tolist() == ["roc_auc", "brier", "log_loss", "average_precision"] * 3
    expected = reference(np.arange(len(y)))
    np.testing.assert_allclose(result.estimate, expected.ravel(), atol=1e-14)
    limits = np.quantile(draws, [0.025, 0.975], axis=0)
    np.testing.assert_allclose([result.lower, result.upper], limits.reshape(2, -1), atol=1e-14)


def test_positive_means_improvement_and_zero_contrast_when_gains_match(config):
    config["report"].update(low_rating_cut=1500, resamples=20)
    test = pd.DataFrame({"game_id": ["a", "b"] * 2, "rating": [1499, 1499, 1500, 1500],
                         "mistake": [0, 1] * 2})
    predictions = {"F": [0.8, 0.2] * 2, "G": [0.2, 0.8] * 2}
    result = interaction(test, predictions, config)
    assert list(result.group.unique()) == ["<1500", "≥1500", "low - high"]
    assert (result.loc[result.group != "low - high", "estimate"] > 0).all()
    delta = result.loc[result.group == "low - high", ["estimate", "lower", "upper"]]
    np.testing.assert_array_equal(delta.to_numpy(), np.zeros((4, 3)))


def test_missing_group_leaves_contrast_undefined(config):
    config["report"].update(low_rating_cut=1200, resamples=5)
    test = pd.DataFrame({"game_id": ["a", "a"], "rating": [1200, 1400], "mistake": [1, 0]})
    result = interaction(test, {"F": [0.5, 0.5], "G": [0.8, 0.2]}, config)
    missing = result.loc[result.group != "≥1200", ["estimate", "lower", "upper"]]
    assert missing.isna().all().all()
    assert result.loc[result.group == "≥1200", "estimate"].notna().all()
