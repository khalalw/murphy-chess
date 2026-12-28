"""October-only coverage analysis on synthetic data and cached probabilities."""

import numpy as np
import pandas as pd
import pytest

from blunder_predictor import coverage, models


def test_coverage_from_actual_search_chunks_and_original_order(tmp_path):
    pd.DataFrame({"row_id": [2], "covered": [0.96], "mistake_chance": [0.4]}).to_parquet(
        tmp_path / "reused.parquet", index=False)
    values = np.array([0.0, 0.25, 0.4])
    with pytest.raises(ValueError, match="incomplete"):
        coverage.unscored(tmp_path, values)
    chunk = pd.DataFrame({"row_id": [1, 0], "covered": [0.8, 1.0 + 1e-15],
                          "mistake_chance": [0.25, 0.0]})
    chunk.to_parquet(tmp_path / "scores-001.parquet", index=False)
    np.testing.assert_allclose(coverage.unscored(tmp_path, values), [0, 0.2, 0.04])
    with pytest.raises(ValueError, match="Inconsistent"):
        coverage.unscored(tmp_path, values[::-1])
    chunk.to_parquet(tmp_path / "scores-002.parquet", index=False)
    with pytest.raises(ValueError, match="Inconsistent"):
        coverage.unscored(tmp_path, values)


def test_coverage_uses_strict_thresholds_and_rating_bands(config):
    test = pd.DataFrame({
        "rating": [999, 1000, 999, 999, 999, 1000],
        "unscored_probability": 1 - np.array([0.95, 1, 0.90, 0.80, 0.79, 0.94]),
    }, index=[1, 6, 8, 9, 13, 20])
    got = coverage.coverage_by_rating(test, config)
    assert got.band.tolist() == ["<1000", "[1000, 1200)"]
    np.testing.assert_allclose(got[["n", "mean_unscored", "above_5", "above_10", "above_20"]],
                               [[4, .14, .75, .5, .25], [2, .03, .5, 0, 0]])


def test_only_extra_model_gets_unscored_mass(config):
    frame = pd.DataFrame(1, columns=models.G_FEATURES, index=range(100))
    frame["unscored_probability"] = [0.0, 0.2] * 50
    frame["mistake"] = [0, 1] * 50
    frame["move_played"] = frame.mistake
    result = coverage.predictions(frame, frame.iloc[:2].drop(columns="mistake"), config)
    for key in ("F", "G", "G-lite"):
        np.testing.assert_array_equal(result[key], [0.5, 0.5])
    assert result[coverage.EXTRA][0] < 0.5 < result[coverage.EXTRA][1]


def test_followup_writes_both_cohorts_and_only_one_paired_extra_test(tmp_path, config):
    config["report"].update(low_rating_cut=1200, resamples=4)
    config["model"]["boost_iterations"] = 3
    tiny = pd.DataFrame(1, columns=models.G_FEATURES, index=range(400))
    tiny["game_id"] = np.repeat(np.arange(100), 4)
    tiny["rating"] = [999, 1100, 1200, 2200] * 100
    tiny["mistake"] = [1, 0, 1, 0] * 100
    tiny["unscored_probability"] = [0.3, 0.0, 0.1, 0.2] * 100
    coverage.analyze(tiny, config, tmp_path)
    metrics = pd.read_csv(tmp_path / "extra_metrics.csv")
    assert list(metrics.model.unique()) == ["G", coverage.EXTRA, f"{coverage.EXTRA} - G"]
    bins = pd.read_csv(tmp_path / "range_calibration.csv")
    assert set(bins.cohort) == {"overall", "under_1200"}
    assert set(bins.model) == {"G", "G-lite"}
    groups = pd.read_csv(tmp_path / "interaction.csv")
    assert set(groups.group) == {"<1200", "≥1200", "low - high"}
    assert len(groups) == 12
    assert (tmp_path / "summary.md").stat().st_size > 0
