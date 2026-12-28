"""Fixed-sample comparisons on synthetic games, without external engines."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from blunder_predictor import comparison, models
from blunder_predictor.metrics import evaluate

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parents[1] / ".cache" / "matplotlib"))


@pytest.fixture
def sample(config):
    config["model"]["boost_iterations"] = 5
    config["report"]["resamples"] = 25
    frame = pd.DataFrame(1, columns=models.F_FEATURES, index=np.arange(120) * 3)
    frame["game_id"] = np.repeat(np.arange(30), 4)
    frame["mistake"] = [0, 1, 0, 1] * 30
    frame["mistake_chance"] = [0, 1, 0.15, 0.8] * 30
    return frame.iloc[:80], frame.iloc[80:]


def test_refit_uses_only_allowed_features_and_identical_settings(sample, config, monkeypatch):
    train, validation = sample
    fitted = []
    classifier = models.HistGradientBoostingClassifier

    def track(**kwargs):
        fitted.append(classifier(**kwargs))
        return fitted[-1]

    monkeypatch.setattr(models, "HistGradientBoostingClassifier", track)
    # Outcome fields encode the target perfectly. Only the raw chance may help.
    train = train.assign(move_played=train.mistake, loss=20 * train.mistake)
    validation = validation.assign(move_played=1 - validation.mistake, loss=0)
    scores = comparison.predict(train, validation.drop(columns="mistake"), config)
    baseline, combined = fitted
    assert baseline.get_params() == combined.get_params()
    assert list(baseline.feature_names_in_) == models.F_FEATURES
    assert list(combined.feature_names_in_) == [*models.F_FEATURES, "mistake_chance"]
    np.testing.assert_array_equal(scores["Chance"], validation.mistake_chance)
    np.testing.assert_allclose(scores["F"], 0.5)
    assert scores["F + chance"][1] > 0.5 > scores["F + chance"][0]
    original = models.predict(train, validation, config, through="F")
    np.testing.assert_array_equal(scores["F"], original["F"])


def test_three_paired_comparisons_use_the_same_games_and_report_deciles(sample, config, tmp_path):
    train, validation = sample
    out = tmp_path / "comparison"
    metrics, risk = comparison.run(train, validation, config, out)
    predictions = comparison.predict(train, validation, config)
    expected = evaluate(validation.mistake, predictions, validation.game_id,
                        resamples=25, seed=config["seed"],
                        differences=[("F", "Chance"), ("F + chance", "F"), ("F + chance", "Chance")])
    pd.testing.assert_frame_equal(metrics, expected)
    pd.testing.assert_frame_equal(pd.read_csv(out / "metrics.csv"), metrics, check_exact=False)
    pd.testing.assert_frame_equal(pd.read_csv(out / "risk.csv"), risk, check_exact=False)
    assert list(risk.model) == ["Chance", "Chance", "F", "F", "F + chance", "F + chance"]
    assert list(risk.group) == ["safest", "riskiest"] * 3
    assert (risk.n == 4).all()
    assert list(risk.rate) == [0, 1, 0.5, 0.5, 0, 1]
    deciles = pd.read_csv(out / "decile_intervals.csv")
    assert list(deciles.model.unique()) == list(metrics.model.unique())
    np.testing.assert_array_equal(deciles.estimate.iloc[:6], risk.rate)
    report = (out / "summary.md").read_text()
    assert "40 positions from 10 games" in report
    assert all(f"| {name} |" in report for name in expected.model.unique())
    assert "| Model or difference | Safest 10% | Riskiest 10% |" in report


def test_paired_decile_intervals_match_explicit_repeated_rows_with_ties():
    # Unequal, interleaved games change the cutoff in each draw. Many ties at both ends.
    ids = np.array(list("abdccebddcddeecdaeeceaedcccece"))
    y = np.array([0, 1, 1, 0, 0, 1] * 5)
    predictions = {
        "Chance": np.tile([0, 0.3, 0.6, 0.3, 0.9], 6),
        "F": np.full(len(ids), 0.4),
        "F + chance": np.tile([0.1, 0.8, 0.5], 10),
    }
    actual = comparison.decile_intervals(y, predictions, ids, resamples=60, seed=17)
    rng = np.random.default_rng(17)
    games = np.unique(ids)
    draws = [np.arange(len(ids))]
    for _ in range(60):
        sample = rng.choice(games, size=len(games), replace=True)
        # Restore original sample order before breaking ties.
        draws.append(np.sort(np.concatenate([np.flatnonzero(ids == game) for game in sample])))
    assert len({len(idx) // 10 for idx in draws}) > 1
    expected = {}
    for name, p in predictions.items():
        rates = []
        for idx in draws:
            rank = np.argsort(p[idx], kind="stable")
            n = len(idx) // 10
            labels = y[idx[rank]]
            rates.append([labels[:n].mean(), labels[-n:].mean()])
        expected[name] = np.array(rates)
    for a, b in comparison.PAIRS:
        expected[f"{a} - {b}"] = expected[a] - expected[b]
    for name, rates in expected.items():
        result = actual[actual.model == name]
        assert list(result.group) == ["safest", "riskiest"]
        np.testing.assert_allclose(result.estimate, rates[0])
        np.testing.assert_allclose([result.lower, result.upper],
                                   np.quantile(rates[1:], [0.025, 0.975], axis=0))


def test_reject_overlap_and_missing_probabilities(sample, config):
    train, validation = sample
    with pytest.raises(ValueError, match="overlap"):
        comparison.predict(train, validation.assign(game_id=train.game_id.iloc[0]), config)
    with pytest.raises(ValueError, match="probability"):
        comparison.predict(train.assign(mistake_chance=np.nan), validation, config)
    with pytest.raises(ValueError, match="probability"):
        comparison.predict(train, validation.assign(mistake_chance=1.1), config)
