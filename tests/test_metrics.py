import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from blunder_predictor.metrics import evaluate


def _reference(y, p):
    return (
        brier_score_loss(y, p),
        log_loss(y, p),
        roc_auc_score(y, p),
        average_precision_score(y, p),
    )


def test_scores_and_intervals_match_sklearn_on_repeated_whole_games():
    # The games have unequal lengths and their rows are interleaved.
    ids = np.array(["b", "b", "a", "c", "a", "b", "a", "a", "c"])
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1])
    predictions = {
        "A": np.full(len(y), 0.37),
        "B": np.array([0.3, 0.3, 0.8, 1.0, 0.0, 0.1, 0.3, 0.0, 0.8]),
    }
    result = evaluate(y, predictions, ids, resamples=40, seed=52)
    rng = np.random.default_rng(52)
    draws = []
    for _ in range(40):
        games = rng.choice(np.unique(ids), size=3, replace=True)
        draws.append(np.concatenate([np.flatnonzero(ids == game) for game in games]))

    for name, p in predictions.items():
        model = result[result.model == name]
        assert list(model.metric) == ["brier", "log_loss", "roc_auc", "average_precision"]
        np.testing.assert_allclose(model.estimate, _reference(y, p))
        scores = [_reference(y[idx], p[idx]) for idx in draws]
        expected = np.quantile(scores, [0.025, 0.975], axis=0)
        np.testing.assert_allclose([model.lower, model.upper], expected)


def test_one_class_draws_still_contribute_to_loss_intervals():
    result = evaluate([0, 1], {"D": [0.1, 0.6]}, ["a", "b"], resamples=100, seed=7)
    metrics = result.set_index("metric")
    assert metrics.loc["brier", "lower"] == pytest.approx(0.01)
    assert metrics.loc["brier", "upper"] == pytest.approx(0.16)
    assert metrics.loc["roc_auc", "lower"] == metrics.loc["roc_auc", "upper"] == 1


@pytest.mark.parametrize("p", [[1.1, 0.5], [0.1, np.nan], [0.1]])
def test_rejects_invalid_predictions(p):
    with pytest.raises(ValueError, match="probability"):
        evaluate([0, 1], {"C": p}, ["a", "b"], resamples=5, seed=3)
