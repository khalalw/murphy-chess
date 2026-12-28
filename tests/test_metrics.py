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


def test_paired_differences_match_sklearn_on_the_same_resampled_games():
    ids = np.repeat(["a", "b", "c", "d"], [2, 4, 3, 2])
    y = np.array([0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0])
    c_plus = np.array([0.1, 0.4, 0.5, 0.5, 0.2, 0.8, 0.7, 0.1, 0.4, 0.8, 0.6])
    d = np.array([0.3, 0.2, 0.7, 0.9, 0.1, 0.6, 0.3, 0.6, 0.5, 0.3, 0.3])
    result = evaluate(
        y, {"C+": c_plus, "D": d}, ids, resamples=50, seed=8, difference=("D", "C+")
    )
    assert list(result.model.unique()) == ["C+", "D", "D - C+"]
    delta = result[result.model == "D - C+"]

    def difference(idx):
        return np.subtract(_reference(y[idx], d[idx]), _reference(y[idx], c_plus[idx]))

    rng = np.random.default_rng(8)
    draws = []
    for _ in range(50):
        games = rng.choice(np.unique(ids), size=4, replace=True)
        idx = np.concatenate([np.flatnonzero(ids == game) for game in games])
        draws.append(difference(idx))
    np.testing.assert_allclose(delta.estimate, difference(slice(None)), atol=1e-14)
    expected = np.quantile(draws, [0.025, 0.975], axis=0)
    np.testing.assert_allclose([delta.lower, delta.upper], expected, atol=1e-14)


def test_identical_models_have_zero_difference_and_zero_width_intervals():
    p = [0.4, 0.3, 0.7, 0.9]
    result = evaluate(
        [0, 1, 0, 1], {"C+": p, "D": p}, ["a", "a", "b", "b"],
        resamples=20, seed=42, difference=("D", "C+"),
    )
    delta = result[result.model == "D - C+"]
    np.testing.assert_array_equal(delta[["estimate", "lower", "upper"]], np.zeros((4, 3)))


def test_multiple_pairs_match_individual_paired_draws_without_changing_model_scores():
    ids = ["g1", "g2", "g1", "g2", "g2", "g3", "g3"]
    y = [0, 1, 1, 0, 0, 1, 0]
    p = dict(zip(["C+", "D", "E", "F"], np.random.default_rng(9).random((4, len(y)))))
    settings = dict(seed=13, resamples=100)
    pairs = [("D", "C+"), ("E", "D"), ("F", "E")]
    result = evaluate(y, p, ids, differences=pairs, **settings)
    names = [f"{a} - {b}" for a, b in pairs]
    assert list(result.model.unique()) == [*p, *names]
    assert result.iloc[:16].equals(evaluate(y, p, ids, **settings))
    for pair, name in zip(pairs, names):
        standalone = evaluate(y, {k: p[k] for k in pair}, ids, difference=pair, **settings)
        actual = result[result.model == name].reset_index(drop=True)
        expected = standalone[standalone.model == name].reset_index(drop=True)
        assert actual.equals(expected)
    with pytest.raises(ValueError, match="Both models"):
        evaluate(y, p, ids, differences=[("D", "missing")], **settings)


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
