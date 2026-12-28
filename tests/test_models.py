import numpy as np
import pandas as pd
import pytest

from blunder_predictor import models
from blunder_predictor.models import band, predict


CONFIG = {
    "seed": 21,
    "model": {
        "rating_cuts": [1000],
        "time_cuts": [30],
        "band_prior_weight": 20,
        "boost_iterations": 5,
    },
}


def positions(ratings, seconds):
    return pd.DataFrame({
        "rating": ratings,
        "time_left": seconds,
        "increment": 2,
        "move_number": 15,
        "win_chance": 50.0,
        "legal_moves": 24,
        "material": 0,
        "in_check": False,
    })


def test_band_order_and_fractional_clocks():
    result = band([60, 29.99, 30, 59.99], [30, 60])
    assert result.ordered
    assert list(result) == ["≥60", "<30", "[30, 60)", "[30, 60)"]
    assert list(result.codes) == [2, 0, 1, 1]


@pytest.mark.parametrize("weight", [0, 2, 20])
def test_smoothed_rates_and_unseen_cell_fallback(weight):
    train = positions([999, 999, 1000, 999], [29, 29, 29, 30])
    train["mistake"] = [0, 0, 1, 0]
    test = positions([1000, 999, 1000, 1000], [30, 29, 29, 20])
    # Repeated test cells and non-unique row indices must preserve order.
    test.index = [7, 4, 4, 1]
    config = {**CONFIG, "model": {**CONFIG["model"], "band_prior_weight": weight}}
    result = predict(train, test, config)
    np.testing.assert_array_equal(result["A"], [0.25] * 4)
    negative = 0.25 * weight / (weight + 2)
    positive = (1 + 0.25 * weight) / (weight + 1)
    np.testing.assert_allclose(result["B"], [0.25, negative, positive, positive])


@pytest.mark.parametrize(
    "feature, values",
    [
        ("win_chance", [25.0, 75.0]),
        ("legal_moves", [12, 28]),
        ("material", [1, -2]),
        ("in_check", [True, False]),
    ],
)
def test_only_boosting_uses_board_features(feature, values):
    train = positions([1400] * 80, 45)
    train[feature] = values * 40
    train["mistake"] = [1, 0] * 40
    test = train.drop(columns="mistake").iloc[:2]
    result = predict(train, test, CONFIG)
    for name in ["A", "B", "C"]:
        np.testing.assert_allclose(result[name], [0.5, 0.5])
    assert result["D"][0] > 0.5 > result["D"][1]
    if feature == "win_chance":
        np.testing.assert_allclose(result["C+"], result["D"])
    else:
        np.testing.assert_allclose(result["C+"], [0.5, 0.5])


def test_boosters_share_fixed_settings_and_differ_only_in_features(monkeypatch):
    fitted = []
    classifier = models.HistGradientBoostingClassifier

    def track(**kwargs):
        fitted.append(classifier(**kwargs))
        return fitted[-1]

    monkeypatch.setattr(models, "HistGradientBoostingClassifier", track)
    train = pd.DataFrame(1, index=range(80), columns=models.G_FEATURES)
    train["rating"] = [1200, 1800] * 40
    train["mistake"] = [1, 0] * 40
    result = predict(train, train.iloc[:2], CONFIG, through="G-slim")
    assert list(result) == ["A", "B", "C", "C+", "D", "E", "F", "G", "G-lite", "G-slim"]
    c_plus, d, e, f, g, lite, slim = fitted
    assert all(model.get_params() == c_plus.get_params() for model in fitted)
    assert c_plus.random_state == CONFIG["seed"]
    assert c_plus.early_stopping is False
    assert all(model.n_iter_ == CONFIG["model"]["boost_iterations"] for model in fitted)
    shared = ["rating", "time_left", "increment", "move_number", "win_chance"]
    assert list(c_plus.feature_names_in_) == shared
    assert list(d.feature_names_in_) == shared + ["legal_moves", "material", "in_check"]
    assert list(e.feature_names_in_) == models.E_FEATURES
    assert list(f.feature_names_in_) == models.F_FEATURES
    expected = models.F_FEATURES + ["mistake_chance"]
    excluded = {"time_left", "initial_time", "increment", "opponent_time_left"}
    assert list(g.feature_names_in_) == expected
    assert list(lite.feature_names_in_) == [name for name in expected if name not in excluded]
    assert list(slim.feature_names_in_) == ["rating", "win_chance", "mistake_chance",
                                            "top_probability", "top_gap", "entropy", "moves_at_5pct"]
    assert models.FEATURES["G-lite"] == models.FEATURES["G"] == expected


def test_reproducible_predictions_ignore_labels_and_other_columns():
    train = positions([1200, 1800] * 40, 45)
    train["mistake"] = [1, 0] * 40
    test = train.drop(columns="mistake").iloc[:2]
    clean = predict(train, test, CONFIG)
    assert clean["C"][0] > clean["C"][1]
    extra = {"result": "0-1", "move_played": "e4", "game_id": "sample"}
    noisy = predict(
        train.assign(
            **extra, loss=train["mistake"] * 20, initial_time=[180, 300] * 40,
            opponent_time_left=[60, 10] * 40,
        ),
        test.assign(
            **extra, loss=[0, 20], mistake=[0, 1], initial_time=[300, 180],
            opponent_time_left=[10, 60],
        ),
        CONFIG,
    )
    for name in ["A", "B", "C", "C+", "D"]:
        np.testing.assert_array_equal(clean[name], noisy[name])


@pytest.mark.parametrize("column", ["move_played", "last_8_moves"])
def test_move_columns_cannot_predict_the_label_even_if_perfectly_correlated(column):
    train = positions([1400] * 80, 45)
    train["mistake"] = [0, 1] * 40
    test = train.iloc[:2].drop(columns="mistake")
    for features in (models.LOGISTIC_FEATURES, models.C_PLUS_FEATURES, models.BOOSTING_FEATURES):
        assert column not in features
    # Every allowed input is constant. Deliberately encode the answer in this column.
    values = ["e2e4", "d2d4"] if column == "move_played" else [["e2e4"] * 8, ["d2d4"] * 8]
    train[column] = values * 40
    test[column] = values
    original = predict(train, test, CONFIG)
    test[column] = values[::-1]
    reversed_moves = predict(train, test, CONFIG)
    for name in ["A", "B", "C", "C+", "D"]:
        np.testing.assert_allclose(original[name], [0.5, 0.5])
        np.testing.assert_array_equal(original[name], reversed_moves[name])


def test_extended_models_add_only_requested_features_and_keep_baselines_fixed():
    train = positions([1500] * 80, 120)
    train["mistake"] = [0, 1] * 40
    baseline = predict(train, train.iloc[:2], CONFIG)
    expected = ["initial_time", "opponent_time_left", "opponent_rating", "opponent_capture_gain", "capture_gain"]
    assert models.E_FEATURES == models.BOOSTING_FEATURES + expected
    assert models.F_FEATURES == models.E_FEATURES + ["top_probability", "top_gap", "entropy", "moves_at_5pct"]
    train[expected] = 1
    train[models.POLICY_FEATURES] = 0.2
    train["move_played"] = ["e2e4", "g1f3"] * 40
    first = predict(train, train.iloc[:2], CONFIG, through="F")
    assert list(first) == [*baseline, "E", "F"]
    for name in first:
        np.testing.assert_allclose(first[name], [0.5, 0.5])
    train["entropy"] = [1.0, 2.0] * 40
    second = predict(train, train.iloc[:2], CONFIG, through="F")
    assert second["F"][1] > 0.5 > second["F"][0]
    np.testing.assert_array_equal(second["E"], first["E"])
    train["capture_gain"] = [1, 2] * 40
    third = predict(train, train.iloc[:2], CONFIG, through="E")
    assert third["E"][1] > 0.5 > third["E"][0]
    for name in baseline:
        np.testing.assert_array_equal(baseline[name], third[name])


def test_mistake_chance_only_affects_g_and_g_lite_and_outcomes_are_excluded():
    train = pd.DataFrame(1, index=range(80), columns=models.F_FEATURES)
    train["mistake"] = [0, 1] * 40
    test = train.iloc[:2].drop(columns="mistake")
    prior = predict(train, test, CONFIG, through="F")
    train["mistake_chance"] = [0.1, 0.9] * 40
    test["mistake_chance"] = [0.1, 0.9]
    g = predict(train, test, CONFIG, through="G")
    assert list(g) == [*prior, "G"]
    assert g["G"][0] < 0.5 < g["G"][1]
    for name in prior:
        np.testing.assert_array_equal(prior[name], g[name])

    # These fields perfectly encode the outcome in training and contradict it in validation.
    noisy = predict(
        train.assign(move_played=train.mistake, loss=train.mistake * 20, result=train.mistake),
        test.assign(move_played=[1, 0], loss=[20, 0], result=[1, 0], mistake=[1, 0]),
        CONFIG, through="G-slim",
    )
    for name in g:
        np.testing.assert_array_equal(noisy[name], g[name])
    np.testing.assert_array_equal(noisy["G-lite"], g["G"])
    np.testing.assert_array_equal(noisy["G-slim"], g["G"])


@pytest.mark.parametrize("clock", ["time_left", "initial_time", "increment", "opponent_time_left"])
def test_g_lite_ignores_each_clock_even_when_it_predicts_the_label(clock):
    train = pd.DataFrame(1, index=range(80), columns=models.G_FEATURES)
    train["mistake"] = [0, 1] * 40
    train[clock] = [10, 60] * 40
    test = train.iloc[:2][models.FEATURES["G-lite"]]
    predictions = predict(train, test, CONFIG, through="G-lite")
    assert predictions["G"][0] < 0.5 < predictions["G"][1]
    np.testing.assert_allclose(predictions["G-lite"], [0.5, 0.5])
