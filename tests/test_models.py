import numpy as np
import pandas as pd
import pytest

from blunder_predictor.models import band, predict


CONFIG = {
    "seed": 21,
    "model": {"rating_cuts": [1000], "time_cuts": [30], "boost_iterations": 5},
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


def test_empirical_rates_and_unseen_cell_fallback():
    train = positions([999, 1000, 1000, 999], [29, 29, 29, 30])
    train["mistake"] = [0, 1, 0, 0]
    test = positions([1000, 999, 1000, 1000], [30, 30, 29, 20])
    # Repeated test cells and non-unique row indices must preserve order.
    test.index = [7, 4, 4, 1]
    result = predict(train, test, CONFIG)
    np.testing.assert_array_equal(result["A"], [0.25] * 4)
    np.testing.assert_array_equal(result["B"], [0.25, 0, 0.5, 0.5])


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


def test_reproducible_predictions_ignore_labels_and_other_columns():
    train = positions([1200, 1800] * 40, 45)
    train["mistake"] = [1, 0] * 40
    test = train.drop(columns="mistake").iloc[:2]
    clean = predict(train, test, CONFIG)
    assert clean["C"][0] > clean["C"][1]
    extra = {"result": "0-1", "move_played": "e4", "game_id": "sample"}
    noisy = predict(
        train.assign(**extra, loss=train["mistake"] * 20),
        test.assign(**extra, loss=[0, 20], mistake=[0, 1]),
        CONFIG,
    )
    for name in ["A", "B", "C", "D"]:
        np.testing.assert_array_equal(clean[name], noisy[name])
