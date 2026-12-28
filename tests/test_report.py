import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from blunder_predictor.metrics import evaluate

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parents[1] / ".cache" / "matplotlib"))
from blunder_predictor.report import (
    G_PAIRS, NAMES, rating_risk, rating_tables, risk_rates, time_share_rates, write_report,
)


def test_deciles_are_per_model_with_stable_ties_and_no_labels_in_ranking():
    # Nonconsecutive indices reflect the held-out portion of the October frame.
    y = pd.Series([1, 0] + [0] * 17 + [1, 1], index=np.arange(21) * 5)
    p = np.linspace(0, 1, len(y))
    scores = {"C+": p, "D": p, "E": 1 - p, "F": np.full(len(y), 0.25)}
    rates = risk_rates(y, scores)
    assert list(rates.itertuples(index=False, name=None)) == [
        ("D", "safest", 2, 1, 0.5), ("D", "riskiest", 2, 2, 1.0),
        ("E", "safest", 2, 2, 1.0), ("E", "riskiest", 2, 1, 0.5),
        ("F", "safest", 2, 1, 0.5), ("F", "riskiest", 2, 2, 1.0),
    ]
    custom = {"chance": p, "combined": 1 - p}
    assert risk_rates(y, custom, models=custom).model.tolist() == [
        "chance", "chance", "combined", "combined"
    ]


def test_rating_bands_rank_separately_by_model_and_split_at_the_cut():
    # Interleave bands with disjoint score ranges and opposite within-band rankings.
    test = pd.DataFrame({"rating": [999, 1000] * 21, "mistake": [0] * 20 + [1] * 22},
                        index=np.arange(42) * 7)
    p = np.column_stack([np.linspace(0, 0.4, 21), np.linspace(1, 0.6, 21)]).ravel()
    forecasts = {"C+": p, "D": p, "E": 1 - p, "F": np.full(len(test), 0.5)}
    by_band = rating_risk(test, forecasts, [1000])
    assert list(by_band.itertuples(index=False, name=None)) == [
        ("<1000", "D", 21, 1, 2, 0, 0, 2, 1),
        ("<1000", "E", 21, 0, 2, 2, 1, 0, 0),
        ("<1000", "F", 21, 0.5, 2, 0, 0, 2, 1),
        ("≥1000", "D", 21, 0, 2, 2, 1, 0, 0),
        ("≥1000", "E", 21, 1, 2, 0, 0, 2, 1),
        ("≥1000", "F", 21, 0.5, 2, 0, 0, 2, 1),
    ]


def test_one_class_and_small_bands_report_only_defined_statistics():
    test = pd.DataFrame({"rating": [900] * 10 + [1400] * 2, "mistake": [1] * 10 + [0, 1]})
    bands = rating_risk(test, {"D": np.linspace(0, 1, len(test))}, [1000, 1200])
    assert bands.band.tolist() == ["<1000", "≥1200"]
    assert np.isnan(bands.iloc[0].roc_auc)
    assert bands.iloc[0].safest_rate == bands.iloc[0].riskiest_rate == 1
    assert np.isnan(bands.iloc[1].safest_rate) and np.isnan(bands.iloc[1].riskiest_rate)
    assert bands.iloc[1].roc_auc == 1 and bands.iloc[1].decile_n == 0


def test_time_share_uses_base_seconds_and_includes_extra_and_undefined_time():
    test = pd.DataFrame({
        "initial_time": [100, 100, 100, 200, 200, 200, 0],
        "time_left": [0, 9.99, 10, 150, 200, 234, 15],
        "mistake": [0, 1, 1, 0, 1, 1, 0],
    }, index=[4, 8, 9, 14, 16, 23, 71])
    rates = time_share_rates(test, [0.1, 0.75, 1])
    assert list(rates.itertuples(index=False, name=None)) == [
        ("<10%", 2, 1, 0.5), ("[10%, 75%)", 1, 1, 1.0), ("[75%, 100%)", 1, 0, 0.0),
        ("≥100%", 2, 2, 1.0), ("Undefined", 1, 0, 0.0),
    ]


def test_rating_intervals_match_global_game_draws_then_within_band_ranking(config):
    # Game b straddles both bands. Other games occur in only one band.
    ids = np.repeat(list("abcde"), [10, 10, 10, 10, 10])
    ratings = np.where((ids == "a") | (ids == "c") | ((ids == "b") & (np.arange(50) % 2)), 999, 1000)
    y = np.arange(50) % 3 == 0
    test = pd.DataFrame({"game_id": ids, "rating": ratings, "mistake": y},
                        index=np.arange(len(ids)) * 7)
    rng = np.random.default_rng(54)
    predictions = {name: rng.integers(1, 9, size=len(y)) / 10 for name in ("F", "G", "G-lite", "G-slim")}
    config["model"]["rating_cuts"] = [1000]
    config["report"]["resamples"] = 60
    scores, bins = rating_tables(test, predictions, config, G_PAIRS)
    assert (bins.groupby(["band", "model"]).n.sum() == 25).all()
    games = np.unique(ids)
    rng = np.random.default_rng(config["seed"])
    draws = [np.arange(len(y))]
    for _ in range(60):
        draw = rng.choice(games, len(games), replace=True)
        draws.append(np.sort(np.concatenate([np.flatnonzero(ids == g) for g in draw])))

    for label, rating in [("<1000", 999), ("≥1000", 1000)]:
        values = {model: [] for model in predictions}
        for draw in draws:
            idx = draw[ratings[draw] == rating]
            n = len(idx) // 10
            for model, p in predictions.items():
                order = idx[np.argsort(p[idx], kind="stable")]
                auc = roc_auc_score(y[idx], p[idx]) if len(np.unique(y[idx])) == 2 else np.nan
                values[model].append([auc,
                                      y[order[:n]].mean() if n else np.nan,
                                      y[order[-n:]].mean() if n else np.nan])
        for a, b in G_PAIRS:
            delta = np.subtract(values[a], values[b])
            paired = scores[(scores.band == label) & (scores.model == f"{a} - {b}")]
            actual = paired.set_index("metric").loc[["roc_auc", "safest_rate", "riskiest_rate"]]
            np.testing.assert_allclose(actual.estimate, delta[0], atol=1e-14)
            np.testing.assert_allclose([actual.lower, actual.upper],
                                       np.nanquantile(delta[1:], [0.025, 0.975], axis=0), atol=1e-14)


@pytest.mark.parametrize("through", ["F", "G", "G-lite", "G-slim"])
def test_report_includes_new_models_and_uses_only_held_out_outcomes(tmp_path, config, through):
    test = pd.DataFrame({
        "game_id": np.repeat(np.arange(20), 2), "ply": 15, "move_number": 8,
        "mistake": [0, 1] * 20, "blunder": 0, "loss": [0, 12] * 20,
        "win_chance": 50, "rating": 1700, "initial_time": 180,
        "time_left": np.arange(40) * 5, "opponent_time_left": 150,
        "last_8_moves": [["g1f3"] * 8] * 40, "unrelated": "unavailable",
    })
    train = test.assign(mistake=1, game_id=test.game_id + 100)
    models = list(NAMES)[:list(NAMES).index(through) + 1]
    forecasts = {k: np.linspace(0.1, 0.6, len(test)) for k in models}
    pairs = [(a, b) for a, b in [("D", "C+"), ("E", "D"), ("F", "E"), *G_PAIRS] if a in models]
    config["report"]["resamples"] = 5
    metrics = evaluate(test.mistake, forecasts, test.game_id, resamples=5, seed=config["seed"],
                       differences=pairs)
    write_report(tmp_path, train, test, forecasts, metrics, config, final=False)
    summary = (tmp_path / "summary.md").read_text()
    for a, b in pairs:
        assert f"| {a} - {b} · Paired difference |" in summary
    assert set(pd.read_csv(tmp_path / "calibration.csv").model) == set(models)
    assert (tmp_path / "calibration.png").stat().st_size > 0
    assert (tmp_path / "rates.png").stat().st_size > 0
    assert "unrelated" not in pd.read_csv(tmp_path / "examples.csv")
    risks = pd.read_csv(tmp_path / "risk.csv")
    expected = models[models.index("D"):]
    assert list(risks.model) == list(np.repeat(expected, 2))
    assert (risks.rate == 0.5).all()
    by_rating = pd.read_csv(tmp_path / "rating_risk.csv")
    assert by_rating.model.tolist() == expected
    assert (by_rating.decile_n == 4).all()
    assert "| [1600, 1800) | F | 40 | 0.5250 | 4 | 50.00% | 50.00% |" in summary
    if "G" in models:
        bins = pd.read_csv(tmp_path / "rating_calibration.csv")
        pd.testing.assert_frame_equal(bins.drop(columns="band"), pd.read_csv(tmp_path / "calibration.csv"))
        intervals = pd.read_csv(tmp_path / "decile_intervals.csv")
        scores = pd.read_csv(tmp_path / "rating_metrics.csv")
        assert set(scores.metric) == {"brier", "log_loss", "roc_auc", "average_precision",
                                      "safest_rate", "riskiest_rate"}
        for a, b in G_PAIRS:
            key = f"{a} - {b}"
            assert (f"### {key}" in summary) == (a in models)
            for table, size in [(intervals, 2), (scores, 6)]:
                diff = table[table.model == key]
                assert len(diff) == (size if a in models else 0)
                assert (diff[["estimate", "lower", "upper"]] == 0).all().all()
    share = pd.read_csv(tmp_path / "time_share.csv")
    assert share.n.sum() == 40 and share.mistakes.sum() == 20
