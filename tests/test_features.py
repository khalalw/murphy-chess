"""Check that the extra features stay aligned with the sampled October rows."""

import json

import chess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from blunder_predictor import chance, features, policy


@pytest.fixture
def october(tmp_path, config):
    config["exchange"]["workers"] = 1
    fens = [chess.STARTING_FEN, "7k/8/8/8/8/8/q7/R6K w - - 0 1"]
    frame = pd.DataFrame({
        "fen": fens, "history_fen": fens, "last_8_moves": [[], []],
        "rating": [1450, 1490], "opponent_rating": [1510, 1600],
    })
    frame.to_parquet(tmp_path / "train.parquet", index=False)
    return frame


def test_exchange_cache_respects_row_order_and_piece_values(october, config, tmp_path):
    first = features.extend(october, tmp_path, config, "E")
    assert first.capture_gain.tolist() == [0, 9]
    reversed_rows = features.extend(october.iloc[::-1], tmp_path, config, "E")
    assert reversed_rows.capture_gain.tolist() == [9, 0]
    config["positions"]["piece_values"][-1] = 10
    changed = features.extend(october.iloc[::-1], tmp_path, config, "E")
    assert changed.capture_gain.tolist() == [10, 0]


def test_f_requires_verified_policy_for_exact_inputs(october, config, tmp_path):
    settings = config["policy"]
    table = pq.read_table(tmp_path / "train.parquet", columns=policy.INPUTS)
    folder = tmp_path / "policy" / policy.cache_key(table, settings)
    folder.mkdir(parents=True)
    check = {"passed": False, "positions": settings["reference_positions"]}
    record = {"device": "cpu", "checks": {"cpu": check}}
    benchmark = folder / "benchmark.json"
    benchmark.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="reference comparison"):
        features.extend(october, tmp_path, config, "F")
    check["passed"] = True
    benchmark.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Missing policy cache"):
        features.extend(october, tmp_path, config, "F")
    summaries = np.array([[0.6, 0.2, 0.67, 2], [0.5, 0, 0.69, 2]])
    np.save(folder / "0000000.npy", summaries)
    result = features.extend(october, tmp_path, config, "F")
    np.testing.assert_array_equal(result[policy.OUTPUTS], summaries)
    for other in [october.iloc[::-1], october.assign(opponent_rating=2000)]:
        with pytest.raises(ValueError, match="Missing verified Maia cache"):
            features.extend(other, tmp_path, config, "F")


@pytest.mark.parametrize("through", ["G", "G-lite", "G-slim"])
def test_split_specific_policy_schema_and_chance_use_only_pre_move_fields(
    october, config, tmp_path, through, monkeypatch,
):
    # Synthetic held-out rows have a different order and Arrow type. Loading
    # the training schema here would point at the wrong policy cache.
    original = features.extend(october, tmp_path, config, "E")
    frame = october.iloc[::-1].astype({"rating": "int32"}).assign(
        mistake=[0, 1], move_played=["e2e4", "d2d4"], loss=[0, 20])
    path = tmp_path / "test.parquet"
    frame.to_parquet(path, index=False)
    expected = pq.read_table(path, columns=policy.INPUTS)
    settings = config["policy"]
    folder = tmp_path / "policy" / policy.cache_key(expected, settings)
    folder.mkdir(parents=True)
    check = {"passed": True, "positions": settings["reference_positions"]}
    record = {"device": "cpu", "checks": {"cpu": check}}
    (folder / "benchmark.json").write_text(json.dumps(record))
    summaries = np.array([[0.8, 0.6, 0.50, 2], [0.6, 0.2, 0.67, 2]])
    np.save(folder / "0000000.npy", summaries)

    def load(table, data, cfg):
        assert table.equals(expected) and table.column_names == policy.INPUTS
        return np.array([0.17, 0.38])

    monkeypatch.setattr(chance, "load", load)
    scored = features.extend(frame, tmp_path, config, through, split="test")
    assert scored.capture_gain.tolist() == [9, 0]
    np.testing.assert_array_equal(scored[policy.OUTPUTS], summaries)
    assert scored.mistake_chance.tolist() == [0.17, 0.38]
    cached = pd.read_parquet(tmp_path / "exchange.parquet")
    assert cached.fen.equals(original.fen)
