"""Check that the extra features stay aligned with the sampled October rows."""

import json

import chess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from blunder_predictor import features, policy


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
        with pytest.raises(ValueError, match="Missing comparison"):
            features.extend(other, tmp_path, config, "F")
