"""Test fixed game selection, cache recovery and the boundary between features and labels."""

import json

import chess
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from murphy import sample_cache, policy
from murphy.reproduce import october_holdout


def test_exact_sample_preserves_all_positions_and_split_membership(config):
    config["experiment"].update(training=90, validation=40)
    frame = pd.DataFrame({"game_id": np.repeat([f"g{i}" for i in range(300)],
                                               np.arange(300) % 5 + 1)})
    first = sample_cache.sample(frame, config)
    second = sample_cache.sample(frame.assign(move_played="unavailable", mistake=1), config)
    pd.testing.assert_frame_equal(first, second)
    assert first.row_id.is_unique
    for name, eligible, n in zip(("training", "validation"), october_holdout(frame, config), (90, 40)):
        group = frame.loc[first.loc[first.split == name, "row_id"]]
        assert len(group) == n and set(group.game_id) <= set(eligible.game_id)
        assert set(group.index) == set(frame.index[frame.game_id.isin(group.game_id)])


def test_impossible_size_never_truncates_a_game():
    frame = pd.DataFrame({"game_id": ["a", "a", "b", "b"]})
    with pytest.raises(ValueError, match="complete games"):
        sample_cache.sample_games(frame, 3, np.random.default_rng(5))


def test_engine_reuses_benchmark_and_cached_chunks(tmp_path, config, monkeypatch):
    config["experiment"].update(benchmark=2, chunk_size=3, engine="mock")
    selected = pd.DataFrame({"row_id": [4, 1, 2, 3, 0, 5], "split": ["training", "validation"] * 3})
    rows = pa.table({"fen": [chess.STARTING_FEN] * 6})
    engine = tmp_path / "stockfish"
    engine.write_bytes(b"fixture")
    monkeypatch.setattr(sample_cache.shutil, "which", lambda _: engine)
    called = []

    def mock_candidates(rows, reference, cfg, device):
        return pd.DataFrame({"moves": [["e2e4"]] * len(rows),
                             "probabilities": [[0.97]] * len(rows), "covered": 0.97})

    async def mock_engine(executable, settings, rules, chunks, save):
        for path, frame in chunks:
            called.extend(frame.row_id)
            assert set(frame.columns) == {"fen", "row_id", "split", "moves", "probabilities", "covered"}
            results = [dict(mistake_chance=0.0, best_win_chance=60, candidate_scores=[60])] * len(frame)
            save(path, frame, results, "Mock")

    monkeypatch.setattr(sample_cache, "candidates", mock_candidates)
    monkeypatch.setattr(sample_cache.search, "evaluate_chunks", mock_engine)

    def run(action):
        return sample_cache.run_engine(action, config, selected, rows, np.full((6, 4), 0.97), tmp_path, "cpu")

    with pytest.raises(ValueError, match="benchmark"):
        run("compute")
    run("benchmark")
    assert called == [4, 1]
    with pytest.raises(ValueError, match="Incomplete cache"):
        run("report")
    result = run("compute")
    assert called == list(selected.row_id)
    pd.testing.assert_frame_equal(run("report"), result)
    pd.testing.assert_frame_equal(run("compute"), result)
    assert called == list(selected.row_id)
    with pytest.raises(ValueError, match="cached mistake chance"):
        sample_cache.check_scores(result.assign(mistake_chance=1.0), np.full((6, 4), 0.97), config)
    with pytest.raises(ValueError, match="cached shortlist"):
        sample_cache.check_scores(result, np.full((6, 4), 0.8), config)
    config["experiment"]["nodes"] += 1
    with pytest.raises(ValueError, match="benchmark"):
        run("report")


def test_features_only_read_pre_move_columns_and_verified_cache(tmp_path, config, monkeypatch):
    config["experiment"].update(training=8, validation=4, benchmark=2)
    n = 300
    frame = pd.DataFrame({
        "game_id": np.repeat([f"game{i}" for i in range(n // 2)], 2),
        "fen": chess.STARTING_FEN, "history_fen": chess.STARTING_FEN, "last_8_moves": [[]] * n,
        "rating": 1500, "opponent_rating": 1570, "move_played": "a2a4", "mistake": 0,
    })
    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)
    (tmp_path / "train.json").write_text(json.dumps({"settings": config}))
    settings = config["policy"]
    # Read the exact parquet schema used by the policy cache.
    table = sample_cache.pq.read_table(path, columns=policy.INPUTS)
    folder = tmp_path / "policy" / policy.cache_key(table, settings)
    folder.mkdir(parents=True)
    check = {"passed": True, "positions": settings["reference_positions"]}
    (folder / "benchmark.json").write_text(json.dumps({"device": "cpu", "checks": {"cpu": check}}))
    np.save(folder / "0000000.npy", np.ones((n, 4)))
    read = sample_cache.pq.read_table

    def guard(file, *, columns):
        assert file == path
        assert set(columns) == {"game_id", *policy.INPUTS}
        return read(file, columns=columns)

    monkeypatch.setattr(sample_cache.pq, "read_table", guard)
    selected, rows, _, _, _ = sample_cache.inputs(tmp_path, config)
    assert len(rows) == len(selected) == 12
    assert set(rows.column_names) == {"game_id", *policy.INPUTS}
