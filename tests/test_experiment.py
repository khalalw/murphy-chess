"""Test fixed game selection, cache recovery and the boundary between features and labels."""

import json

import chess
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from blunder_predictor import experiment, policy
from blunder_predictor.__main__ import october_holdout


def test_exact_sample_preserves_all_positions_and_split_membership(config):
    config["experiment"].update(training=90, validation=40)
    frame = pd.DataFrame({"game_id": np.repeat([f"g{i}" for i in range(300)],
                                               np.arange(300) % 5 + 1)})
    first = experiment.sample(frame, config)
    second = experiment.sample(frame.assign(move_played="unavailable", mistake=1), config)
    pd.testing.assert_frame_equal(first, second)
    assert first.row_id.is_unique
    for name, eligible, n in zip(("training", "validation"), october_holdout(frame, config), (90, 40)):
        group = frame.loc[first.loc[first.split == name, "row_id"]]
        assert len(group) == n and set(group.game_id) <= set(eligible.game_id)
        assert set(group.index) == set(frame.index[frame.game_id.isin(group.game_id)])


def test_impossible_size_never_truncates_a_game():
    frame = pd.DataFrame({"game_id": ["a", "a", "b", "b"]})
    with pytest.raises(ValueError, match="complete games"):
        experiment.sample_games(frame, 3, np.random.default_rng(5))


def test_engine_reuses_benchmark_and_cached_chunks(tmp_path, config, monkeypatch):
    config["experiment"].update(benchmark=2, chunk_size=3, engine="mock")
    selected = pd.DataFrame({"row_id": [4, 1, 2, 3, 0, 5], "split": ["training", "validation"] * 3})
    rows = pa.table({"fen": [chess.STARTING_FEN] * 6})
    engine = tmp_path / "stockfish"
    engine.write_bytes(b"fixture")
    monkeypatch.setattr(experiment.shutil, "which", lambda _: engine)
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

    monkeypatch.setattr(experiment, "candidates", mock_candidates)
    monkeypatch.setattr(experiment.search, "evaluate_chunks", mock_engine)

    def run(action):
        return experiment.run_engine(action, config, selected, rows, np.full((6, 4), 0.97), tmp_path, "cpu")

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
        experiment.check_scores(result.assign(mistake_chance=1.0), np.full((6, 4), 0.97), config)
    with pytest.raises(ValueError, match="cached shortlist"):
        experiment.check_scores(result, np.full((6, 4), 0.8), config)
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
    table = experiment.pq.read_table(path, columns=policy.INPUTS)
    folder = tmp_path / "policy" / policy.cache_key(table, settings)
    folder.mkdir(parents=True)
    check = {"passed": True, "positions": settings["reference_positions"]}
    (folder / "benchmark.json").write_text(json.dumps({"device": "cpu", "checks": {"cpu": check}}))
    np.save(folder / "0000000.npy", np.ones((n, 4)))
    read = experiment.pq.read_table

    def guard(file, *, columns):
        assert file == path
        assert set(columns) == {"game_id", *policy.INPUTS}
        return read(file, columns=columns)

    monkeypatch.setattr(experiment.pq, "read_table", guard)
    selected, rows, _, _, _ = experiment.inputs(tmp_path, config)
    assert len(rows) == len(selected) == 12
    assert set(rows.column_names) == {"game_id", *policy.INPUTS}


def test_report_aligns_shuffled_sample_with_original_features(tmp_path, config, monkeypatch):
    from blunder_predictor import comparison, features, models

    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    config["experiment"].update(training=40, validation=20)
    frame = pd.DataFrame(1, index=range(300), columns=models.F_FEATURES)
    frame["game_id"] = np.repeat([f"game{i}" for i in range(150)], 2)
    frame["rating"] = np.arange(len(frame)) + 1000
    frame["mistake"] = np.arange(len(frame)) % 2
    frame["move_played"] = "forbidden"
    frame.to_parquet(tmp_path / "train.parquet", index=False)
    scores = experiment.sample(frame, config)
    scores["mistake_chance"] = scores.row_id / 1000
    scores["moves"] = [["e2e4"]] * len(scores)
    scores["covered"] = 0.96

    def check_inputs(october, data, settings, through):
        assert "move_played" not in october and through == "F"
        return october

    def check_rows(train, validation, config, out):
        out.mkdir(parents=True)
        for rows, count in [(train, 40), (validation, 20)]:
            assert len(rows) == count
            assert set(rows) == {"game_id", "mistake", *models.F_FEATURES, "mistake_chance"}
            np.testing.assert_array_equal(rows.mistake_chance, (rows.rating - 1000) / 1000)
            np.testing.assert_array_equal(rows.mistake, rows.rating % 2)

    monkeypatch.setattr(features, "extend", check_inputs)
    monkeypatch.setattr(comparison, "run", check_rows)
    experiment.report(scores, tmp_path, config)
    with pytest.raises(AssertionError):
        experiment.report(scores.iloc[::-1].reset_index(drop=True), tmp_path, config)
