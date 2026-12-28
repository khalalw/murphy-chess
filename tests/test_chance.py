"""Exercise full-cache orchestration on synthetic boards without running a chess engine."""

import json

import chess
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from blunder_predictor import chance, policy


@pytest.fixture
def tiny(tmp_path, monkeypatch, config):
    """Nine synthetic positions, including an outcome column that must stay on disk."""
    config["experiment"]["chunk_size"] = 2
    config["policy"]["chunk_size"] = 5
    frame = pd.DataFrame({
        "fen": chess.STARTING_FEN, "history_fen": chess.STARTING_FEN, "last_8_moves": [[]] * 9,
        "rating": np.arange(1300, 1309), "opponent_rating": 1475,
        "move_played": "forbidden", "mistake": 1,
    })
    path = tmp_path / "train.parquet"
    frame.to_parquet(path, index=False)
    table = pq.read_table(path, columns=policy.INPUTS)
    settings = config["policy"]
    key = policy.cache_key(table, settings)
    folder = tmp_path / "policy" / key
    folder.mkdir(parents=True)
    check = {"passed": True, "positions": settings["reference_positions"]}
    chance._atomic_json(folder / "benchmark.json", {"device": "cpu", "checks": {"cpu": check}})
    p = np.linspace(0.51, 0.75, len(frame))
    reference = np.column_stack([p, 2 * p - 1, -p*np.log(p)-(1-p)*np.log(1-p), np.full(len(p), 2)])
    for i in (0, 5):
        np.save(folder / f"{i:07d}.npy", reference[i:i+5])
    executable = tmp_path / "engine"
    executable.write_bytes(b"synthetic engine")
    monkeypatch.setattr(chance.experiment.shutil, "which", lambda _: str(executable))
    _, _, folder = chance._location(tmp_path, key, "cpu", config)
    predictions = pd.DataFrame({
        "row_id": np.arange(len(p)), "moves": [["e2e4", "d2d4"]] * len(p),
        "probabilities": [[v, 1-v] for v in p], "covered": 1.0,
    })
    for i in (0, 5):
        chance.experiment.save_parquet(predictions.iloc[i:i+5], folder / f"moves-{i:07d}.parquet")
    return table, predictions, folder, p


def _results(size):
    # The most likely move loses exactly ten percentage points.
    return [dict(best_move="d2d4", best_win_chance=60, candidate_scores=[50, 60])] * size


def test_resume_only_missing_batches_and_restore_order(tiny, config, tmp_path, monkeypatch):
    table, predictions, folder, expected = tiny
    # Previously computed positions interleaved throughout both policy batches.
    part = predictions.iloc[[7, 1]].copy()
    for key, val in _results(1)[0].items():
        part[key] = [val] * len(part)
    part["mistake_chance"] = expected[part.row_id]
    chance.experiment.save_parquet(part, folder / "reused.parquet")
    read = pq.read_table

    def guarded(path, *, columns, **kwargs):
        if not kwargs:
            assert path == tmp_path / "train.parquet" and columns == policy.INPUTS
        return read(path, columns=columns, **kwargs)

    monkeypatch.setattr(chance.pq, "read_table", guarded)
    searches = []

    async def fake_engine(executable, settings, rules, chunks, save):
        for path, frame in chunks:
            assert len(frame) <= 2
            assert set(frame) == {"fen", "row_id", "moves", "probabilities", "covered"}
            results = _results(len(frame))
            for i, record in enumerate(results):
                results[i] = dict(record, mistake_chance=frame.probabilities.iloc[i][0])
            searches.extend(frame.row_id)
            save(path, frame, results, "Mock")
            if len(searches) == 2:
                raise InterruptedError

    monkeypatch.setattr(chance.search, "evaluate_chunks", fake_engine)
    with pytest.raises(InterruptedError):
        chance.prepare(tmp_path, config, "train")
    assert searches == [0, 2]
    with pytest.raises(ValueError, match="Missing mistake chance"):
        chance.load(table, tmp_path, config)
    chance.prepare(tmp_path, config, "train")
    chance.prepare(tmp_path, config, "train")
    assert searches == [0, 2, 3, 4, 5, 6, 8]
    np.testing.assert_array_equal(chance.load(table, tmp_path, config), expected)
    info = json.loads((folder / "complete.json").read_text())
    assert (info["rows"], info["reused"]) == (9, 2)
    for changed in (table.take(list(reversed(range(9)))),
                    table.set_column(3, "rating", pa.array([1550] * len(table)))):
        with pytest.raises((FileNotFoundError, ValueError)):
            chance.load(changed, tmp_path, config)
    config["experiment"]["nodes"] += 1
    with pytest.raises(ValueError, match="Missing mistake chance"):
        chance.load(table, tmp_path, config)
    config["experiment"]["nodes"] -= 1
    (folder / "chance.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        chance.load(table, tmp_path, config)


def test_assembly_rejects_missing_or_duplicate_rows(tiny, config, tmp_path):
    table, frame, folder, expected = tiny
    _, _, ref = chance.verified_policy(table, tmp_path, config)
    empty = chance._sample(tmp_path, config, folder, "train")
    assert empty.empty
    with pytest.raises(ValueError, match="Incomplete scores"):
        chance._collect(folder, ref, config, empty)
    duplicates = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        chance._collect(folder, ref, config, duplicates)


def test_refuse_unverified_maia_when_building_features(tiny, config, tmp_path):
    table, *_ = tiny
    key = policy.cache_key(table, config["policy"])
    folder = tmp_path / "policy" / key
    check = {"passed": False, "positions": 200}
    chance._atomic_json(folder / "benchmark.json", {"device": "cpu", "checks": {"cpu": check}})
    with pytest.raises(ValueError, match="comparison failed"):
        chance.prepare(tmp_path, config, "train")


def test_build_fresh_verified_policy_and_shortlists(tmp_path, config, monkeypatch):
    """A new split must have its own verified policy before Stockfish can run."""
    from types import SimpleNamespace

    settings = config["policy"]
    settings.update(chunk_size=3, reference_positions=2, benchmark_positions=4)
    frame = pd.DataFrame({
        "fen": chess.STARTING_FEN, "history_fen": chess.STARTING_FEN,
        "last_8_moves": [[]] * 7, "rating": np.arange(7) + 1380, "opponent_rating": 1520,
        "move_played": "forbidden", "mistake": 1,
    })
    frame.to_parquet(tmp_path / "train.parquet", index=False)
    order = []
    probs = np.array([0.7, 0.26, 0.04])
    summary = policy.summarize(probs)

    def benchmark(rows, total, assets, config):
        assert len(rows) == 4 and total == len(frame)
        assert all(len(row) == 5 for row in rows)
        order.append("verify")
        return dict(device="cpu", checks={"cpu": {"passed": True, "positions": 2}})

    def compute(table, folder, assets, settings, stats):
        assert table.column_names == policy.INPUTS and stats["checks"]["cpu"]["passed"]
        order.append("compute")
        for i in range(0, len(table), 3):
            np.save(folder / f"{i:07d}.npy", np.tile(summary, (min(3, len(table) - i), 1)))

    def infer(model, device, rows, batch_size, pool):
        for row in rows:
            assert len(row) == 5
            order.append(row[3])
            yield ["e2e4", "d2d4", "c2c4"], probs

    class MockModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(policy, "benchmark", benchmark)
    monkeypatch.setattr(policy, "compute", compute)
    monkeypatch.setattr(policy, "load_engine", lambda *_: SimpleNamespace(model=MockModel()))
    monkeypatch.setattr(policy, "infer", infer)
    chance.prepare(tmp_path, config, "train", policy_only=True)
    table = pq.read_table(tmp_path / "train.parquet", columns=policy.INPUTS)
    _, device, reference = chance.verified_policy(table, tmp_path, config)
    for _ in range(2):
        chance._shortlists(table, reference, tmp_path, device, config)
    assert order == ["verify", "compute", *frame.rating]
    files = sorted(tmp_path.glob("moves-*.parquet"))
    assert len(files) == 3
    records = pd.concat([pd.read_parquet(path) for path in files])
    assert list(records.row_id) == list(range(len(table)))
    assert all(list(moves) == ["e2e4", "d2d4"] for moves in records.moves)
    np.testing.assert_allclose(records.covered, 0.96)
