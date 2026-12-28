"""Public CLI and feature construction, using synthetic engines and chess positions."""

from types import SimpleNamespace

import chess
import chess.engine
import numpy as np
import pytest

from murphy import __main__ as cli, frozen, policy, predict


def test_no_history_repeats_current_board_and_defaults_opponent_to_mover():
    board = chess.Board()
    board.push_uci("d2d4")
    row = predict.position(board.fen(en_passant="fen"), 1500)
    assert row == (board.fen(), board.fen(), [], 1500, 1500)
    assert policy.encode(row)[0] == policy._frame(board) * 8


def test_recent_moves_match_extractor_even_when_more_than_seven():
    moves = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1".split()
    board = chess.Board()
    boards = [board.fen()]
    for move in moves:
        board.push_uci(move)
        boards.append(board.fen())
    full = predict.position(board.fen(), 1450, 1750, moves=moves)
    assert full == (board.fen(), boards[2], moves[-8:], 1450, 1750)
    tail = predict.position(board.fen(), 1450, 1750, history_fen=boards[2], moves=moves[2:])
    assert policy.encode(full) == policy.encode(tail)


@pytest.mark.parametrize("options", [
    {"moves": ["e2e4"]}, {"moves": ["e2e5"]}, {"moves": ["0000"]},
    {"history_fen": chess.STARTING_FEN}, {"opponent_rating": -100},
])
def test_invalid_history_or_opponent_rejected_before_loading_engines(options):
    with pytest.raises(ValueError):
        predict.position(chess.STARTING_FEN, 1500, **options)


@pytest.mark.parametrize("fen", [
    "not a FEN", "8/8/8/8/8/8/8/8 w - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "7k/8/6K1/8/8/8/8/7R b - - 0 1",
])
def test_invalid_terminal_and_forced_positions_are_rejected(fen):
    with pytest.raises(ValueError):
        predict.position(fen, 1500)


def test_cli_uses_legal_policy_root_score_and_seven_inputs(monkeypatch, capsys, config):
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    legal = list(policy.encode(predict.position(board.fen(), 1500))[1])
    probabilities = np.array([.51, .45] + [.04 / (len(legal) - 2)] * (len(legal) - 2))
    calls = []

    def maia(row, settings):
        assert row == (board.fen(), chess.STARTING_FEN, ["e2e4", "e7e5"], 1500, 1575)
        assert settings == config["policy"]
        return legal, probabilities

    class Engine:
        id = {"name": "Stockfish 19"}
        async def configure(self, settings):
            assert settings == {"Threads": 1, "Hash": 1}

        async def analyse(self, position, limit, *, root_moves, **kw):
            assert position.fen() == board.fen()
            assert limit.nodes == 5000
            calls.append(root_moves)
            move = root_moves[0] if root_moves else board.parse_uci(legal[0])
            score = chess.engine.Cp(-250 if root_moves else 0)
            return {"pv": [move], "score": chess.engine.PovScore(score, position.turn)}

        async def quit(self):
            calls.append("quit")

    async def start(path):
        return SimpleNamespace(close=lambda: calls.append("close")), Engine()

    def score(model, frame):
        assert set(frame) == set(frozen.FEATURES)
        expected = [1500, 50, .45 / .96, *policy.summarize(probabilities)]
        np.testing.assert_allclose(frame[frozen.FEATURES].iloc[0], expected)
        return [.1234]

    monkeypatch.setattr(predict, "_maia", maia)
    monkeypatch.setattr(predict.shutil, "which", lambda name: name)
    monkeypatch.setattr(chess.engine, "popen_uci", start)
    monkeypatch.setattr(frozen, "load", lambda root, config: {})
    monkeypatch.setattr(frozen, "predict", score)
    cli.main([board.fen(), "--rating", "1500", "--opponent-rating", "1575",
              "--moves", "e2e4 e7e5", "--full-precision"])
    assert calls == [None, [board.parse_uci(legal[1])], "quit", "close"]
    result = capsys.readouterr()
    assert result.out == "Murphy 1 estimates a 12.34% chance of a mistake.\n"
    assert result.err == ""


@pytest.mark.parametrize(("options", "expected"), [
    ([], "61%"),
    (["--full-precision"], "60.65184541505064%"),
])
def test_cli_elephant_trap_with_history(monkeypatch, capsys, options, expected):
    fen = "r1bqkb1r/pppn1ppp/5n2/3p2B1/3P4/2N5/PP2PPPP/R2QKBNR w KQkq - 0 6"
    moves = "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 b8d7 c4d5 e6d5".split()

    def estimate(position, rating, **overrides):
        assert position == fen and rating == 1500
        assert overrides["moves"] == moves
        predict.position(position, rating, **overrides)
        return 0.6065184541505064

    monkeypatch.setattr(cli, "predict", estimate)
    cli.main([fen, "--rating", "1500", "--moves", *moves, *options])
    result = capsys.readouterr()
    assert result.out == f"Murphy 1 estimates a {expected} chance of a mistake.\n"
    assert result.err == ""


def test_cli_without_moves_keeps_note_separate_from_prediction(monkeypatch, capsys):
    monkeypatch.setattr(cli, "predict", lambda *args, **kwargs: 0.36188949465344183)
    cli.main(["r1bqkb1r/pppn1ppp/5n2/3p2B1/3P4/2N5/PP2PPPP/R2QKBNR w KQkq - 0 6", "--rating", "1500"])
    result = capsys.readouterr()
    assert result.out == "Murphy 1 estimates a 36% chance of a mistake.\n"
    assert "--moves" in result.err and "more accurate" in result.err


def test_loader_pins_name_digest_and_inputs(config, tmp_path, monkeypatch):
    inputs = {k: config["experiment"][k] for k in ("coverage", "max_moves", "nodes")}
    inputs["maia_sha256"] = config["policy"]["weights_sha256"]

    def read(path, digest):
        assert path == tmp_path / config["frozen"]["path"]
        assert digest == config["frozen"]["sha256"]
        return {"inputs": inputs}

    monkeypatch.setattr(frozen, "read_model", read)
    assert frozen.load(tmp_path, config) == {"inputs": inputs}
    inputs["maia_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Maia"):
        frozen.load(tmp_path, config)
    inputs["nodes"] += 1
    with pytest.raises(ValueError, match="searches"):
        frozen.load(tmp_path, config)


def test_cli_explains_missing_history_and_reports_missing_stockfish(monkeypatch, capsys):
    with pytest.raises(SystemExit) as help_exit:
        cli.main(["--help"])
    assert help_exit.value.code == 0
    assert "less accurate" in " ".join(capsys.readouterr().out.split())

    monkeypatch.setattr(frozen, "load", lambda root, config: {})
    monkeypatch.setattr(predict.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as missing:
        cli.main([chess.STARTING_FEN, "--rating", "1500"])
    assert missing.value.code == 2
    assert "Install Stockfish 19" in capsys.readouterr().err


def test_wrong_engine_version_rejected_before_search(monkeypatch, config):
    import asyncio

    events = []

    class OlderEngine:
        id = {"name": "Stockfish 16"}

        async def quit(self):
            events.append("quit")

    async def start(path):
        return SimpleNamespace(close=lambda: events.append("close")), OlderEngine()

    monkeypatch.setattr(chess.engine, "popen_uci", start)
    with pytest.raises(ValueError, match="Stockfish 19"):
        asyncio.run(predict._stockfish("stockfish", chess.STARTING_FEN, ["e2e4"], [0.97],
                                       config["experiment"], config["positions"]))
    assert events == ["quit", "close"]


def test_maia_loads_on_cpu_without_exposing_the_download_path(monkeypatch, capsys, config):
    import sys

    model = object()
    row = predict.position(chess.STARTING_FEN, 1500)
    settings = config["policy"]

    def load(directory, spec):
        assert spec == settings
        print("checkpoint path", file=sys.stderr)
        print("loading")
        return SimpleNamespace(model=SimpleNamespace(eval=lambda: model))

    def infer(loaded, device, rows, size):
        assert loaded is model and device == "cpu"
        assert rows == [row] and size == settings["batch_size"]
        yield "legal", "probabilities"

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setattr(policy, "load_engine", load)
    monkeypatch.setattr(policy, "infer", infer)
    assert predict._maia(row, settings) == ("legal", "probabilities")
    assert capsys.readouterr() == ("", "")
