import math
import random

import chess
import chess.engine
import pytest

from blunder_predictor.positions import labels, material, sample_positions, win_chance


def rows(config, moves, **rules):
    return sample_positions(moves, "abcdefgh", {chess.WHITE: 1450, chess.BLACK: 1812}, 180, 3,
                            {**config["positions"], "skip_plies": 0, **rules}, random.Random(1))


def test_white_scores_and_both_movers(config):
    positions = rows(config, """
1. e4 { [%eval 0.00] [%clk 0:03:00] } e5 { [%eval 1.00] [%clk 0:02:59] }
2. Nf3 { [%eval -1.00] [%clk 0:02:55] } Nc6 { [%eval 0.50] [%clk 0:02:48] } *
""")
    white, black = positions
    one = 100 / (1 + math.exp(-0.368208))
    half = 100 / (1 + math.exp(-0.184104))
    assert white["win_chance"] == pytest.approx(one)
    assert white["loss"] == pytest.approx(2 * one - 100)
    assert black["win_chance"] == pytest.approx(one)
    assert black["loss"] == pytest.approx(one + half - 100)
    assert white["mistake"] == black["mistake"] == 1
    assert white["blunder"] == black["blunder"] == 0


@pytest.mark.parametrize("score,white", [("#-4", 0), ("#3", 100)])
def test_mate_is_absolute_and_already_decided_positions_are_skipped(config, score, white):
    moves = ("1. e4 { [%clk 0:02:01] } e5 { [%eval 0.00] [%clk 0:03:00] } "
             "2. Nf3 { [%eval FIRST] [%clk 0:02:00] } Nc6 { [%eval SECOND] } *")
    [row] = rows(config, moves.replace("FIRST", score).replace("SECOND", "0.00"))
    assert row["loss"] == 50 - white
    assert row["blunder"] == (white == 0)
    _, black = rows(config, moves.replace("FIRST", "0.00").replace("SECOND", score))
    assert black["loss"] == white - 50


def test_clamp(config):
    rules = config["positions"]
    for color in [chess.WHITE, chess.BLACK]:
        score = chess.engine.PovScore(chess.engine.Cp(10000), chess.WHITE)
        expected = 100 / (1 + math.exp(-3.68208))
        assert win_chance(score, color, rules) == pytest.approx(expected if color else 100 - expected)


@pytest.mark.parametrize("loss,expected", [
    (-42, (0, 0)), (9.999, (0, 0)), (10, (1, 0)), (19.999, (1, 0)), (20, (1, 1)),
])
def test_inclusive_thresholds(config, loss, expected):
    row = labels(loss, config["positions"])
    assert (row["mistake"], row["blunder"]) == expected


def test_previous_clock_same_player_and_no_lookahead(config):
    start = "1. e4 { White offers draw } { [%clk 0:01:57] } e5 { [%clk 0:02:44] [%eval 0.00] } "
    white, black = rows(config, start + "2. Nf3 { [%eval 0.00] [%clk 0:01:20] } Nc6 { [%eval -0.1] } *")
    assert (white["time_left"], white["rating"], white["ply"]) == (117, 1450, 3)
    assert (black["time_left"], black["rating"], black["ply"]) == (164, 1812, 4)
    assert white["initial_time"] == black["initial_time"] == 180
    assert white["opponent_rating"] == black["rating"] == 1812
    assert black["opponent_rating"] == white["rating"] == 1450
    assert white["opponent_time_left"] == 164
    assert black["opponent_time_left"] == 80
    assert white["move_number"] == black["move_number"] == 2
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    assert white["fen"] == board.fen()
    assert white["legal_moves"] == board.legal_moves.count()
    [different] = rows(config, start + "2. Bc4 { [%eval -3.00] [%clk 0:00:01] } 0-1")
    assert different["blunder"] == 1 and white["mistake"] == 0
    assert white["last_8_moves"] == ["e2e4", "e7e5"]
    assert (white["move_played"], different["move_played"]) == ("g1f3", "f1c4")
    for key in white.keys() - {"loss", "mistake", "blunder", "move_played"}:
        assert white[key] == different[key]


def test_last_eight_plies_include_skipped_moves_and_stop_before_castling(config):
    moves = """
1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. d3 Bc5
5. Nc3 { [%clk 0:02:55] } d6 { [%eval 0.00] [%clk 0:02:50] }
6. O-O { [%eval 0.00] } O-O { [%eval 0.00] } *
"""
    white, black = rows(config, moves, skip_plies=10)
    assert white["last_8_moves"] == [
        "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "b1c3", "d7d6"
    ]
    assert white["move_played"] == "e1g1"
    assert black["last_8_moves"] == white["last_8_moves"][1:] + ["e1g1"]
    assert black["move_played"] == "e8g8"


def test_history_fen_and_last_seven_plies_reconstruct_exact_position(config):
    # Include a skipped opening, a legal en passant square, captures and castling.
    line = "e4 a6 e5 d5 exd6 cxd6 Nf3 Nf6 Be2 e6 O-O Be7 d4 O-O c4 Nc6".split()
    moves = " ".join(f"{san} {{ [%eval 0.0] [%clk 0:02:00] }}" for san in line)
    positions = rows(config, moves, per_game=99)
    board = chess.Board()
    fens = [board.fen()]
    for san in line:
        board.push_san(san)
        fens.append(board.fen())
    assert [row["ply"] for row in positions] == list(range(3, len(line) + 1))
    for row in positions:
        index = row["ply"] - 1
        assert row["history_fen"] == fens[max(0, index - 7)]
        replay = chess.Board(row["history_fen"])
        for uci in row["last_8_moves"][-7:]:
            replay.push_uci(uci)
        assert replay.fen() == row["fen"] == fens[index]


def test_promotion_piece_is_preserved_in_both_move_columns(config):
    moves = """
1. a4 h5 2. a5 h4 3. a6 h3
4. axb7 { [%clk 0:02:51] } hxg2 { [%eval 0.00] [%clk 0:02:52] }
5. bxa8=Q { [%eval 0.00] } gxh1=Q { [%eval 0.00] } *
"""
    white, black = rows(config, moves, skip_plies=8)
    assert white["move_played"] == black["last_8_moves"][-1] == "b7a8q"
    assert black["move_played"] == "g2h1q"


def test_missing_clock_and_missing_previous_eval_are_not_filled(config):
    moves = """
1. e4 { [%eval 0.00] [%clk 0:02:03] } e5 { [%eval 0.00] [%clk 0:02:20] }
2. Nf3 { [%eval 0.00] } Nc6 { [%clk 0:02:16] [%eval 0.0] }
3. Bb5 { [%clk 0:00:42] } a6 { [%eval 0.00] [%clk 0:02:09] }
4. Ba4 { [%eval 0.00] } *
"""
    # Black on ply 6 has no previous eval, White on ply 5 has no previous clock.
    result = rows(config, moves)
    assert [r["ply"] for r in result] == [3, 4, 7]
    # No clock on White's second move. Don't carry forward White's first clock.
    assert result[1]["opponent_time_left"] is None
    full = moves.replace("Bb5 {", "Bb5 { [%eval 0.00]")
    assert [r["ply"] for r in rows(config, full)] == [3, 4, 6, 7]


def test_skip_plies_and_sample_without_replacement(config):
    moves = " ".join(f"{move} {{ [%eval 0.17] [%clk 0:03:00] }}" for move in
                     ("Nf3 Nf6 Ng1 Ng8 " * 8).split())
    result = rows(config, moves, skip_plies=10)
    assert len(result) == len({p["ply"] for p in result}) == 10
    assert min(p["ply"] for p in result) > 10
    assert [p["ply"] for p in result] == random.Random(1).sample(range(11, 33), 10)
    line = ["g1f3", "g8f6", "f3g1", "f6g8"] * 8
    for row in result:
        index = row["ply"] - 1
        assert row["last_8_moves"] == line[index - 8:index]
        assert row["move_played"] == line[index]
    assert result == rows(config, moves, skip_plies=10)
    assert min(p["ply"] for p in rows(config, moves, skip_plies=10, per_game=99)) == 11


def test_material_is_relative_to_side_to_move(config):
    board = chess.Board()
    board.remove_piece_at(chess.A1)
    assert material(board, config["positions"]["piece_values"]) == -5
    board.turn = chess.BLACK
    assert material(board, config["positions"]["piece_values"]) == 5


def test_forced_move_and_extreme_prior_skipped(config):
    moves = ("1. e4 { [%clk 0:05:00] } f6 { [%eval -7.0] [%clk 0:04:41] } "
             "2. Qh5+ { [%eval 1.0] [%clk 0:04:20] } g6 { [%eval -8.0] } *")
    # White has <10% before Qh5+, then Black has only g6.
    assert rows(config, moves) == []
    assert rows(config, moves.replace("-7.0", "7.0")) == []
    [row] = rows(config, moves.replace("-7.0", "0.0"))
    assert row["ply"] == 3
