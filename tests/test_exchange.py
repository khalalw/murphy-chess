import chess
import pytest

from blunder_predictor.exchange import exchange_features


@pytest.mark.parametrize("fen,expected", [
    # Nxd4 illegally exposes the white king to the rook on e8.
    ("4r2k/8/8/8/3q4/8/4N3/4K3 w - - 0 1", 0),
    ("7k/8/8/8/3q4/8/4N3/4K3 w - - 0 1", 9),
    # After cxd5, the black e6 pawn can only recapture with the king off e8.
    ("4k3/8/4p3/3q4/2P5/8/8/K3R3 w - - 0 1", 9),
    ("5k2/8/4p3/3q4/2P5/8/8/K3R3 w - - 0 1", 8),
    # Decline losing a queen for a defended pawn.
    ("7k/8/4p3/3p4/2Q5/8/8/K7 w - - 0 1", 0),
    # Rxa7 reveals the second white rook. Without it Black wins the rook back.
    ("r6k/q7/8/8/8/8/R7/R6K w - - 0 1", 9),
    ("r6k/q7/8/8/8/8/R7/7K w - - 0 1", 4),
    # gxh8=Q gains rook plus queen minus pawn. Kxh8 removes the new queen.
    ("k6r/6P1/8/8/8/8/8/K7 w - - 0 1", 13),
    ("6kr/6P1/8/8/8/8/8/K7 w - - 0 1", 4),
    ("k7/6P1/8/8/8/8/8/K7 w - - 0 1", 0),  # Quiet promotion.
    # En passant removes a pawn from d5, but the exchange continues on d6.
    ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", 1),
    ("7k/2p5/8/3pP3/8/8/8/K7 w - d6 0 1", 0),
])
def test_legal_exchanges(config, fen, expected):
    board = chess.Board(fen)
    assert board.is_valid()
    result = exchange_features([fen, board.mirror().fen()], config["positions"]["piece_values"])
    assert result.capture_gain.tolist() == [expected, expected]


def test_turn_and_pass_in_check(config):
    fens = [
        "7k/8/8/3q4/2P5/8/8/K7 w - - 0 1",
        "7k/8/8/3q4/2P5/8/8/K7 b - - 0 1",
        # In check the a2 pawn is attacked after a hypothetical pass. The
        # checking rook can never claim the white king's material value.
        "r3r2k/8/8/8/8/8/P7/4K3 w - - 0 1",
    ]
    result = exchange_features(fens, config["positions"]["piece_values"])
    assert result.opponent_capture_gain.tolist() == [1, 9, 1]
    assert result.capture_gain.tolist() == [9, 1, 0]
