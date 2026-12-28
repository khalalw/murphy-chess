"""Static exchange evaluation using only a position's pre-move FEN."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import inf

import chess
import pandas as pd


def _best_gain(board, values, square=None, cutoff=inf):
    """Maximize net material on one square. Either side can end the exchange."""
    if square is None:
        # A hypothetical pass in check must never let a king become a target.
        captures = board.generate_legal_captures(to_mask=~board.kings)
    else:
        # Recompute attackers after every capture to reveal x-rays. Let the
        # legal generator handle pins, check evasions and king safety.
        attackers = board.attackers_mask(board.turn, square)
        if not attackers:
            return 0
        captures = board.generate_legal_captures(attackers, chess.BB_SQUARES[square])

    best = 0
    for move in captures:
        # En passant is the only legal capture onto an empty square.
        victim = board.piece_type_at(move.to_square) or chess.PAWN
        gain = values[victim]
        if move.promotion:
            gain += values[move.promotion] - values[chess.PAWN]
        if gain <= best:
            continue
        board.push(move)
        # Stop searching replies once this choice cannot beat the alternative.
        gain -= _best_gain(board, values, move.to_square, gain - best)
        board.pop()
        best = max(best, gain)
        if best >= cutoff:
            break
    return best


def _gains(fen, values):
    board = chess.Board(fen)
    now = _best_gain(board, values)
    board.push(chess.Move.null())  # Switch sides and expire any en passant right.
    return _best_gain(board, values), now


def exchange_features(fens, values, *, workers=1):
    """Return opponent-after-pass and mover capture gains in input order.

    Values are for pawn through queen. Gains exclude quiet promotions and
    include the promotion bonus on captures, even on later recaptures.
    """
    evaluate = partial(_gains, values=(0, *values))
    columns = ["opponent_capture_gain", "capture_gain"]
    if workers == 1:
        return pd.DataFrame.from_records(map(evaluate, fens), columns=columns)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame.from_records(pool.map(evaluate, fens, chunksize=256), columns=columns)
