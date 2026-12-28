"""Extract features from the pre-move board and labels from adjacent evaluations."""

import io
import math
import random

import chess
import chess.engine
import chess.pgn


def win_chance(score: chess.engine.PovScore, mover: chess.Color, rules: dict) -> float:
    """Both calls for a move use the same mover, even when the turn changes."""
    relative = score.pov(mover)
    if relative.is_mate():
        return 100.0 if relative > chess.engine.Cp(0) else 0.0
    limit = rules["cp_limit"]
    cp = max(-limit, min(limit, relative.score()))
    return 100 / (1 + math.exp(-rules["slope"] * cp))


def labels(loss: float, rules: dict) -> dict:
    return {
        "loss": loss,
        "mistake": int(loss >= rules["mistake"]),
        "blunder": int(loss >= rules["blunder"]),
    }


def material(board: chess.Board, values: list[int]) -> int:
    def total(color):
        return sum(value * board.pieces_mask(piece, color).bit_count()
                   for piece, value in enumerate(values, start=chess.PAWN))

    return total(board.turn) - total(not board.turn)


def sample_positions(
    movetext: str,
    game_id: str,
    ratings: dict[chess.Color, int],
    initial_time: int,
    increment: int,
    rules: dict,
    rng: random.Random,
) -> list[dict]:
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None or game.errors:
        return []

    board = game.board()
    clocks = {chess.WHITE: None, chess.BLACK: None}
    previous = None
    candidates = []
    # Keep pre-move snapshots even on skipped plies, but serialize only sampled rows.
    boards = []
    for ply, node in enumerate(game.mainline(), start=1):
        boards.append(board.copy(stack=False))
        mover = board.turn
        time_left = clocks[mover]
        # The current annotation supplies the target only. Missing annotations
        # break the chain, so an old score or clock can never fill a gap.
        current = node.eval()
        if (ply > rules["skip_plies"] and time_left is not None
                and previous is not None and current is not None):
            before = win_chance(previous, mover, rules)
            if rules["min_win_chance"] <= before <= rules["max_win_chance"]:
                legal = board.legal_moves.count()
                if legal > 1:
                    loss = before - win_chance(current, mover, rules)
                    candidates.append((boards[-1], time_left, clocks[not mover],
                                       before, legal, loss))

        clocks[mover] = node.clock()
        previous = current
        board.push(node.move)

    if len(candidates) > rules["per_game"]:
        candidates = rng.sample(candidates, rules["per_game"])
    # The complete main line includes skipped and unsampled plies. A pre-move
    # board's ply count is the exclusive end of its history in this list.
    moves = [move.uci() for move in board.move_stack]
    return [
        {
            "game_id": game_id,
            "ply": pos.ply() + 1,
            "fen": pos.fen(),
            "history_fen": boards[max(0, pos.ply() - 7)].fen(),
            "last_8_moves": moves[max(0, pos.ply() - 8):pos.ply()],
            "move_played": moves[pos.ply()],
            "rating": ratings[pos.turn],
            "opponent_rating": ratings[not pos.turn],
            "time_left": seconds,
            "initial_time": initial_time,
            "opponent_time_left": opponent_seconds,
            "increment": increment,
            "move_number": pos.fullmove_number,
            "win_chance": before,
            "legal_moves": legal,
            "material": material(pos, rules["piece_values"]),
            "in_check": pos.is_check(),
            **labels(loss, rules),
        }
        for pos, seconds, opponent_seconds, before, legal, loss in candidates
    ]
