"""Test probability and Stockfish logic without requiring the Stockfish binary."""

import asyncio

import chess
import chess.engine
import numpy as np
import pytest

from blunder_predictor import search


def test_shortlist_is_the_shortest_prefix_reaching_coverage():
    order = ["c", "d", "b", "a"]
    moves, weights = search.shortlist(order, np.array([0.03, 0.02, 0.25, 0.70]), 0.95, 8)
    assert moves == ["a", "b"]
    assert weights == [0.7, 0.25]
    # Include the move that crosses 95%, even when it dominates the distribution.
    assert search.shortlist(["a", "b"], [0.97, 0.03], 0.95, 8) == (["a"], [0.97])


def test_shortlist_breaks_ties_in_legal_order_and_caps_at_eight():
    moves, weights = search.shortlist(list("abcdefghij"), [0.1] * 10, 0.95, 8)
    assert moves == list("abcdefgh")
    assert sum(weights) == pytest.approx(0.8)


def test_chance_renormalizes_covered_mass_and_uses_inclusive_threshold(config):
    # A forced root can score above the unrestricted search at a finite node limit.
    assert search.chance(50, [40, 40.01, 53, 0], [0.4, 0.2, 0.1, 0.1],
                         config["positions"]) == pytest.approx(0.5 / 0.8)
    assert search.chance(50, [50], [0.97], config["positions"]) == 0
    assert search.chance(70, [0, 60], [0.7, 0.2], config["positions"]) == 1


@pytest.mark.parametrize("side", [chess.WHITE, chess.BLACK])
def test_score_uses_root_perspective_same_budget_and_fresh_game_for_every_search(config, side):
    board = chess.Board()
    board.turn = side
    best, loss, mate = list(board.legal_moves)[:3]
    calls = []

    class Fake:
        async def analyse(self, position, limit, *, game, root_moves, info):
            assert position.fen() == board.fen()
            assert limit == chess.engine.Limit(nodes=5000)
            assert game not in [token for token, _ in calls]
            calls.append((game, root_moves))
            if root_moves is None:
                move, score = best, chess.engine.Cp(100)
            elif root_moves == [loss]:
                move, score = loss, chess.engine.Cp(-100)
            else:
                assert root_moves == [mate]
                move, score = mate, chess.engine.Mate(-3)
            return {"pv": [move], "score": chess.engine.PovScore(score, side)}

    rules = config["positions"]
    result = asyncio.run(search.score(Fake(), board.fen(), [m.uci() for m in (loss, best, mate)],
                                      [0.4, 0.3, 0.2], 5000, rules))
    assert [root for _, root in calls] == [None, [loss], [mate]]
    assert result["best_move"] == best.uci()
    assert result["candidate_scores"][0] < 50 < result["best_win_chance"]
    assert result["candidate_scores"][1] == result["best_win_chance"]
    assert result["candidate_scores"][2] == 0
    assert result["mistake_chance"] == pytest.approx(0.6 / 0.9)


def test_best_outside_shortlist_does_not_add_any_probability(config):
    class Fake:
        async def analyse(self, board, limit, *, root_moves, **kwargs):
            move = board.parse_uci("d2d4") if root_moves is None else root_moves[0]
            score = chess.engine.Cp(0) if root_moves is None else chess.engine.Mate(-1)
            return {"pv": [move], "score": chess.engine.PovScore(score, board.turn)}

    result = asyncio.run(search.score(Fake(), chess.STARTING_FEN, ["e2e4"], [0.98], 100,
                                      config["positions"]))
    assert result["mistake_chance"] == 1
