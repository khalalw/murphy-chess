"""Local Stockfish scoring for independently predicted, legal candidate moves."""

import asyncio
from contextlib import AsyncExitStack

import chess
import chess.engine
import numpy as np

from .positions import labels, win_chance


def shortlist(moves, probabilities, coverage, max_moves):
    """Keep the smallest descending prefix reaching coverage, subject to a hard cap."""
    names = list(moves)
    order = np.argsort(-np.asarray(probabilities), kind="stable")[:max_moves]
    chosen, weights = [], []
    for i in order:
        chosen.append(names[i])
        weights.append(float(probabilities[i]))
        if sum(weights) >= coverage:
            break
    return chosen, weights


def chance(best, scores, weights, rules):
    """Normalize by retained Maia mass, including any mass on the best move."""
    mistakes = [labels(best - score, rules)["mistake"] for score in scores]
    return sum(p * m for p, m in zip(weights, mistakes, strict=True)) / sum(weights)


async def score(engine, fen, moves, weights, nodes, rules):
    board = chess.Board(fen)
    limit = chess.engine.Limit(nodes=nodes)
    # A distinct game token sends ucinewgame before each go, clearing search
    # state. All searches start from the same FEN and use the same node budget.
    async def search(root=None):
        result = await engine.analyse(
            board, limit, game=object(), root_moves=root,
            info=chess.engine.INFO_SCORE | chess.engine.INFO_PV,
        )
        return result["pv"][0], win_chance(result["score"], board.turn, rules)

    best_move, best = await search()
    scores = []
    for name in moves:
        candidate = board.parse_uci(name)
        if candidate == best_move:
            scores.append(best)
        else:
            move, value = await search([candidate])
            if move != candidate:
                raise ValueError("Stockfish did not search the requested root move")
            scores.append(value)
    return dict(best_move=best_move.uci(), best_win_chance=best, candidate_scores=scores,
                mistake_chance=chance(best, scores, weights, rules))


async def evaluate_chunks(executable, settings, rules, chunks, save):
    """One single-threaded engine per worker. Keep completed chunks on interruption."""
    async with AsyncExitStack() as stack:
        engines = []
        for _ in range(settings["workers"]):
            transport, engine = await chess.engine.popen_uci(executable)
            stack.callback(transport.close)
            stack.push_async_callback(engine.quit)
            await engine.configure({"Threads": 1, "Hash": settings["hash_mib"]})
            engines.append(engine)
        print(f"{engines[0].id['name']}, {len(engines)} workers, {settings['nodes']} nodes",
              flush=True)

        for path, frame in chunks:
            tasks = iter(enumerate(frame[["fen", "moves", "probabilities"]].itertuples(index=False)))
            results = [None] * len(frame)

            async def worker(engine):
                for i, row in tasks:
                    results[i] = await score(engine, *row, settings["nodes"], rules)

            async with asyncio.TaskGroup() as group:
                for engine in engines:
                    group.create_task(worker(engine))
            save(path, frame, results, engines[0].id["name"])
