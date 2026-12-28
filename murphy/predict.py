"""Murphy 1 inference from a pre-move FEN, player ratings and optional history."""

import asyncio
from contextlib import AsyncExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import tomllib

import chess
import chess.engine
import pandas as pd

from . import frozen, policy, search

ROOT = Path(__file__).resolve().parents[1]


def _board(fen):
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("Expected a valid standard chess position")
    return board


def position(fen, rating, opponent_rating=None, *, history_fen=None, moves=()):
    """Replay a history ending at the current FEN and build the extractor's Maia input."""
    opponent = rating if opponent_rating is None else opponent_rating
    if any(type(r) is not int or r <= 0 for r in (rating, opponent)):
        raise ValueError("Both ratings must be positive integers")
    current = _board(fen)
    if current.is_game_over() or current.legal_moves.count() < 2:
        raise ValueError("Supply an ongoing position with at least two legal moves")
    if not moves:
        if history_fen is not None:
            raise ValueError("--history-fen requires --moves")
        return current.fen(), current.fen(), [], rating, opponent

    replay = _board(chess.STARTING_FEN if history_fen is None else history_fen)
    for uci in moves:
        move = replay.parse_uci(uci)
        if not move:
            raise ValueError("Null moves cannot appear in game history")
        replay.push(move)
    if replay.fen() != current.fen():
        raise ValueError("The supplied history must reproduce the current FEN, including its counters")
    recent = [m.uci() for m in replay.move_stack[-8:]]
    for _ in range(min(7, len(recent))):
        replay.pop()
    return current.fen(), replay.fen(), recent, rating, opponent


def _maia(row, settings):
    import torch

    torch.set_num_threads(1)
    # Upstream logs include a machine-specific checkpoint path.
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        model = policy.load_engine(ROOT / ".cache" / "maia", settings).model.eval()
    return next(policy.infer(model, "cpu", [row], settings["batch_size"]))


async def _stockfish(executable, fen, moves, weights, settings, rules):
    async with AsyncExitStack() as stack:
        transport, engine = await chess.engine.popen_uci(executable)
        stack.callback(transport.close)
        stack.push_async_callback(engine.quit)
        if engine.id.get("name") != "Stockfish 19":
            raise ValueError("Murphy 1 requires Stockfish 19. Check experiment.engine in config.toml.")
        await engine.configure({"Threads": 1, "Hash": settings["hash_mib"]})
        return await search.score(engine, fen, moves, weights, settings["nodes"], rules)


def predict(fen, rating, opponent_rating=None, *, history_fen=None, moves=()):
    """Return the probability of losing at least ten points of win chance on the next move."""
    row = position(fen, rating, opponent_rating, history_fen=history_fen, moves=moves)
    config = tomllib.loads((ROOT / "config.toml").read_text())
    model = frozen.load(ROOT, config)
    settings = config["experiment"]
    executable = shutil.which(settings["engine"])
    if executable is None:
        raise FileNotFoundError("Install Stockfish 19 and put stockfish on PATH")
    legal, probabilities = _maia(row, config["policy"])
    summaries = policy.summarize(probabilities)
    candidates, weights = search.shortlist(legal, probabilities, settings["coverage"], settings["max_moves"])
    scores = asyncio.run(_stockfish(executable, row[0], candidates, weights, settings, config["positions"]))
    inputs = dict(zip(policy.OUTPUTS, summaries, strict=True))
    inputs.update(rating=rating, win_chance=scores["best_win_chance"], mistake_chance=scores["mistake_chance"])
    return float(frozen.predict(model, pd.DataFrame([inputs]))[0])
