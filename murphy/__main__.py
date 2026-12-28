"""Predict the next move's mistake probability in a single position."""

import argparse
from decimal import Decimal
import sys

import chess.engine

from .predict import predict


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m murphy", allow_abbrev=False,
        description="Murphy 1 estimates the probability of a mistake by the side to move.",
        epilog="Leaving out recent moves makes predictions less accurate. Without history, "
               "Maia sees eight copies of the current position.",
    )
    parser.add_argument("fen", metavar="FEN", help="current position in quotes")
    parser.add_argument("--rating", required=True, type=int, help="mover's Lichess rating")
    parser.add_argument("--opponent-rating", type=int, help="defaults to the mover's rating")
    parser.add_argument("--history-fen", help="position before the supplied moves "
                        "(defaults to the standard starting position)")
    parser.add_argument("--moves", nargs="+", metavar="UCI", help="legal moves in UCI notation "
                        "leading to FEN, oldest first. Maia uses the final seven plies.")
    parser.add_argument("--full-precision", action="store_true",
                        help="show the full percentage instead of rounding to a whole percent")
    args = parser.parse_args(argv)
    moves = " ".join(args.moves or ()).split()
    if args.moves and not moves:
        parser.error("--moves needs at least one UCI move")
    try:
        p = predict(args.fen, args.rating, opponent_rating=args.opponent_rating,
                    history_fen=args.history_fen, moves=moves)
    except (ValueError, OSError, chess.engine.EngineError) as exc:
        parser.error(str(exc))
    if not moves:
        print("Note: Include recent moves with --moves for a more accurate estimate.", file=sys.stderr)
    percent = f"{Decimal(str(p)):%}" if args.full_precision else f"{p:.0%}"
    print(f"Murphy 1 estimates a {percent} chance of a mistake.")


if __name__ == "__main__":
    main()
