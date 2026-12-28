"""Validate on October games by default. Reserve November for the final evaluation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
import tomllib

from .source import stream_split, verify_pilot_ids

ROOT = Path(__file__).resolve().parents[1]


def october_holdout(october, config):
    """Assign by game ID, independently of row order, sampling RNG and dataset size."""
    seed = config["seed"]
    cutoff = int(config["validation_fraction"] * 2**64)
    held_out = {
        game_id for game_id in october.game_id.unique()
        if int.from_bytes(sha256(f"{seed}:{game_id}".encode()).digest()[:8]) < cutoff
    }
    mask = october.game_id.isin(held_out)
    if not mask.any() or mask.all():
        raise ValueError("October must have games in both training and validation")
    return october.loc[~mask], october.loc[mask]


def pilot_exclusions(config, *, offline=False):
    """Reconstruct the exclusion set on a fresh clone if local data is absent."""
    import pandas as pd

    path = ROOT / "data" / "pilot" / "test.parquet"
    if path.exists():
        ids = pd.read_parquet(path, columns=["game_id"]).game_id
    elif offline:
        raise ValueError("Checking exclusions offline requires the pilot test Parquet file")
    else:
        rows, _ = stream_split("test", "pilot", config)
        ids = (row["game_id"] for row in rows)
    return verify_pilot_ids(ids, config)


def validate_split(frame, split, mode, config, excluded):
    required = {"initial_time", "opponent_time_left", "last_8_moves", "history_fen", "opponent_rating"}
    if not required.issubset(frame.columns):
        raise ValueError("Missing clock or move columns. Rerun without --reuse.")
    ids = set(frame.game_id)
    if len(ids) != config[mode][split]:
        raise ValueError(f"Unexpected {mode} {split} game count")
    if split == "test":
        if mode == "pilot":
            verify_pilot_ids(ids, config)
        elif ids.intersection(excluded):
            raise ValueError("Full test set contains pilot games")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="full", choices=["pilot", "full"])
    parser.add_argument("--reuse", action="store_true", help="Use previously extracted Parquet files")
    parser.add_argument("--through", choices=("D", "E", "F", "G", "G-lite", "G-slim"), default=None,
                        help="Last model to include. Models beyond D require full mode.")
    parser.add_argument("--final", action="store_true",
                        help="Score the frozen Murphy 1 JSON once on November (full only)")
    args = parser.parse_args(argv)
    if args.final and args.mode != "full":
        parser.error("--final requires full. The November pilot games are retired.")
    if args.final and args.through not in (None, "G-slim"):
        parser.error("The final evaluation is fixed to the saved Murphy 1 model")
    args.through = args.through or "D"
    if args.through != "D" and args.mode != "full":
        parser.error("Models beyond D require full mode")
    mode = args.mode
    phase = "final" if args.final else "validation"
    start = perf_counter()
    config = tomllib.loads((ROOT / "config.toml").read_text())
    data, out = ROOT / "data" / mode, ROOT / "reports" / mode / phase
    data.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    if args.final:
        from .final_eval import run

        return run(ROOT, config, data, out, offline=args.reuse)

    import pandas as pd
    import pyarrow.parquet as pq

    from .metrics import evaluate
    from .models import FEATURES, predict
    from .report import write_report

    stats = {"phase": phase, "through": args.through}
    settings = {key: config[key] for key in ("seed", "source", "positions", mode)}
    path = data / "train.parquet"
    meta = path.with_suffix(".json")
    if args.reuse:
        saved = json.loads(meta.read_text())
        if settings != saved["settings"]:
            raise ValueError(f"Extraction settings changed for {path}. Refresh this split first.")
        columns = [c for c in pq.read_schema(path).names if c != "move_played"]
        frame = pd.read_parquet(path, columns=columns)
        info = saved["stats"]
    else:
        print(f"Streaming {config['source']['train']} …", flush=True)
        then = perf_counter()
        rows, info = stream_split("train", mode, config)
        frame = pd.DataFrame.from_records(rows)
        del rows
    validate_split(frame, "train", mode, config, frozenset())
    if not args.reuse:
        frame.to_parquet(path, index=False)
        frame = frame.drop(columns="move_played", errors="ignore")
        info["seconds"] = round(perf_counter() - then, 3)
        meta.write_text(json.dumps(dict(settings=settings, stats=info), indent=2))
    stats["train"] = info
    print(f"train  {info['games']:,} games, {info['positions']:,} positions, "
          f"{info['compressed_bytes_read'] / 1024**2:.2f} MiB, "
          f"{info['seconds']:.2f}s extraction", flush=True)

    if args.through != "D":
        from .features import extend

        frame = extend(frame, data, config, args.through, split="train")
    train, test = october_holdout(frame, config)
    stats["validation_fraction"] = config["validation_fraction"]
    stats["fit_games"] = train.game_id.nunique()
    stats["evaluation_games"] = test.game_id.nunique()
    if set(train.game_id).intersection(test.game_id):
        raise ValueError("Train and test games overlap")
    then = perf_counter()
    inputs = FEATURES[args.through]
    forecasts = predict(train[[*inputs, "mistake"]], test[inputs], config, through=args.through)
    stats["model_seconds"] = round(perf_counter() - then, 3)
    then = perf_counter()
    steps = [("D", "C+"), ("E", "D"), ("F", "E"), ("G", "F"), ("G-lite", "G"),
             ("G-slim", "G-lite")]
    pairs = [(new, old) for new, old in steps if new in forecasts]
    metrics = evaluate(test.mistake, forecasts, test.game_id,
                       resamples=config["report"]["resamples"], seed=config["seed"],
                       differences=pairs)
    stats["scoring_seconds"] = round(perf_counter() - then, 3)
    write_report(out, train, test, forecasts, metrics, config, final=args.final)
    stats["elapsed_seconds"] = round(perf_counter() - start, 3)
    stats["reuse"] = args.reuse
    log = "replay.json" if args.reuse else "run.json"
    (out / log).write_text(json.dumps(stats, indent=2))
    print(f"Elapsed {stats['elapsed_seconds']:.2f}s. Report saved in {out}")


if __name__ == "__main__":
    main()
