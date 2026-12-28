"""Run a pilot or the full experiment. Both use disjoint output directories."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import tomllib

from .source import stream_split, verify_pilot_ids

ROOT = Path(__file__).resolve().parents[1]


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
    if not {"initial_time", "opponent_time_left"}.issubset(frame.columns):
        raise ValueError("Missing clock columns. Rerun without --reuse.")
    ids = set(frame.game_id)
    if len(ids) != config[mode][split]:
        raise ValueError(f"Unexpected {mode} {split} game count")
    if split == "test":
        if mode == "pilot":
            verify_pilot_ids(ids, config)
        elif ids.intersection(excluded):
            raise ValueError("Full test set contains pilot games")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("--reuse", action="store_true", help="Use previously extracted Parquet files")
    args = parser.parse_args()
    mode = args.mode
    start = perf_counter()
    config = tomllib.loads((ROOT / "config.toml").read_text())
    data, out = ROOT / "data" / mode, ROOT / "reports" / mode
    data.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import pandas as pd

    from .metrics import evaluate
    from .models import predict
    from .report import write_report

    frames = {}
    stats = {}
    excluded = pilot_exclusions(config, offline=args.reuse) if mode == "full" else frozenset()
    settings = {key: config[key] for key in ("seed", "source", "positions", mode)}
    for split in ("train", "test"):
        path = data / f"{split}.parquet"
        meta = path.with_suffix(".json")
        if args.reuse:
            saved = json.loads(meta.read_text())
            if settings != saved["settings"]:
                raise ValueError(f"Extraction settings changed. Rerun {mode} without --reuse.")
            frames[split] = pd.read_parquet(path)
            info = saved["stats"]
        else:
            print(f"Streaming {config['source'][split]} …", flush=True)
            then = perf_counter()
            rows, info = stream_split(split, mode, config,
                                      exclude_ids=excluded if split == "test" else frozenset())
            frames[split] = pd.DataFrame.from_records(rows)
            del rows
        validate_split(frames[split], split, mode, config, excluded)
        if not args.reuse:
            frames[split].to_parquet(path, index=False)
            info["seconds"] = round(perf_counter() - then, 3)
            meta.write_text(json.dumps(dict(settings=settings, stats=info), indent=2))
        stats[split] = info
        print(f"{split}  {info['games']:,} games, {info['positions']:,} positions, "
              f"{info['compressed_bytes_read'] / 1024**2:.2f} MiB, "
              f"{info['seconds']:.2f}s extraction", flush=True)

    train, test = frames["train"], frames["test"]
    if set(train.game_id).intersection(test.game_id):
        raise ValueError("Train and test games overlap")
    then = perf_counter()
    forecasts = predict(train, test, config)
    stats["model_seconds"] = round(perf_counter() - then, 3)
    then = perf_counter()
    metrics = evaluate(test.mistake, forecasts, test.game_id,
                       resamples=config["report"]["resamples"], seed=config["seed"],
                       difference=("D", "C+"))
    stats["scoring_seconds"] = round(perf_counter() - then, 3)
    write_report(out, train, test, forecasts, metrics, config)
    stats["elapsed_seconds"] = round(perf_counter() - start, 3)
    stats["reuse"] = args.reuse
    log = "replay.json" if args.reuse else "run.json"
    (out / log).write_text(json.dumps(stats, indent=2))
    print(f"Elapsed {stats['elapsed_seconds']:.2f}s. Report saved in {out}")


if __name__ == "__main__":
    main()
