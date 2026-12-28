"""October gate for G-slim using the unrestricted, pre-move Stockfish evaluation."""

import json
import os
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import chance, policy
from .reproduce import ROOT, october_holdout
from .calibration_error import calibration_errors
from .metrics import evaluate
from .models import G_SLIM_FEATURES, boosted
from .range_calibration import write_calibration


def root_scores(folder: Path, chances):
    """Use the unrestricted search at the current FEN, never a candidate move score."""
    result = np.full(len(chances), np.nan)
    for path in [folder / "reused.parquet", *sorted(folder.glob("scores-*.parquet"))]:
        if pq.read_metadata(path).num_rows == 0:
            continue
        part = pd.read_parquet(path, columns=["row_id", "mistake_chance", "best_win_chance"])
        idx = part.row_id.to_numpy()
        if (not part.row_id.is_unique or idx.min() < 0 or idx.max() >= len(result)
                or np.isfinite(result[idx]).any()
                or not np.array_equal(chances[idx], part.mistake_chance)
                or not part.best_win_chance.between(0, 100).all()):
            raise ValueError(f"Inconsistent root score cache in {path.name}")
        result[idx] = part.best_win_chance
    if not np.isfinite(result).all():
        raise ValueError("Missing Stockfish root scores")
    return result


def cached_inputs(data, config, split="train", *, compare=False):
    """Construct the seven inputs from verified caches, preserving the extracted row order."""
    metadata = json.loads((data / f"{split}.json").read_text())
    if any(config[k] != metadata["settings"][k] for k in ("seed", "source", "positions", "full")):
        raise ValueError("Extraction settings do not match the current configuration")
    path = data / f"{split}.parquet"
    inputs = pq.read_table(path, columns=policy.INPUTS)
    key, device, summaries = chance.verified_policy(inputs, data, config)
    _, _, folder = chance._location(data, key, device, config)
    chances = chance.load(inputs, data, config)
    df = pd.DataFrame(summaries, columns=policy.OUTPUTS)
    df["rating"] = inputs["rating"].to_numpy()
    df["mistake_chance"] = chances
    df["win_chance"] = root_scores(folder, chances)
    if compare:
        df["lichess"] = pq.read_table(path, columns=["win_chance"])["win_chance"].to_numpy()
    return df


def october(data, config, *, compare=False):
    inputs = cached_inputs(data, config, compare=compare)
    target = pd.read_parquet(data / "train.parquet", columns=["game_id", "mistake"])
    if target.game_id.nunique() != config["full"]["train"]:
        raise ValueError("Incomplete October sample")
    return pd.concat([inputs, target], axis=1)


def compare_october(frame, config, out):
    train, test = october_holdout(frame, config)
    forecasts = {}
    for name, column in (("Lichess", "lichess"), ("Local", "win_chance")):
        forecasts[name] = boosted(train.assign(win_chance=train[column]),
                                  test.assign(win_chance=test[column]), G_SLIM_FEATURES, config)
    out.mkdir(parents=True, exist_ok=True)
    scores = evaluate(test.mistake, forecasts, test.game_id, resamples=config["report"]["resamples"],
                      seed=config["seed"], difference=("Local", "Lichess"))
    errors = calibration_errors(test, forecasts, config, models=tuple(forecasts))
    scores.to_csv(out / "metrics.csv", index=False)
    errors.to_csv(out / "calibration_error.csv", index=False)
    table = write_calibration(out, test, forecasts, config, models=tuple(forecasts))
    lines = ["# October G-slim input comparison", "",
             f"Training on {len(train):,} positions, scoring {len(test):,} from "
             f"{test.game_id.nunique():,} held-out games. Only the pre-move win chance changes. "
             "Local uses the unrestricted Stockfish search. Both use the same original labels.",
             "", "| Input or difference | Metric | Estimate | Paired draw 95% interval |",
             "|---|---|---:|---:|"]
    for row in scores.itertuples():
        lines.append(f"| {row.model} | {row.metric} | {row.estimate:.6f} | "
                     f"[{row.lower:.6f}, {row.upper:.6f}] |")
    lines.extend(["", "| Cohort | Model or change | ECE in percentage points | 95% interval |",
                  "|---|---|---:|---:|"])
    for row in errors[errors.metric == "ece"].itertuples():
        lines.append(f"| {row.cohort} | {row.model} | {100*row.estimate:.3f} | "
                     f"[{100*row.lower:.3f}, {100*row.upper:.3f}] |")
    print("\n".join(lines))
    (out / "summary.md").write_text("\n".join([*lines, "", table]))
    return float(scores.set_index(["model", "metric"]).loc[("Local - Lichess", "roc_auc"), "estimate"])


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    config = tomllib.loads((ROOT / "config.toml").read_text())
    frame = october(ROOT / "data" / "full", config, compare=True)
    delta = compare_october(frame, config, ROOT / "reports" / "full" / "local")
    if not delta >= -0.003:
        raise SystemExit("Stop. The October ROC AUC gate was not met.")


if __name__ == "__main__":
    main()
