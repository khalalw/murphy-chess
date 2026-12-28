"""October-only follow-up on probability mass excluded by the move shortlist."""

import json
import os
import tomllib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import chance, features, models, policy
from .__main__ import ROOT, october_holdout
from .interaction import interaction
from .metrics import decile_intervals, evaluate

EXTRA = "G + unscored"


def unscored(folder, chances):
    """Use the probabilities from the actual searches, including the earlier sample."""
    result = np.full(len(chances), np.nan)
    for path in [folder / "reused.parquet", *sorted(folder.glob("scores-*.parquet"))]:
        if pq.read_metadata(path).num_rows == 0:
            continue
        part = pd.read_parquet(path, columns=["row_id", "covered", "mistake_chance"])
        idx = part.row_id.to_numpy()
        covered = part.covered.to_numpy()
        if (idx.min() < 0 or idx.max() >= len(result) or not part.row_id.is_unique
                or np.isfinite(result[idx]).any() or not np.array_equal(chances[idx], part.mistake_chance)
                or not ((covered > 0) & (covered <= 1 + 1e-10)).all()):
            raise ValueError(f"Inconsistent coverage cache in {path.name}")
        result[idx] = np.maximum(0, 1 - covered)
    if not np.isfinite(result).all():
        raise ValueError("Coverage is incomplete. Finish the October run first.")
    return result


def coverage_by_rating(test, config):
    """Summarize the held-out mass thresholds, with equality excluded."""
    bands = models.band(test.rating, config["model"]["rating_cuts"])
    rows = []
    for label, idx in test.groupby(bands, observed=True).indices.items():
        missing = test.unscored_probability.to_numpy()[idx]
        # Compare on the original covered scale, so a stored 0.95 does not
        # count as strictly above 5% missing due to floating-point subtraction.
        rates = [(1 - missing < 1 - t).mean() for t in (0.05, 0.10, 0.20)]
        rows.append([label, len(idx), missing.mean(), *rates])
    return pd.DataFrame(rows, columns=["band", "n", "mean_unscored", "above_5", "above_10", "above_20"])


def predictions(train, test, config):
    """Run the extra feature test with the same training games and hyperparameters."""
    inputs = {"F": models.F_FEATURES, "G": models.G_FEATURES, "G-lite": models.G_LITE_FEATURES,
              EXTRA: [*models.G_FEATURES, "unscored_probability"]}
    return {name: models.boosted(train, test, columns, config) for name, columns in inputs.items()}


def analyze(october, config, out):
    from .range_calibration import write_calibration

    train, test = october_holdout(october, config)
    forecasts = predictions(train, test, config)
    out.mkdir(parents=True, exist_ok=True)
    bands = coverage_by_rating(test, config)
    bands.to_csv(out / "coverage.csv", index=False)
    gain = interaction(test, forecasts, config)
    gain.to_csv(out / "interaction.csv", index=False)
    pair = {name: forecasts[name] for name in ("G", EXTRA)}
    options = dict(resamples=config["report"]["resamples"], seed=config["seed"],
                   differences=[(EXTRA, "G")])
    scores = evaluate(test.mistake, pair, test.game_id, **options)
    tails = decile_intervals(test.mistake, pair, test.game_id, **options)
    scores.to_csv(out / "extra_metrics.csv", index=False)
    tails.to_csv(out / "extra_deciles.csv", index=False)

    lines = ["# October shortlist coverage", "",
             "Rates use all held-out October positions in the rating band. "
             "The last three columns give the share of positions strictly above each threshold.", "",
             "| Rating | Positions | Mean unscored | Over 5% | Over 10% | Over 20% |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in bands.itertuples():
        lines.append(f"| {row.band} | {row.n:,} | {row.mean_unscored:.2%} | {row.above_5:.2%} "
                     f"| {row.above_10:.2%} | {row.above_20:.2%} |")
    lines += ["", "## Does G gain less over F at lower ratings?", "",
              "Positive values mean improvement. We subtract F from G for ROC AUC and average "
              "precision and reverse the subtraction for Brier and log loss. The last row compares "
              "gains below the rating cut with gains at or above it, using the same resampled games. "
              "A negative difference indicates a smaller gain below the cut.", "",
              "| Group | ROC AUC | Brier | Log loss | Average precision |",
              "|---|---:|---:|---:|---:|"]
    for group, frame in gain.groupby("group", sort=False):
        values = frame.set_index("metric").loc[["roc_auc", "brier", "log_loss", "average_precision"]]
        cells = [f"{r.estimate:+.5f} [{r.lower:+.5f}, {r.upper:+.5f}]" for r in values.itertuples()]
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += ["", "## Adding unscored probability to G", "",
              "The extra input is one minus the sum of probabilities on the moves evaluated. "
              "All intervals use the same whole-game draws. Decile results are percentages, "
              "and their differences are in percentage points.", "",
              "| Model | Brier | Log loss | ROC AUC | Average precision | Safest 10% | Riskiest 10% |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, frame in scores.groupby("model", sort=False):
        sign = "" if name in pair else "+"
        cells = []
        for group, factor, precision in [(frame, 1, 5), (tails[tails.model == name], 100, 2)]:
            for row in group.itertuples():
                point, low, high = (format(factor * v, f"{sign}.{precision}f")
                                    for v in (row.estimate, row.lower, row.upper))
                cells.append(f"{point} [{low}, {high}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(["", write_calibration(out, test, forecasts, config)])
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def load_october(data, config):
    """Read only completed pre-move caches and the original October outcome label."""
    path = data / "train.parquet"
    saved = json.loads(path.with_suffix(".json").read_text())
    if any(config[k] != saved["settings"][k] for k in ("seed", "source", "positions", "full")):
        raise ValueError("October extraction settings have changed")
    available = pq.read_schema(path).names
    fields = dict.fromkeys(["game_id", "mistake", *policy.INPUTS, *models.F_FEATURES])
    frame = pd.read_parquet(path, columns=[name for name in fields if name in available])
    frame = features.extend(frame, data, config, through="G")
    table = pq.read_table(path, columns=policy.INPUTS)
    key, device, _ = chance.verified_policy(table, data, config)
    _, _, folder = chance._location(data, key, device, config)
    frame["unscored_probability"] = unscored(folder, frame.mistake_chance.to_numpy())
    return frame


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    config = tomllib.loads((ROOT / "config.toml").read_text())
    frame = load_october(ROOT / "data" / "full", config)
    out = ROOT / "reports" / "full" / "validation" / "coverage"
    analyze(frame, config, out)
    print(f"Report saved in {out}")


if __name__ == "__main__":
    main()
