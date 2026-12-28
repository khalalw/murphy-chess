"""Score the frozen October JSON on the November holdout exactly once."""

import json
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import chance, frozen
from .__main__ import pilot_exclusions, validate_split
from .acceptance import evaluate_checks
from .local_eval import cached_inputs
from .metrics import evaluate
from .range_calibration import write_calibration
from .report import write_report
from .source import stream_split


def extract(data, config, offline):
    """Keep verified pilot exclusions even when recovering an interrupted extraction."""
    excluded = pilot_exclusions(config, offline=offline)
    path = data / "test.parquet"
    meta = path.with_suffix(".json")
    settings = {k: config[k] for k in ("seed", "source", "positions", "full")}
    if path.exists() and meta.exists():
        saved = json.loads(meta.read_text())
        if settings != saved["settings"]:
            raise ValueError("Unexpected extraction settings")
        stats = saved["stats"]
    else:
        if offline:
            raise ValueError("The holdout has not been extracted")
        print("Streaming the holdout with the original pilot excluded", flush=True)
        rows, stats = stream_split("test", "full", config, exclude_ids=excluded)
        raw = pd.DataFrame.from_records(rows)
        validate_split(raw, "test", "full", config, excluded)
        tmp = path.with_suffix(".tmp")
        raw.to_parquet(tmp, index=False)
        tmp.replace(path)
        chance._atomic_json(meta, dict(settings=settings, stats=stats))
    # Check identities before any inference. Outcomes are read only during reporting.
    schema = pq.read_schema(path)
    required = ["game_id", "initial_time", "opponent_time_left", "opponent_rating",
                "last_8_moves", "history_fen"]
    info = pd.read_parquet(path, columns=[c for c in required if c in schema.names])
    validate_split(info, "test", "full", config, excluded)
    if len(info) != stats["positions"] or stats["games"] != config["full"]["test"]:
        raise ValueError("Unexpected held-out sample size")
    train = data / "train.parquet"
    if train.exists() and info.game_id.isin(pd.read_parquet(train, columns=["game_id"]).game_id).any():
        raise ValueError("October and November games overlap")
    print(f"{len(info):,} positions in {info.game_id.nunique():,} games. Pilot overlap zero.", flush=True)
    return stats


def decision_table(checks):
    criteria = {"roc_auc": "ROC AUC", "ece": "Calibration error",
                "calibration_30_40": "30–40% absolute gap"}
    lines = [f"**{int(checks.passed.sum())} of {len(checks)} pass marks met.**", "",
             "| Check | Group | Positions | Mean forecast | Actual | Result | 95% interval | Required | Verdict |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in checks.itertuples():
        auc = r.criterion == "roc_auc"
        def display(value):
            if not np.isfinite(value):
                return "—"
            return f"{value:.5f}" if auc else f"{100*value:.3f} pp"
        group = "All" if r.cohort == "overall" else "Under 1,200"
        rates = [f"{p:.3%}" if np.isfinite(p) else "—" for p in (r.predicted, r.observed)]
        limit = ("≥ " if auc else "≤ ") + display(r.limit)
        lines.append(f"| {criteria[r.criterion]} | {group} | {r.n:,} | {rates[0]} | {rates[1]} | "
                     f"{display(r.estimate)} | [{display(r.lower)}, {display(r.upper)}] | {limit} | "
                     f"{'PASS' if r.passed else 'FAIL'} |")
    return "\n".join(lines)


def report_once(test, p, out, results, config, stats):
    """Only aggregate results enter Git. Keep game examples and predictions local."""
    predictions = {"G-slim": p}
    checks = evaluate_checks(test, p, config)
    checks.to_csv(out / "checks.csv", index=False)
    scores = evaluate(test.mistake, predictions, test.game_id,
                      resamples=config["report"]["resamples"], seed=config["seed"])
    write_report(out, None, test, predictions, scores, config, final=True)
    calibration = write_calibration(out, test, predictions, config, models=("G-slim",), sample="test")
    header = ["# November 2026 · Frozen G-slim", "",
              f"Model SHA-256 `{config['frozen']['sha256']}`. The saved seven-input classifier "
              "used pre-move win chance from the unrestricted 5,000-node Stockfish search. "
              "It was trained on all 50,000 October games. No refitting or recalibration occurred.", "",
              f"Evaluated {len(test):,} positions from {test.game_id.nunique():,} games. "
              f"The 100 original pilot game IDs were excluded. The UTC dates were {', '.join(stats['dates'])}.", "",
              decision_table(checks), "",
              "The [precommitted pass marks](../README.md#november-pass-marks) apply to unrounded estimates. "
              "The 95% intervals use 1,000 draws of whole games. "
              "Calibration error weights absolute mean gaps by bin count over 20 equal-width bins. "
              "The forecast check uses the absolute difference between the actual mistake rate and "
              "mean prediction for 30% ≤ p < 40%. One pp is one percentage point.", ""]
    local = (out / "summary.md").read_text()
    aggregate, examples = local.split("## Random ", maxsplit=1)
    rates = pd.read_csv(out / "rates.csv")
    sections = ["## Observed rates by rating and time", "",
                "| Measure | Band | Positions | Mistake rate |", "|---|---|---:|---:|"]
    for row in rates.itertuples():
        label = "Rating" if row.feature == "rating" else "Seconds left"
        sections.append(f"| {label} | {row.band} | {row.size:,} | {row.mean:.2%} |")
    body = "\n".join([*header, "## Scores", *aggregate.splitlines()[1:], *sections, "", calibration])
    (out / "summary.md").write_text(body + "\n## Random " + examples)
    results.mkdir(exist_ok=True)
    for name in ("rates", "calibration", "range_calibration"):
        target = f"november-{name}.png"
        shutil.copyfile(out / f"{name}.png", results / target)
        body = body.replace(f"({name}.png)", f"({target})")
    body = body.replace("[Download the counts and rates](range_calibration.csv)\n", "")
    with (results / "november-2026.md").open("x") as handle:
        handle.write(body)
    print(decision_table(checks), flush=True)


def run(root, config, data, out, *, offline=False):
    start = perf_counter()
    results = root / "results"
    saved = out / "predictions.npy"
    if (results / "november-2026.md").exists() or saved.exists():
        raise ValueError("The holdout has already been scored. Read the saved report.")
    spec = config["frozen"]
    model = frozen.read_model(root / spec["path"], spec["sha256"])
    for key in ("nodes", "coverage", "max_moves"):
        if model["inputs"][key] != config["experiment"][key]:
            raise ValueError("The configured searches do not match the exported model")
    if model["inputs"]["maia_sha256"] != config["policy"]["weights_sha256"]:
        raise ValueError("The configured Maia weights do not match the exported model")
    stats = extract(data, config, offline)
    if not offline:
        chance.prepare(data, config, "test")
    x = cached_inputs(data, config, "test")
    if len(x) != stats["positions"]:
        raise ValueError("Unexpected number of rows in the feature cache")
    with saved.open("xb") as file:
        p = frozen.predict(model, x)
        np.save(file, p, allow_pickle=False)
    path = data / "test.parquet"
    columns = [c for c in pq.read_schema(path).names if c != "move_played"]
    test = pd.read_parquet(path, columns=columns)
    report_once(test, p, out, results, config, stats)
    stats.update(elapsed_seconds=round(perf_counter()-start, 2), model_sha256=spec["sha256"])
    chance._atomic_json(out / "run.json", stats)
