"""October-only experiment combining Maia move probabilities and Stockfish losses."""

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import tomllib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import policy, search
from .__main__ import ROOT, october_holdout


def sample_games(frame, target, rng):
    """Reject permutations until a prefix of complete games hits the exact target."""
    sizes = frame.groupby("game_id", sort=False).size()
    if target <= 0 or target > len(frame):
        raise ValueError("Sample size must be positive and fit within the split")
    for _ in range(1000):
        shuffled = rng.permutation(len(sizes))
        totals = np.cumsum(sizes.to_numpy()[shuffled])
        end = np.searchsorted(totals, target)
        if end < len(sizes) and totals[end] == target:
            ids = sizes.index[shuffled[:end + 1]]
            return frame.index[frame.game_id.isin(ids)].to_numpy()
    raise ValueError(f"Cannot select {target} positions in complete games")


def sample(frame, config):
    train, validation = october_holdout(frame, config)
    settings = config["experiment"]
    seeds = np.random.SeedSequence(config["seed"]).spawn(3)
    parts = []
    for side, rows, seed in zip(("training", "validation"), (train, validation), seeds):
        indices = sample_games(rows, settings[side], np.random.default_rng(seed))
        parts.append(pd.DataFrame({"row_id": indices, "split": side}))
    selected = pd.concat(parts, ignore_index=True)
    # Mix both splits for a representative timing sample. Keep the original
    # row IDs for the later fit and for exact alignment with the policy cache.
    order = np.random.default_rng(seeds[2]).permutation(len(selected))
    return selected.iloc[order].reset_index(drop=True)


def inputs(data, config):
    extraction = json.loads((data / "train.json").read_text())
    if any(config[k] != extraction["settings"][k] for k in ("seed", "source", "positions", "full")):
        raise ValueError("October extraction settings have changed")
    settings = config["policy"]
    table = pq.read_table(data / "train.parquet", columns=["game_id", *policy.INPUTS])
    key = policy.cache_key(table, settings)
    folder = data / "policy" / key
    check = json.loads((folder / "benchmark.json").read_text())
    device = check["device"]
    result = check["checks"][device]
    if not result["passed"] or result["positions"] != settings["reference_positions"]:
        raise ValueError("A verified October Maia cache is required")
    selected = sample(table.select(["game_id"]).to_pandas(), config)
    spec = config["experiment"]
    if not 0 < spec["benchmark"] <= len(selected) or not 0 < spec["coverage"] <= 1:
        raise ValueError("Invalid benchmark size or probability coverage")
    if min(spec[k] for k in ("nodes", "max_moves", "workers", "chunk_size", "hash_mib")) < 1:
        raise ValueError("Search settings must be positive")
    fingerprint = hashlib.sha256(key.encode())
    fingerprint.update(selected.row_id.to_numpy(dtype="<i8").tobytes())
    fingerprint.update(json.dumps([spec["coverage"], spec["max_moves"], device]).encode())
    cache = data / "experiment" / fingerprint.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    reference = policy.cached_features(folder, len(table), settings["chunk_size"])
    rows = table.take(selected.row_id.to_numpy())
    return selected, rows, reference[selected.row_id], cache, device


def save_parquet(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def candidates(rows, reference, config, device):
    """Regenerate legal probabilities from the same verified model used by F."""
    import torch

    torch.set_num_threads(1)
    settings = config["policy"]
    spec = config["experiment"]
    model = policy.load_engine(ROOT / ".cache" / "maia", settings).model.to(device).eval()
    with ProcessPoolExecutor(settings["encode_workers"]) as pool:
        predictions = policy.infer(model, device, policy._rows(rows), settings["batch_size"], pool)
        records = []
        for (legal, probs), expected in zip(predictions, reference, strict=True):
            if not np.allclose(policy.summarize(probs), expected, rtol=0,
                               atol=settings["max_probability_error"]):
                raise ValueError("Maia summaries differ from the verified F cache")
            names, weights = search.shortlist(legal, probs, spec["coverage"], spec["max_moves"])
            records.append(dict(moves=names, probabilities=weights, covered=sum(weights)))
    return pd.DataFrame(records)


def chunks(total, settings):
    yield 0, settings["benchmark"]
    for start in range(settings["benchmark"], total, settings["chunk_size"]):
        yield start, min(start + settings["chunk_size"], total)


def shortlists(selected, rows, reference, cache, device, config):
    """Load the benchmark prefix and, on the second pass, the remaining positions."""
    first = config["experiment"]["benchmark"]
    parts = []
    for lo, hi in [(0, first), (first, len(selected))]:
        if lo == hi:
            continue
        path = cache / f"candidates-{lo}-{hi}.parquet"
        if not path.exists():
            result = candidates(rows.slice(lo, hi - lo), reference[lo:hi], config, device)
            save_parquet(result, path)
        parts.append(pd.read_parquet(path))
    frame = selected.copy()
    frame["fen"] = rows["fen"].slice(0, len(selected)).to_pylist()
    return pd.concat([frame, pd.concat(parts, ignore_index=True)], axis=1)


def engine_cache(cache, spec, rules):
    """Isolate results by Stockfish binary, search settings and label definition."""
    executable = shutil.which(spec["engine"])
    if not executable:
        raise FileNotFoundError("Set experiment.engine in config.toml to a local Stockfish binary")
    with open(executable, "rb") as stream:
        binary = hashlib.file_digest(stream, "sha256").hexdigest()
    key = hashlib.sha256(json.dumps([binary, spec, rules], sort_keys=True).encode())
    folder = cache / key.hexdigest()
    folder.mkdir(exist_ok=True)
    return executable, binary, folder


def check_scores(scores, reference, config):
    """Verify cached shortlists and recompute the normalized chance before fitting."""
    spec = config["experiment"]
    tolerance = config["policy"]["max_probability_error"]
    for row, expected in zip(scores.itertuples(), reference, strict=True):
        p = row.probabilities
        n = len(p)
        if not (1 <= n <= spec["max_moves"] and n == len(row.moves) == len(row.candidate_scores)
                and len(set(row.moves)) == n and abs(p[0] - expected[0]) <= tolerance
                and all(a >= b >= 0 for a, b in zip(p, p[1:]))
                and abs(sum(p) - row.covered) < 1e-10 and 0 < row.covered <= 1 + 1e-10
                and sum(p[:-1]) < spec["coverage"]
                and (row.covered >= spec["coverage"] or n == spec["max_moves"])):
            raise ValueError(f"Invalid cached shortlist at row {row.row_id}")
        if not all(0 <= w <= 100 for w in (row.best_win_chance, *row.candidate_scores)):
            raise ValueError(f"Invalid cached Stockfish score at row {row.row_id}")
        chance = search.chance(row.best_win_chance, row.candidate_scores, p, config["positions"])
        if not abs(chance - row.mistake_chance) < 1e-10:
            raise ValueError(f"Invalid cached mistake chance at row {row.row_id}")


def run_engine(action, config, selected, rows, reference, cache, device):
    spec, rules = config["experiment"], config["positions"]
    total = len(selected)
    first = spec["benchmark"]
    executable, binary, folder = engine_cache(cache, spec, rules)
    benchmark = folder / "benchmark.json"
    if action != "benchmark" and not benchmark.exists():
        raise ValueError("Run python -m blunder_predictor.experiment benchmark first")
    parts = [(folder / f"{lo:05d}.parquet", lo, hi) for lo, hi in chunks(total, spec)]
    if action == "benchmark":
        parts = parts[:1]
    # Re-run the first chunk if interrupted between the Parquet and timing writes.
    missing = [(path, lo, hi) for path, lo, hi in parts
               if not path.exists() or not benchmark.exists()]
    if missing and action == "report":
        raise ValueError("Incomplete cache. Run python -m blunder_predictor.experiment compute")
    if missing:
        size = first if action == "benchmark" else total
        start = time.perf_counter()
        frame = shortlists(selected.iloc[:size], rows, reference, cache, device, config)
        print(f"{size:,} shortlists ready in {time.perf_counter()-start:.2f}s", flush=True)
        pending = [(path, frame.iloc[lo:hi]) for path, lo, hi in missing]
        started = time.perf_counter()

        def save(path, part, results, version):
            scored = pd.concat([part.drop(columns="fen").reset_index(drop=True),
                                pd.DataFrame(results)], axis=1)
            save_parquet(scored, path)
            elapsed = time.perf_counter() - started
            print(f"{part.index[-1]+1:,}/{total:,} positions, {elapsed:.2f}s", flush=True)
            if action == "benchmark":
                stats = dict(engine=version, sha256=binary, nodes=spec["nodes"], positions=first,
                             seconds=elapsed, estimated_seconds=elapsed * total / first,
                             mean_moves=float(scored.moves.map(len).mean()),
                             mean_coverage=scored.covered.mean())
                tmp = benchmark.with_suffix(".tmp")
                tmp.write_text(json.dumps(stats, indent=2))
                tmp.replace(benchmark)

        asyncio.run(search.evaluate_chunks(executable, spec, rules, pending, save))
    print(benchmark.read_text(), flush=True)
    if action == "benchmark":
        return
    scores = pd.concat([pd.read_parquet(path) for path, _, _ in parts], ignore_index=True)
    pd.testing.assert_frame_equal(scores[["row_id", "split"]], selected)
    check_scores(scores, reference, config)
    return scores


def report(scores, data, config):
    """Join cached predictions to the same rows of the existing F feature matrix."""
    from . import comparison, features, models

    path = data / "train.parquet"
    available = pq.read_schema(path).names
    fields = dict.fromkeys(["game_id", "mistake", *policy.INPUTS, *models.F_FEATURES])
    october = pd.read_parquet(path, columns=[name for name in fields if name in available])
    pd.testing.assert_frame_equal(scores[["row_id", "split"]], sample(october[["game_id"]], config))
    full = features.extend(october, data, config, through="F")
    selected = full.iloc[scores.row_id][["game_id", "mistake", *models.F_FEATURES]].reset_index(drop=True)
    selected["mistake_chance"] = scores.mistake_chance.to_numpy()
    out = ROOT / "reports" / "full" / "experiment"
    train = selected.loc[scores.split == "training"]
    validation = selected.loc[scores.split == "validation"]
    comparison.run(train, validation, config, out)
    counts = scores[["split", "covered"]].assign(
        moves=scores.moves.map(len), reached=scores.covered >= config["experiment"]["coverage"])
    coverage = counts.groupby("split").agg(positions=("moves", "size"), mean_moves=("moves", "mean"),
                                          mean_coverage=("covered", "mean"), reached=("reached", "sum"))
    coverage.to_csv(out / "coverage.csv")
    c = coverage.loc["validation"]
    spec = config["experiment"]
    zeros = validation.loc[validation.mistake_chance == 0, "mistake"]
    ones = validation.loc[validation.mistake_chance == 1, "mistake"]
    with (out / "summary.md").open("a") as summary:
        summary.write(
            f"\n## Search coverage and extreme predictions\n\n"
            f"Each search used a {spec['nodes']:,}-node limit. On validation, the shortlists averaged "
            f"{c.mean_moves:.2f} legal moves and covered {c.mean_coverage:.2%} of Maia’s probability. "
            f"{int(c.reached):,} positions reached {spec['coverage']:.0%} coverage. The rest hit the "
            f"{spec['max_moves']}-move cap first.\n\n"
            f"The raw estimate was zero on {len(zeros):,} positions, including {zeros.sum():,} mistakes. "
            f"It was one on {len(ones):,} positions, including {len(ones)-ones.sum():,} non-mistakes. "
            "Log loss clips probabilities only at machine precision.\n"
        )
    print(coverage.to_string())
    print(f"Report saved in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["benchmark", "compute", "report"])
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    config = tomllib.loads((ROOT / "config.toml").read_text())
    data = ROOT / "data" / "full"
    scores = run_engine(args.action, config, *inputs(data, config))
    if args.action == "report":
        report(scores, data, config)


if __name__ == "__main__":
    main()
