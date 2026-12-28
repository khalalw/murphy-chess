"""Resumable Maia + Stockfish mistake chance, with an October-only command."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import sample_cache, policy, search
from .reproduce import ROOT


def _atomic_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def verified_policy(table, data, config, *, build=False):
    """Each distinct ordered set of pre-move inputs gets a separate checked cache."""
    settings = config["policy"]
    key = policy.cache_key(table, settings)
    folder = data / "policy" / key
    record = folder / "benchmark.json"
    assets = ROOT / ".cache" / "maia"
    if not record.exists() and build:
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(config["seed"])
        ids = rng.choice(len(table), settings["benchmark_positions"], replace=False)
        stats = policy.benchmark(policy._rows(table.take(ids)), len(table), assets, settings)
        _atomic_json(record, stats)
    if not record.exists():
        raise ValueError("Missing verified Maia cache for these positions")
    stats = json.loads(record.read_text())
    device = stats["device"]
    check = stats["checks"][device]
    if not check["passed"] or check["positions"] != settings["reference_positions"]:
        raise ValueError("Maia reference comparison failed")
    size = settings["chunk_size"]
    if build and any(not (folder / f"{i:07d}.npy").exists() for i in range(0, len(table), size)):
        policy.compute(table, folder, assets, settings, stats)
    return key, device, policy.cached_features(folder, len(table), size)


def _sample(data, config, folder, split):
    """Import the previous experiment only when its inputs and engine match exactly."""
    reused = folder / "reused.parquet"
    if not reused.exists():
        old = pd.DataFrame({"row_id": pd.Series(dtype="int64")})
        if split == "train" and (data / "experiment").is_dir():
            args = sample_cache.inputs(data, config)
            previous = args[3] / folder.name
            if (previous / "benchmark.json").exists() and all(
                (previous / f"{lo:05d}.parquet").exists()
                for lo, _ in sample_cache.chunks(len(args[0]), config["experiment"])
            ):
                old = sample_cache.run_engine("report", config, *args).drop(columns="split")
        # Freeze the work list even if the earlier sample is moved or deleted.
        sample_cache.save_parquet(old, reused)
    return pd.read_parquet(reused)


def _shortlists(table, reference, folder, device, config):
    """Generate full-sized, ordered Maia batches matching the original F pass."""
    settings = config["policy"]
    spec = config["experiment"]
    size = settings["chunk_size"]
    missing = [i for i in range(0, len(table), size)
               if not (folder / f"moves-{i:07d}.parquet").exists()]
    if not missing:
        return
    import torch

    torch.set_num_threads(1)
    model = policy.load_engine(ROOT / ".cache" / "maia", settings).model.to(device).eval()
    start = perf_counter()
    with ProcessPoolExecutor(settings["encode_workers"]) as pool:
        for i in missing:
            rows = policy._rows(table.slice(i, size))
            predictions = policy.infer(model, device, rows, settings["batch_size"], pool)
            records = []
            for (legal, probs), expected in zip(predictions, reference[i:i+size], strict=True):
                if not np.allclose(policy.summarize(probs), expected, rtol=0,
                                   atol=settings["max_probability_error"]):
                    raise ValueError(f"Maia summaries changed at row {i + len(records)}")
                moves, weights = search.shortlist(legal, probs, spec["coverage"], spec["max_moves"])
                records.append(dict(row_id=i + len(records), moves=moves,
                                    probabilities=weights, covered=sum(weights)))
            sample_cache.save_parquet(pd.DataFrame(records), folder / f"moves-{i:07d}.parquet")
            print(f"Maia {i+len(rows):,}/{len(table):,} in {perf_counter()-start:.1f}s", flush=True)


def _work(table, reference, folder, config, reused):
    """Yield only missing Stockfish chunks. The previous 40k are separate rows."""
    size = config["policy"]["chunk_size"]
    batch = config["experiment"]["chunk_size"]
    keep = np.ones(len(table), dtype=bool)
    keep[reused.row_id] = False
    for i in range(0, len(table), size):
        ids = np.flatnonzero(keep[i:i+size]) + i
        frame = None
        for j in range(0, len(ids), batch):
            idx = ids[j:j+batch]
            path = folder / f"scores-{i:07d}-{j:05d}.parquet"
            if path.exists():
                continue
            if frame is None:
                frame = pd.read_parquet(folder / f"moves-{i:07d}.parquet")
                frame["fen"] = table["fen"].slice(i, size).to_pylist()
            part = frame.iloc[idx - i]
            np.testing.assert_array_equal(part.row_id, idx)
            yield path, part


def _collect(folder, reference, config, reused):
    """Verify coverage, cache order and normalized values before exposing a feature."""
    result = np.full(len(reference), np.nan)
    for path in [None, *sorted(folder.glob("scores-*.parquet"))]:
        part = reused if path is None else pd.read_parquet(path)
        if part.empty:
            continue
        idx = part.row_id.to_numpy()
        if (not part.row_id.is_unique or idx.min() < 0 or idx.max() >= len(result)
                or np.isfinite(result[idx]).any()):
            raise ValueError("Duplicate or invalid mistake-chance row")
        sample_cache.check_scores(part, reference[idx], config)
        result[idx] = part.mistake_chance
    if not np.isfinite(result).all():
        raise ValueError("Incomplete scores. Resume the mistake-chance job.")
    return result


def _location(data, key, device, config):
    cache = data / "chance" / f"{key}-{device}"
    cache.mkdir(parents=True, exist_ok=True)
    return sample_cache.engine_cache(cache, config["experiment"], config["positions"])


def load(table, data, config):
    """Read only a full, verified cache matching the exact pre-move inputs."""
    settings = config["policy"]
    key = policy.cache_key(table, settings)
    stats = json.loads((data / "policy" / key / "benchmark.json").read_text())
    _, _, folder = _location(data, key, stats["device"], config)
    path = folder / "chance.npy"
    record = folder / "complete.json"
    if not path.exists() or not record.exists():
        raise ValueError("Missing mistake chance. Run python -m murphy.chance")
    info = json.loads(record.read_text())
    if info["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Mistake-chance checksum mismatch")
    values = np.load(path, allow_pickle=False)
    if values.shape != (len(table),) or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid mistake-chance cache")
    return values


def prepare(data: Path, config: dict, split: str, *, policy_only=False):
    """Generate features for one extracted split. No labels or played moves are read."""
    table = pq.read_table(data / f"{split}.parquet", columns=policy.INPUTS)
    key, device, reference = verified_policy(table, data, config, build=True)
    if policy_only:
        return
    executable, binary, folder = _location(data, key, device, config)
    if (folder / "complete.json").exists():
        load(table, data, config)
        print(f"Verified {len(table):,} cached mistake chances.", flush=True)
        return
    reused = _sample(data, config, folder, split)
    print(f"{len(table):,} positions, {len(reused):,} from the earlier experiment", flush=True)
    _shortlists(table, reference, folder, device, config)
    done = len(reused) + sum(pq.read_metadata(p).num_rows for p in folder.glob("scores-*.parquet"))
    start = perf_counter()
    initial = done
    print(f"Stockfish starting at {done:,}/{len(table):,}", flush=True)

    def save(path, part, results, version):
        nonlocal done
        scored = pd.concat([part.drop(columns="fen").reset_index(drop=True),
                            pd.DataFrame(results)], axis=1)
        sample_cache.check_scores(scored, reference[scored.row_id], config)
        sample_cache.save_parquet(scored, path)
        done += len(part)
        elapsed = perf_counter() - start
        left = elapsed * (len(table) - done) / (done - initial)
        print(f"{version} {done:,}/{len(table):,} in {elapsed:.1f}s, ETA {left/60:.1f} min", flush=True)

    if done < len(table):
        chunks = _work(table, reference, folder, config, reused)
        asyncio.run(search.evaluate_chunks(executable, config["experiment"], config["positions"], chunks, save))
    values = _collect(folder, reference, config, reused)
    path = folder / "chance.npy"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    tmp.replace(path)
    _atomic_json(folder / "complete.json", dict(rows=len(values), reused=len(reused),
                 engine_sha256=binary, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(f"Verified and cached {len(values):,} mistake chances.", flush=True)


def main():
    config = tomllib.loads((ROOT / "config.toml").read_text())
    data = ROOT / "data" / "full"
    saved = json.loads((data / "train.json").read_text())
    if any(config[k] != saved["settings"][k] for k in ("seed", "source", "positions", "full")):
        raise ValueError("October extraction settings have changed")
    prepare(data, config, "train")


if __name__ == "__main__":
    main()
