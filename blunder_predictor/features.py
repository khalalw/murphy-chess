"""Attach pre-move features before the fixed October split."""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import exchange, policy


def gains(frame, data, config):
    """Reuse SEE only when FENs in row order, material scale and implementation match."""
    values = config["positions"]["piece_values"]
    cache = data / "exchange.parquet"
    if cache.exists():
        cached = pd.read_parquet(cache)
        if (cached.attrs.get("piece_values") == values and
                cached.attrs.get("version") == 1 and cached.fen.equals(frame.fen)):
            return cached.drop(columns="fen")
    result = exchange.exchange_features(frame.fen, values, workers=config["exchange"]["workers"])
    saved = result.assign(fen=frame.fen)
    saved.attrs.update(piece_values=values, version=1)
    saved.to_parquet(cache, index=False)
    return result


def extend(october: pd.DataFrame, data: Path, config: dict, through: str):
    """The only extra inputs for F are the cached legal policy summaries."""
    october = october.reset_index(drop=True)
    columns = gains(october[["fen"]], data, config)
    if through == "F":
        settings = config["policy"]
        # Fingerprint the *actual* rows being scored. Preserve the Parquet types
        # so pandas conversions cannot change string/list widths in the digest.
        schema = pq.read_schema(data / "train.parquet")
        inputs = pa.schema([schema.field(name) for name in policy.INPUTS])
        table = pa.Table.from_pandas(october[policy.INPUTS], schema=inputs, preserve_index=False)
        folder = data / "policy" / policy.cache_key(table, settings)
        if not (folder / "benchmark.json").exists():
            raise ValueError("Missing comparison. Run python -m blunder_predictor.policy benchmark")
        benchmark = json.loads((folder / "benchmark.json").read_text())
        check = benchmark["checks"][benchmark["device"]]
        if not check["passed"] or check["positions"] != settings["reference_positions"]:
            raise ValueError("The cached policy did not pass the reference comparison")
        values = policy.cached_features(folder, len(october), settings["chunk_size"])
        columns[policy.OUTPUTS] = values
    return pd.concat([october, columns], axis=1)
