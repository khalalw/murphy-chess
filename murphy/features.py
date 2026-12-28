"""Attach pre-move features using caches for the exact rows being scored."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import chance, exchange, policy


def gains(frame, data, config, *, split="train"):
    """Reuse SEE only when FENs in row order, material scale and implementation match."""
    values = config["positions"]["piece_values"]
    cache = data / ("exchange.parquet" if split == "train" else "exchange-test.parquet")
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


def extend(frame: pd.DataFrame, data: Path, config: dict, through: str, *, split="train"):
    """Use only ordered pre-move columns to look up policy and mistake chance."""
    if split not in ("train", "test"):
        raise ValueError("Unknown data split")
    frame = frame.reset_index(drop=True)
    columns = gains(frame[["fen"]], data, config, split=split)
    if through in ("F", "G", "G-lite", "G-slim"):
        # Fingerprint the *actual* rows being scored. Preserve the Parquet types
        # so pandas conversions cannot change string/list widths in the digest.
        schema = pq.read_schema(data / f"{split}.parquet")
        inputs = pa.schema([schema.field(name) for name in policy.INPUTS])
        table = pa.Table.from_pandas(frame[policy.INPUTS], schema=inputs, preserve_index=False)
        _, _, values = chance.verified_policy(table, data, config, build=False)
        columns[policy.OUTPUTS] = values
        if through in ("G", "G-lite", "G-slim"):
            columns["mistake_chance"] = chance.load(table, data, config)
    return pd.concat([frame, columns], axis=1)
