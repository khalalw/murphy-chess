"""Adapter for the external Maia-3 5M policy. No model source or weights are vendored."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

import chess
import numpy as np

INPUTS = ["fen", "history_fen", "last_8_moves", "rating", "opponent_rating"]
OUTPUTS = ["top_probability", "top_gap", "entropy", "moves_at_5pct"]


def asset(path, url, expected):
    """Check even cached artifacts before importing or loading them."""
    def verify(file):
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {path.name}")

    if path.exists():
        verify(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            download = Path(scratch) / path.name
            with urlopen(url, timeout=90) as response, download.open("wb") as f:
                shutil.copyfileobj(response, f)
            verify(download)
            download.replace(path)
    return path


def load_engine(directory, settings):
    archive = asset(directory / "source.tar.gz", settings["source_url"], settings["source_sha256"])
    model = asset(directory / "maia3-5m.pt", settings["weights_url"], settings["weights_sha256"])
    # Only import the package from the pinned archive. Do not install its training dependencies.
    with tempfile.TemporaryDirectory(dir=directory) as tmp, tarfile.open(archive) as tar:
        for member in tar:
            parts = Path(member.name).parts
            if member.isfile() and parts[1:2] == ("maia3",) and member.name.endswith(".py"):
                tar.extract(member, tmp, filter="data")
        sys.path.insert(0, str(next(Path(tmp).glob("*/maia3")).parent))
        try:
            from maia3 import uci
        finally:
            sys.path.pop(0)
        cfg = uci.parse_args(["--model", "maia3-5m", "--device", "cpu", "--checkpoint-path",
                              str(model), "--local-files-only", "--no-use-amp", "--use-uci-history"])
        engine = uci.Maia3UCIEngine(cfg)
        engine.ensure_model_loaded()
    return engine


def _frame(board):
    """Twelve bitboards in mover-first order. Reversing rank bytes preserves files."""
    order = "little" if board.turn else "big"
    return b"".join(board.pieces_mask(piece, color).to_bytes(8, order)
                    for color in (board.turn, not board.turn) for piece in chess.PIECE_TYPES)


def _index(move, color):
    if move.promotion:
        pair = 8 * chess.square_file(move.from_square) + chess.square_file(move.to_square)
        return 4096 + 4 * pair + (chess.QUEEN - move.promotion)
    flip = 0 if color else 56
    return 64 * (move.from_square ^ flip) + (move.to_square ^ flip)


def encode(row):
    fen, root, prior, own, opponent = row
    board = chess.Board(root)
    frames = [_frame(board)]
    for uci in prior[-7:]:
        board.push_uci(uci)
        frames.append(_frame(board))
    if board.fen() != fen:
        raise ValueError("Seven-ply history does not reconstruct the input FEN")
    history = frames[0] * (8 - len(frames)) + b"".join(frames)
    legal = {move.uci(): _index(move, board.turn) for move in board.generate_legal_moves()}
    if len(legal) < 2:
        raise ValueError("A sampled position needs at least two legal moves")
    return history, legal, own, opponent


def _tokens(histories):
    bits = np.frombuffer(b"".join(histories), dtype=np.uint8).reshape(-1, 8, 12, 8)
    planes = np.unpackbits(bits, axis=3, bitorder="little").reshape(-1, 96, 64)
    tokens = np.zeros((len(histories), 64, 97), dtype=np.float32)
    tokens[:, :, :96] = planes.transpose(0, 2, 1)
    return tokens


def distributions(model, device, encoded):
    """One distribution per position. Impossible moves never enter the softmax."""
    import torch

    histories, legal, own, opponent = zip(*encoded)
    with torch.inference_mode():
        tensors = [torch.as_tensor(x, device=device) for x in (_tokens(histories), own, opponent)]
        logits = model(*tensors)[0].float().cpu().numpy()
    for scores, moves in zip(logits, legal):
        values = scores[list(moves.values())].astype(np.float64)
        weights = np.exp(values - values.max())
        yield moves, weights / weights.sum()


def summarize(probs):
    if not np.isfinite(probs).all() or (probs < 0).any() or abs(probs.sum() - 1) > 1e-6:
        raise ValueError("Invalid policy probabilities")
    second, top = np.partition(probs, -2)[-2:]
    positive = probs[probs > 0]
    return top, top - second, -np.dot(positive, np.log(positive)), np.count_nonzero(probs >= 0.05)


def official_policy(engine, row):
    """Intercept the official UCI policy immediately before its stochastic draw."""
    import torch
    from maia3 import uci
    from unittest.mock import patch

    fen, root, prior, own, opponent = row
    engine.cmd_setoption(f"setoption name SelfElo value {own}")
    engine.cmd_setoption(f"setoption name OppoElo value {opponent}")
    history = " ".join(prior[-7:])
    engine.cmd_position(f"position fen {root}" + (f" moves {history}" if history else ""))
    if engine.board.fen() != fen or (engine.self_elo, engine.oppo_elo) != (own, opponent):
        raise ValueError("Official UCI position or Elo mismatch")

    class Captured(Exception):
        pass

    def before_sample(masked, temperature, top_p):
        if temperature != 1 or top_p != 1:
            raise ValueError("Expected the untempered policy")
        prob = torch.softmax(masked, dim=0)
        moves = {engine._move_from_index(i).uci(): prob[i].item()
                 for i in torch.where(torch.isfinite(masked))[0].tolist()}
        raise Captured(moves)

    with patch.object(uci, "sample_from_logits", before_sample):
        try:
            engine.score_moves()
        except Captured as result:
            return result.args[0]
    raise ValueError("No reference distribution")


def compare(predicted, references, settings):
    maxima, distances, matches = [], [], []
    for (moves, probs), reference in zip(predicted, references, strict=True):
        if moves.keys() != reference.keys():
            raise ValueError("Official legal move set differs")
        target = np.array([reference[m] for m in moves])
        summarize(probs)
        summarize(target)
        errors = np.abs(probs - target)
        maxima.append(errors.max())
        distances.append(errors.sum() / 2)
        matches.append(probs.argmax() == target.argmax())
    return dict(positions=len(matches), max_error=float(max(maxima)),
                max_tv=float(max(distances)), agreement=float(np.mean(matches)),
                passed=bool(max(maxima) <= settings["max_probability_error"]
                            and max(distances) <= settings["max_total_variation"]
                            and np.mean(matches) >= settings["min_top_agreement"]))


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def _encode_batch(rows):
    return [encode(row) for row in rows]


def infer(model, device, rows, size, pool=None):
    # Parallelize board replay on CPU, overlapping the previous batch's GPU forward.
    process = pool.map if pool else map
    for encoded in process(_encode_batch, batches(rows, size)):
        yield from distributions(model, device, encoded)


def benchmark(rows, total, directory, settings):
    import torch

    torch.set_num_threads(1)
    engine = load_engine(directory, settings)
    n, size = settings["reference_positions"], settings["batch_size"]
    if not n <= len(rows) == settings["benchmark_positions"]:
        raise ValueError("Unexpected benchmark size")
    reference = [official_policy(engine, row) for row in rows[:n]]
    checks = {}
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    for candidate in dict.fromkeys([device, "cpu"]):
        try:
            model = engine.model.to(candidate).eval()
            checks[candidate] = compare(infer(model, candidate, rows[:n], size), reference, settings)
        except RuntimeError as error:
            if candidate == "cpu":
                raise
            checks[candidate] = {"passed": False, "error": str(error)}
        print("Reference comparison", candidate, checks[candidate], flush=True)
        if checks[candidate]["passed"]:
            break
    else:
        raise ValueError("No backend matched the official policy")
    with ProcessPoolExecutor(settings["encode_workers"]) as pool:
        list(pool.map(_encode_batch, batches(rows[:n], 32)))
        start = time.perf_counter()
        features = [summarize(p) for _, p in infer(model, candidate, rows, size, pool)]
        seconds = time.perf_counter() - start
    return dict(checks=checks, device=candidate, seconds=seconds, count=len(features),
                estimated_seconds=seconds * total / len(features), torch=torch.__version__)


def cache_key(table, settings):
    """Fingerprint the ordered pre-move inputs, policy configuration and adapter."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for column in table.select(INPUTS).columns:
        for buf in column.combine_chunks().buffers():
            if buf is not None:
                digest.update(len(buf).to_bytes(8))
                digest.update(buf)
    return digest.hexdigest()


def _rows(table):
    return list(zip(*(col.to_pylist() for col in table.select(INPUTS).columns)))


def compute(table, folder, assets, settings, check):
    import torch

    device = check["device"]
    if not check["checks"][device]["passed"] or check["count"] != settings["benchmark_positions"]:
        raise ValueError("Run the official comparison and benchmark first")
    torch.set_num_threads(1)
    model = load_engine(assets, settings).model.to(device).eval()
    chunk = settings["chunk_size"]
    start = time.perf_counter()
    with ProcessPoolExecutor(settings["encode_workers"]) as pool:
        for i in range(0, len(table), chunk):
            path = folder / f"{i:07d}.npy"
            if path.exists():
                continue
            rows = _rows(table.slice(i, chunk))
            values = [summarize(p) for _, p in infer(model, device, rows, settings["batch_size"], pool)]
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.save(out, np.asarray(values), allow_pickle=False)
            tmp.replace(path)
            print(f"{i + len(rows):,}/{len(table):,} positions in {time.perf_counter()-start:.1f}s", flush=True)


def cached_features(folder, size, chunk):
    parts = []
    for i in range(0, size, chunk):
        path = folder / f"{i:07d}.npy"
        if not path.exists():
            raise ValueError("Missing policy cache. Run python -m blunder_predictor.policy compute")
        array = np.load(path, allow_pickle=False)
        if array.shape != (min(size - i, chunk), len(OUTPUTS)) or not np.isfinite(array).all():
            raise ValueError(f"Invalid policy cache chunk {i}")
        parts.append(array)
    return np.concatenate(parts)


def main():
    import argparse
    import tomllib
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description="Check and cache policies for the October data only.")
    parser.add_argument("action", choices=("benchmark", "compute"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "config.toml").read_text())
    settings = config["policy"]
    data = root / "data" / "full"
    assets = root / ".cache" / "maia"
    table = pq.read_table(data / "train.parquet", columns=INPUTS)
    folder = data / "policy" / cache_key(table, settings)
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / "benchmark.json"
    if args.action == "benchmark":
        rng = np.random.default_rng(config["seed"])
        indices = rng.choice(len(table), settings["benchmark_positions"], replace=False)
        sample = _rows(table.take(indices))
        check = benchmark(sample, len(table), assets, settings)
        print(json.dumps(check, indent=2))
        record.write_text(json.dumps(check, indent=2))
    else:
        if not record.exists():
            parser.error("Run python -m blunder_predictor.policy benchmark on this dataset first")
        compute(table, folder, assets, settings, json.loads(record.read_text()))


if __name__ == "__main__":
    main()
