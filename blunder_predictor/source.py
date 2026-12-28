"""Bounded, sequential reads from the Lichess standard rated exports."""

from hashlib import sha256
import io
import random
import re
from urllib.request import Request, urlopen

import chess
import zstandard

from .positions import sample_positions


def game_blocks(lines):
    """Lichess PGNs have a header block, blank line, movetext and blank line."""
    block = []
    moves = False
    for line in lines:
        if line.startswith(b"[Event "):
            block = []
            moves = False
        if line.strip():
            if not line.startswith(b"["):
                moves = True
            block.append(line)
        elif moves:
            yield b"".join(block)
            block = []
            moves = False
    # A byte range can end halfway through a game. Only yield complete blocks.


# Discard player names and all other headers before parsing the movetext.
TAGS = re.compile(
    rb'^\[(Site|UTCDate|WhiteElo|BlackElo|WhiteTitle|BlackTitle|TimeControl|Variant|FEN) "([^"]*)"\]',
    re.MULTILINE,
)


def parse_game(block, source):
    header, _, moves = block.partition(b"\n1.")
    if not moves:
        return None
    tags = dict(TAGS.findall(header))
    if b"BOT" in (tags.get(b"WhiteTitle"), tags.get(b"BlackTitle")):
        return None
    if tags.get(b"Variant", b"Standard") != b"Standard" or b"FEN" in tags:
        return None
    site = re.fullmatch(rb"https://lichess\.org/(?:game/)?([A-Za-z0-9]{8})", tags.get(b"Site", b""))
    clock = re.fullmatch(rb"(\d+)\+(\d+)", tags.get(b"TimeControl", b""))
    if not site or not clock:
        return None
    initial, increment = map(int, clock.groups())
    duration = initial + 40 * increment
    if not source["min_seconds"] <= duration < source["max_seconds_exclusive"]:
        return None
    try:
        ratings = {chess.WHITE: int(tags[b"WhiteElo"]), chess.BLACK: int(tags[b"BlackElo"])}
    except (ValueError, KeyError):
        return None
    date = tags.get(b"UTCDate", b"").decode("ascii")
    return site[1].decode("ascii"), date, ratings, initial, increment, "1." + moves.decode("utf-8")


def verify_pilot_ids(game_ids, config):
    """Pin the original November cohort without committing game IDs."""
    ids = frozenset(game_ids)
    digest = sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if len(ids) != config["pilot"]["test"] or digest != config["pilot"]["test_ids_sha256"]:
        raise ValueError("November game IDs do not match the original pilot")
    return ids


def collect(lines, target, config, *, exclude_ids=frozenset()):
    rng = random.Random(config["seed"])
    seen = set()
    skipped = set()
    rows = []
    stats = {"scanned": 0, "with_eval": 0, "parsed": 0}
    dates = set()
    for block in game_blocks(lines):
        stats["scanned"] += 1
        if b"%eval" not in block:
            continue
        stats["with_eval"] += 1
        if b"%clk" not in block:
            continue
        parsed = parse_game(block, config["source"])
        if parsed is None:
            continue
        game_id, date, ratings, initial, increment, moves = parsed
        if game_id in exclude_ids:
            skipped.add(game_id)
            continue
        if game_id in seen:
            continue
        stats["parsed"] += 1
        positions = sample_positions(moves, game_id, ratings, initial, increment,
                                     config["positions"], rng)
        if not positions:
            continue
        seen.add(game_id)
        dates.add(date)
        rows.extend(positions)
        if len(seen) == target:
            stats.update(games=target, positions=len(rows), dates=sorted(dates),
                         excluded_games=len(skipped))
            return rows, stats
    raise RuntimeError(f"Stream ended after {len(seen)} of {target} usable games. "
                       "Check the archive format and compressed byte limit.")


def stream_split(split, mode, config, *, exclude_ids=frozenset()):
    if mode == "full" and split == "test":
        exclude_ids = verify_pilot_ids(exclude_ids, config)
    source = config["source"]
    url = source["base_url"] + source[split]
    limit = config[mode]["max_compressed_mib_per_file"] * 1024**2
    request = Request(url, headers={"Range": f"bytes=0-{limit - 1}"})
    # Never accept a whole-file response, even if the server ignores Range.
    with urlopen(request, timeout=source["timeout_seconds"]) as response:
        span = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.getheader("Content-Range", ""))
        if (response.status != 206 or not span or int(span[1]) + 1 != limit
                or limit >= int(span[2]) or response.length != limit):
            raise RuntimeError("Expected a bounded partial response from Lichess")
        zstd = zstandard.ZstdDecompressor()
        with zstd.stream_reader(response, read_across_frames=True, closefd=False) as reader:
            with io.BufferedReader(reader) as lines:
                rows, stats = collect(lines, config[mode][split], config, exclude_ids=exclude_ids)
        stats["compressed_bytes_read"] = limit - response.length
        stats["source"] = url
        return rows, stats
