import io
import random
from hashlib import sha256

import pandas as pd
import pytest
import zstandard

from blunder_predictor import __main__ as runner
from blunder_predictor import source


def block(game_id="aBcD1234", tc="300+0", extra="", path="game/"):
    return f'''[Event "Rated Blitz game"]
[Site "https://lichess.org/{path}{game_id}"]
[White "private-white"]
[Black "private-black"]
[WhiteElo "1412"]
[BlackElo "1428"]
[UTCDate "2026.10.01"]
[TimeControl "{tc}"]
{extra}
1. e4 {{ [%clk 0:04:59] }} e5 {{ [%eval 0.17] [%clk 0:04:55] }} 2. Nf3 {{ [%eval -2.3] }} *

'''.encode()


@pytest.mark.parametrize("tc,accepted", [
    ("179+0", False), ("60+3", True), ("300+0", True), ("480+0", True),
    ("1499+0", True), ("900+15", False), ("-", False),
])
def test_speed(config, tc, accepted):
    assert bool(source.parse_game(block(tc=tc, path=""), config["source"])) == accepted


@pytest.mark.parametrize("title", ["WhiteTitle", "BlackTitle"])
def test_exclude_bots(config, title):
    assert source.parse_game(block(extra=f'[{title} "BOT"]\n'), config["source"]) is None


def test_prefilter_before_parsing_and_stop_at_exact_game_count(config, monkeypatch):
    config["positions"]["skip_plies"] = 2
    unscored = block().replace(b"%eval", b"%note")
    no_clock = block().replace(b"%clk", b"%note")
    original = source.parse_game

    def checked(raw, settings):
        assert b"%eval" in raw and b"%clk" in raw
        return original(raw, settings)

    monkeypatch.setattr(source, "parse_game", checked)

    def lines():
        for game in [unscored, no_clock, block(), block(), block("Zqwe1234")]:
            yield from io.BytesIO(game)
        pytest.fail("Read beyond game target")

    rows, stats = source.collect(lines(), 2, config)
    assert stats["scanned"] == 5
    assert [r["game_id"] for r in rows] == ["aBcD1234", "Zqwe1234"]
    assert "private" not in repr((rows, stats))
    assert rows[0]["rating"] == 1412 and rows[0]["mistake"] == 1


def test_save_base_time_and_previous_opponent_clock(config):
    config["positions"]["skip_plies"] = 2
    [row], _ = source.collect(io.BytesIO(block(tc="300+3")), 1, config)
    assert (row["initial_time"], row["increment"]) == (300, 3)
    assert (row["time_left"], row["opponent_time_left"]) == (299, 295)


def test_exclusion_set_is_bound_to_the_original_pilot(config, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    config["pilot"].update(test=2, test_ids_sha256=sha256(b"aBcD1234\nxYzA7654").hexdigest())
    path = tmp_path / "data" / "pilot" / "test.parquet"
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="offline"):
        runner.pilot_exclusions(config, offline=True)
    pd.DataFrame({"game_id": ["xYzA7654", "aBcD1234", "aBcD1234"]}).to_parquet(path)
    expected = {"aBcD1234", "xYzA7654"}
    assert runner.pilot_exclusions(config) == expected
    path.unlink()

    def reconstruct(split, mode, settings):
        assert (split, mode) == ("test", "pilot")
        return [{"game_id": game_id} for game_id in expected], {}

    monkeypatch.setattr(runner, "stream_split", reconstruct)
    assert runner.pilot_exclusions(config) == expected
    # Swapping even one ID keeps the count but must fail the identity check.
    pd.DataFrame({"game_id": ["xYzA7654", "other123"]}).to_parquet(path)
    with pytest.raises(ValueError, match="original pilot"):
        runner.pilot_exclusions(config)


def test_full_test_omits_pilot_games_and_fills_target(config, monkeypatch):
    config["positions"]["skip_plies"] = 2
    config["pilot"].update(test=1, test_ids_sha256=sha256(b"pilot123").hexdigest())
    config["full"].update(test=2, max_compressed_mib_per_file=1)
    games = ["fresh001", "pilot123", "pilot123", "fresh002", "fresh003"]
    content = b"".join(map(block, games)) + random.Random(1).randbytes(1024**2)
    response = Response(zstandard.ZstdCompressor().compress(content)[:1024**2])
    monkeypatch.setattr(source, "urlopen", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="original pilot"):
        source.stream_split("test", "full", config)
    excluded = {"pilot123"}
    rows, stats = source.stream_split("test", "full", config, exclude_ids=excluded)
    assert stats["excluded_games"] == 1 and stats["scanned"] == 4
    assert stats["parsed"] == stats["games"] == 2
    assert [row["game_id"] for row in rows] == ["fresh001", "fresh002"]
    frame = pd.DataFrame(rows)
    runner.validate_split(frame, "test", "full", config, excluded)
    frame.loc[0, "game_id"] = "pilot123"
    with pytest.raises(ValueError, match="contains pilot"):
        runner.validate_split(frame, "test", "full", config, excluded)


class Response(io.BytesIO):
    status = 206

    @property
    def length(self):
        return len(self.getbuffer()) - self.tell()

    def getheader(self, name, default):
        return f"bytes 0-{self.length - 1}/30000000000"


def test_multiframe_stream_closes_early(config, monkeypatch):
    config["positions"]["skip_plies"] = 2
    config["pilot"].update(train=2, max_compressed_mib_per_file=1)
    compressor = zstandard.ZstdCompressor()
    data = (compressor.compress(block()) + compressor.compress(block("K1234567"))
            + compressor.compress(random.Random(2).randbytes(1024**2)))
    response = Response(data[:1024**2])

    def open_range(request, timeout):
        assert request.get_header("Range") == "bytes=0-1048575"
        return response

    monkeypatch.setattr(source, "urlopen", open_range)
    rows, stats = source.stream_split("train", "pilot", config)
    assert len(rows) == 2 and response.closed
    assert 0 < stats["compressed_bytes_read"] < 1024**2


def test_reject_unbounded_response(config, monkeypatch):
    response = Response(b"never read")
    response.status = 200
    monkeypatch.setattr(source, "urlopen", lambda *a, **kw: response)
    with pytest.raises(RuntimeError, match="bounded"):
        source.stream_split("train", "pilot", config)
    assert response.closed
