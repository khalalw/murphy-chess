"""Check the data boundary with small synthetic games, without any archive access."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from blunder_predictor import __main__ as runner, models


def test_holdout_is_whole_games_and_stable_as_data_grows(config):
    games = np.repeat([f"game{i}" for i in range(200)], np.arange(200) % 10 + 1)
    frame = pd.DataFrame({"game_id": games, "mistake": np.arange(len(games)) % 2})
    train, held = runner.october_holdout(frame, config)
    assert set(train.game_id).isdisjoint(held.game_id)
    pd.testing.assert_frame_equal(pd.concat([train, held]).sort_index(), frame)
    # Changing labels, order or adding games must not change an earlier assignment.
    smaller = frame[frame.index < 550].sample(frac=1, random_state=7).assign(mistake=1)
    small_train, small_held = runner.october_holdout(smaller, config)
    assert set(small_train.game_id) == set(train.game_id) & set(smaller.game_id)
    assert set(small_held.game_id) == set(held.game_id) & set(smaller.game_id)


def test_stale_parquet_without_move_columns_is_rejected(config):
    config["pilot"]["train"] = 1
    stale = pd.DataFrame({"game_id": ["old"], "initial_time": [300], "opponent_time_left": [120]})
    with pytest.raises(ValueError, match="move columns"):
        runner.validate_split(stale, "train", "pilot", config, set())


@pytest.mark.parametrize("through", ["G", "G-lite", "G-slim"])
def test_g_validation_uses_only_cached_october_and_reports_each_step(
    tmp_path, monkeypatch, config, through,
):
    monkeypatch.setenv("MPLCONFIGDIR", str(runner.ROOT / ".cache" / "matplotlib"))
    from blunder_predictor import features, report

    config["full"]["train"] = 40
    config["report"]["resamples"] = 2
    config["model"]["boost_iterations"] = 2
    (tmp_path / "config.toml").write_text("")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "tomllib", SimpleNamespace(loads=lambda _: config))
    data = tmp_path / "data" / "full"
    data.mkdir(parents=True)
    frame = pd.DataFrame(1, columns=models.BOOSTING_FEATURES, index=range(80)).assign(
        game_id=np.repeat([f"game{i}" for i in range(40)], 2), mistake=[0, 1] * 40,
        initial_time=300, opponent_time_left=42, opponent_rating=1500,
        move_played="e2e4", last_8_moves=[["g1f3"]] * 80, history_fen="root",
    )
    frame.to_parquet(data / "train.parquet", index=False)
    settings = {k: config[k] for k in ("seed", "source", "positions", "full")}
    stats = dict(games=40, positions=80, compressed_bytes_read=0, seconds=0)
    (data / "train.json").write_text(json.dumps(dict(settings=settings, stats=stats)))

    def forbidden(*args, **kwargs):
        pytest.fail("Cached October validation must not stream games or access pilot exclusions")

    def cached(rows, path, cfg, stage, *, split):
        assert path == data and stage == through and split == "train"
        assert "move_played" not in rows and len(rows) == 80
        return rows.assign(**{name: 0.1 for name in models.G_FEATURES if name not in rows})

    def check_output(out, train, test, forecasts, metrics, settings, *, final):
        assert not final and out.name == "validation"
        assert set(train.game_id).isdisjoint(test.game_id)
        assert len(train) + len(test) == 80
        assert list(forecasts)[-1] == through
        assert "G - F" in set(metrics.model)
        assert ("G-lite - G" in set(metrics.model)) == (through in ("G-lite", "G-slim"))

    monkeypatch.setattr(runner, "stream_split", forbidden)
    monkeypatch.setattr(runner, "pilot_exclusions", forbidden)
    monkeypatch.setattr(features, "extend", cached)
    monkeypatch.setattr(report, "write_report", check_output)
    runner.main(["full", "--reuse", "--through", through])
    assert (tmp_path / "reports/full/validation/replay.json").exists()


def test_cached_test_rejects_retired_game_ids(config):
    config["full"]["test"] = 2
    frame = pd.DataFrame({"game_id": ["fresh", "retired"], "initial_time": 300,
                          "opponent_time_left": 240, "opponent_rating": 1500,
                          "last_8_moves": [["e2e4"], ["d2d4"]], "history_fen": "root"})
    with pytest.raises(ValueError, match="pilot games"):
        runner.validate_split(frame, "test", "full", config, {"retired"})


def test_no_final_evaluation_on_retired_pilot():
    with pytest.raises(SystemExit):
        runner.main(["pilot", "--final"])


def test_only_final_opens_november_and_refits_on_all_october(tmp_path, monkeypatch, config):
    # Each game has one position of each class, keeping all metrics defined.
    monkeypatch.setenv("MPLCONFIGDIR", str(runner.ROOT / ".cache" / "matplotlib"))
    from blunder_predictor import report

    config["pilot"]["train"] = config["full"]["train"] = 40
    config["full"]["test"] = 8
    config["report"]["resamples"] = 2
    (tmp_path / "config.toml").write_text("")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.tomllib, "loads", lambda text: config)

    events = []

    def fake_stream(split, mode, settings, *, exclude_ids):
        events.append(split)
        assert exclude_ids == ({"retired"} if split == "test" else set())
        n = settings[mode][split]
        rows = [
            dict(game_id=f"{split}{i}", initial_time=300, opponent_time_left=42,
                 move_played="e2e4", last_8_moves=["g1f3"] * 8, mistake=y, history_fen="root",
                 opponent_rating=1500,
                 **{name: 1 for name in models.BOOSTING_FEATURES})
            for i in range(n) for y in (0, 1)
        ]
        return rows, dict(games=n, positions=len(rows), compressed_bytes_read=0)

    def exclusions(config, *, offline):
        events.append("pilot exclusions")
        return {"retired"}

    def check_inputs(train, test, settings, *, through):
        for frame in [train, test]:
            assert "move_played" not in frame and "last_8_moves" not in frame
        assert "mistake" in train and "mistake" not in test
        return {model: np.full(len(test), 0.5) for model in report.NAMES}

    def check_report(out, train, test, predictions, metrics, settings, *, final):
        assert set(train.game_id).isdisjoint(test.game_id)
        assert all(train.game_id.str.startswith("train"))
        if final:
            assert out.name == "final" and train.game_id.nunique() == 40
            assert all(test.game_id.str.startswith("test"))
        else:
            assert out.name == "validation" and len(train) + len(test) == 80
            assert all(test.game_id.str.startswith("train"))

    monkeypatch.setattr(runner, "stream_split", fake_stream)
    monkeypatch.setattr(runner, "pilot_exclusions", exclusions)
    monkeypatch.setattr(models, "predict", check_inputs)
    monkeypatch.setattr(report, "write_report", check_report)
    runner.main(["pilot"])
    runner.main(["full"])
    runner.main(["full", "--reuse"])
    assert events == ["train", "train"]
    runner.main(["full", "--final"])
    assert events == ["train", "train", "pilot exclusions", "test"]
