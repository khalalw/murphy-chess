"""Check the data boundary with small synthetic games, without any archive access."""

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
