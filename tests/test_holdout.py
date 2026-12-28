"""Run the complete saved-model and reporting path against artificial games."""

import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from blunder_predictor import final_eval, frozen
from blunder_predictor.__main__ import ROOT


def test_holdout_scores_saved_json_once_and_publishes_only_aggregates(tmp_path, monkeypatch, config):
    path = config["frozen"]["path"]
    (tmp_path / path).parent.mkdir()
    shutil.copyfile(ROOT / path, tmp_path / path)
    data, out = tmp_path / "data", tmp_path / "reports"
    data.mkdir()
    out.mkdir()
    config["full"]["test"] = 20
    config["report"]["resamples"] = 5
    rows = [dict(game_id=f"private{i//2}", ply=11+i%2, move_number=6,
                 rating=950+600*(i%2), opponent_rating=1300, initial_time=300,
                 time_left=270, opponent_time_left=244, history_fen="root",
                 last_8_moves=["e2e4"], move_played="forbidden", win_chance=88,
                 loss=12 if i%3 else 0, mistake=int(i%3 != 0), blunder=0)
            for i in range(40)]
    x = pd.DataFrame([[r["rating"], 55, .25, .5, .1, 1.4, 3] for r in rows],
                     columns=frozen.FEATURES)
    calls = []

    def stream(split, mode, settings, *, exclude_ids):
        assert (split, mode, exclude_ids) == ("test", "full", {"retired"})
        calls.append(split)
        return rows, dict(games=20, positions=len(rows), dates=["synthetic"])

    def forbidden(*args, **kwargs):
        pytest.fail("A frozen evaluation must never fit a model")

    monkeypatch.setattr(HistGradientBoostingClassifier, "fit", forbidden)
    monkeypatch.setattr(final_eval, "stream_split", stream)
    monkeypatch.setattr(final_eval, "pilot_exclusions", lambda *a, **kw: {"retired"})
    monkeypatch.setattr(final_eval.chance, "prepare", lambda d, c, split: calls.append(split))
    monkeypatch.setattr(final_eval, "cached_inputs", lambda d, c, split: x)
    pinned = config["frozen"]["sha256"]
    expected = frozen.predict(frozen.read_model(tmp_path / path, pinned), x)
    config["frozen"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        final_eval.run(tmp_path, config, data, out)
    assert calls == []
    config["frozen"]["sha256"] = pinned
    final_eval.run(tmp_path, config, data, out)
    np.testing.assert_array_equal(np.load(out / "predictions.npy"), expected)
    assert len(pd.read_csv(out / "checks.csv")) == 5
    assert pd.read_csv(out / "metrics.csv").model.unique().tolist() == ["G-slim"]
    public = tmp_path / "results"
    body = (public / "november-2026.md").read_text()
    assert "private" not in body and "forbidden" not in body and ".csv" not in body
    assert "private" in (out / "summary.md").read_text()
    assert body.count("PASS") + body.count("FAIL") == 5
    for name in ("calibration", "rates", "range_calibration"):
        image = public / f"november-{name}.png"
        assert image.exists() and f"({image.name})" in body
    with pytest.raises(ValueError, match="already been scored"):
        final_eval.run(tmp_path, config, data, out)
    assert calls == ["test", "test"]
