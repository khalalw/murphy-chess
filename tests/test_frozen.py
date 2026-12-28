"""Exercise the frozen G-slim contract using synthetic features and search caches."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from murphy import export, frozen, local_eval


FEATURES = ["rating", "win_chance", "mistake_chance", "top_probability",
            "top_gap", "entropy", "moves_at_5pct"]


def test_saved_json_matches_sklearn_on_unseen_rows(tmp_path):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.random((500, 7)), columns=FEATURES)
    frame["rating"] = rng.integers(800, 2300, len(frame))
    frame["win_chance"] *= 100
    frame["moves_at_5pct"] = rng.integers(1, 8, len(frame))
    x, test = frame.iloc[:400], frame.iloc[400:]
    y = ((x.mistake_chance + x.top_gap > 1.2) & (x.rating < 2000)).astype(int)
    model = HistGradientBoostingClassifier(max_iter=12, learning_rate=0.17,
                                          early_stopping=False, random_state=42).fit(x, y)
    payload = export.encode(model)
    assert payload["features"] == FEATURES
    assert len(payload["trees"]) == 12
    assert payload["base"] == pytest.approx(np.log(y.mean() / (1 - y.mean())))
    payload["training"] = {"source": "synthetic"}
    path = tmp_path / "model.json"
    raw = json.dumps(payload, allow_nan=False).encode()
    path.write_bytes(raw)
    saved = frozen.read_model(path, sha256(raw).hexdigest())
    # Frame order and unrelated columns must not change the seven named inputs.
    actual = frozen.predict(saved, test[FEATURES[::-1]].assign(mistake=1))
    np.testing.assert_allclose(actual, model.predict_proba(test)[:, 1], rtol=0, atol=1e-12)
    model.fit(x[FEATURES[::-1]], y)
    with pytest.raises(ValueError, match="G-slim"):
        export.encode(model)


@pytest.fixture
def payload():
    return {"format": "blunder-predictor-g-slim-v1", "features": FEATURES.copy(),
            "base": -0.25, "trees": [[[2, 0.2, 1, 2], [-1.0], [1.0]], [[0.5]]]}


def test_double_threshold_equality_goes_left_and_next_larger_value_goes_right(payload):
    frame = pd.DataFrame(0.0, index=[4, 8, 11], columns=FEATURES)
    frame["mistake_chance"] = [np.nextafter(0.2, 0), 0.2, np.nextafter(0.2, 1)]
    expected = 1 / (1 + np.exp(-np.array([-0.75, -0.75, 1.25])))
    np.testing.assert_allclose(frozen.predict(payload, frame), expected, rtol=0, atol=1e-15)


def test_changed_model_bytes_rejected_even_if_the_json_is_equivalent(tmp_path, payload):
    path = tmp_path / "model.json"
    raw = json.dumps(payload).encode()
    path.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        frozen.read_model(path, sha256(raw).hexdigest())


@pytest.mark.parametrize("change", [
    {"format": "unsupported"},
    {"features": FEATURES[::-1]},
    {"base": np.inf},
    {"trees": [[[np.nan]]]},
    {"trees": [[[1, -np.inf, 1, 2], [0], [1]]]},
    {"trees": [[[1, 0.5, 1, 0], [0]]]},  # Cycle.
    {"trees": [[[1, 0.5, 1, 2], [0]]]},  # Missing child.
    {"trees": [[[0], [1]]]},  # Unreachable node.
])
def test_malformed_model_is_rejected_on_load(tmp_path, payload, change):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(payload | change))
    with pytest.raises(ValueError):
        frozen.read_model(path)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_is_rejected_even_on_unused_feature(payload, bad):
    frame = pd.DataFrame(0.0, index=[0], columns=FEATURES)
    frame["entropy"] = bad
    with pytest.raises(ValueError, match="finite"):
        frozen.predict(payload, frame)


def test_root_scores_use_unrestricted_search_and_original_row_order(tmp_path, monkeypatch):
    chances = np.array([0.12, 0.23, 0.34, 0.45])
    cache = pd.DataFrame({
        "row_id": range(4), "mistake_chance": chances,
        "best_win_chance": [0.0, 55.25, 100.0, 28.0],
        "candidate_scores": [[18.0, 34.0], [66.0, 22.0], [94.0], [12.0, 88.0]],
        "win_chance": [5.0, 25.0, 35.0, 45.0],
    })
    cache.iloc[[2, 0]].to_parquet(tmp_path / "reused.parquet", index=False)
    cache.iloc[[3, 1]].to_parquet(tmp_path / "scores-0000.parquet", index=False)
    read = pd.read_parquet

    def guarded_read(path, *, columns):
        assert columns == ["row_id", "mistake_chance", "best_win_chance"]
        return read(path, columns=columns)

    monkeypatch.setattr(pd, "read_parquet", guarded_read)
    np.testing.assert_array_equal(local_eval.root_scores(tmp_path, chances), cache.best_win_chance)


@pytest.mark.parametrize("row_id,chance,value", [
    (0, 0.1, 50.0),  # Repeated row from the original sample.
    (1, 0.3, 50.0),  # Wrong probability for this row.
    (1, 0.2, np.nan),
    (1, 0.2, 100.1),
])
def test_root_scores_reject_inconsistent_or_incomplete_cache(tmp_path, row_id, chance, value):
    fields = ["row_id", "mistake_chance", "best_win_chance"]
    pd.DataFrame([[0, 0.1, 48.0]], columns=fields).to_parquet(tmp_path / "reused.parquet")
    chances = np.array([0.1, 0.2])
    with pytest.raises(ValueError, match="Missing"):
        local_eval.root_scores(tmp_path, chances)
    pd.DataFrame([[row_id, chance, value]], columns=fields).to_parquet(tmp_path / "scores-0.parquet")
    with pytest.raises(ValueError, match="Inconsistent"):
        local_eval.root_scores(tmp_path, chances)


def test_murphy_1_release_matches_original_on_synthetic_inputs(config):
    from murphy.reproduce import ROOT

    digest = "7d262056ce0ce32f21efc48e40c061da58780778293521f356c127cf7c3ccb52"
    assert config["frozen"]["sha256"] == digest
    model = frozen.load(ROOT, config)
    rows = pd.DataFrame([
        [900, 50, .33, .5, .25, 1.5, 4],
        [1500, 75, .25, .4, .15, 2., 6],
        [2000, 34., 0., .8, .7, .9, 2],
        [1150, 56., 1., .9, .85, .5, 2],
    ], columns=FEATURES)
    # Recorded with the frozen reader from 7727967. Allow for platform exp rounding.
    expected = [0.3641704762100857, 0.2862316087205804, 0.09090977398792234, 0.8231887601611283]
    np.testing.assert_allclose(frozen.predict(model, rows), expected, atol=1e-15, rtol=0)
