"""Synthetic checks of full-range calibration with independently binned forecasts."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from blunder_predictor.range_calibration import calibration_table, write_calibration

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parents[1] / ".cache" / "matplotlib"))


@pytest.fixture
def settings():
    return {"report": {"calibration_step": 0.05, "low_rating_cut": 1200}}


def test_every_boundary_uses_the_higher_bin_and_one_stays_in_last_bin(settings):
    p = np.arange(21) / 20
    test = pd.DataFrame({"mistake": np.arange(21) % 2, "rating": 1199})
    table = calibration_table(test, {"G": p, "G-lite": p[::-1]}, settings)
    assert len(table) == 80
    for _, rows in table.groupby(["cohort", "model"]):
        np.testing.assert_array_equal(rows.lower, p[:-1])
        np.testing.assert_array_equal(rows.upper, p[1:])
        np.testing.assert_array_equal(rows.n, [1] * 19 + [2])
        np.testing.assert_allclose(rows.predicted, [*p[:19], 0.975])
        assert rows.iloc[-1].observed == 0.5


def test_cohort_is_strict_and_forecasts_are_aligned_by_position(settings):
    test = pd.DataFrame({"mistake": [1, 0, 1, 0, 0], "rating": [1199, 1200, 1320, 800, 1199]},
                        index=[19, 65, 88, 19, 121])
    p = np.array([0.05, np.nextafter(0.05, 0), 0.05, 0.95, 0.075])
    table = calibration_table(test, {"G": pd.Series(p), "G-lite": np.zeros(5)}, settings)
    sub = table[table.cohort == "under_1200"]
    assert (sub.groupby("model").n.sum() == 3).all()
    assert (sub.groupby("model").mistakes.sum() == 1).all()
    assert (table[table.cohort == "overall"].groupby("model").mistakes.sum() == 2).all()
    g = sub[sub.model == "G"].set_index("lower")
    assert g.loc[0.05, "predicted"] == pytest.approx(0.0625)
    assert g.loc[0.05, "observed"] == 0.5
    assert g.loc[0.95, "observed"] == 0
    assert g.loc[0.0, "n"] == g.loc[0.0, "mistakes"] == 0
    assert g.loc[0.0, ["predicted", "observed"]].isna().all()
    assert sub[sub.model == "G-lite"].iloc[0].observed == pytest.approx(1 / 3)


def test_writer_preserves_all_bins_even_for_an_empty_cohort(tmp_path, settings):
    settings["report"].update(calibration_step=0.1, low_rating_cut=1100)
    test = pd.DataFrame({"mistake": [1, 0], "rating": [1100, 1200]})
    summary = write_calibration(tmp_path, test, {"G": [0.9, 1], "G-lite": [0, 0.1]}, settings)
    table = pd.read_csv(tmp_path / "range_calibration.csv")
    assert table.columns.tolist() == ["cohort", "model", "lower", "upper", "n", "mistakes",
                                      "predicted", "observed"]
    assert len(table) == 40
    empty = table[table.cohort == "under_1100"]
    assert len(empty) == 20
    assert empty.n.sum() == empty.mistakes.sum() == 0
    assert empty[["predicted", "observed"]].isna().all().all()
    assert "Mover rating below 1,100" in summary
    assert "| 90%–100% | 1 of 2 | 95.00% | 50.00% |" in summary
    assert "| 0%–<10% | 0 of 0 | — | — |" in summary
    assert (tmp_path / "range_calibration.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("bad", [[-0.01], [1.1], [np.nan], [0, 1]])
def test_reject_bad_forecasts_instead_of_silently_clipping_them(settings, bad):
    test = pd.DataFrame({"mistake": [1], "rating": [1199]})
    with pytest.raises(ValueError, match="G-lite forecast"):
        calibration_table(test, {"G": [0.1], "G-lite": bad}, settings)


@pytest.mark.parametrize("models", [("G-lite", "G-slim"), ("G", "G-lite", "G-slim")])
def test_selected_models_appear_in_every_bin_table_and_legend(tmp_path, settings, monkeypatch, models):
    from matplotlib.figure import Figure

    test = pd.DataFrame({"mistake": [1, 0, 0], "rating": [1199, 1200, 1300]})
    forecasts = {"G-slim": [1, 0.99, 1], "G-lite": [0.02, 0, 0.5], "G": [0.1, 0.1, 0.2]}
    selected = {name: p for name, p in forecasts.items() if name in models}
    labels = []
    legend = Figure.legend

    def record_legend(fig, handles, names, **kwargs):
        labels.extend(names)
        return legend(fig, handles, names, **kwargs)

    monkeypatch.setattr(Figure, "legend", record_legend)
    section = write_calibration(tmp_path, test, selected, settings, models=models)
    expected = calibration_table(test, selected, settings, models=models)
    result = pd.read_csv(tmp_path / "range_calibration.csv")
    pd.testing.assert_frame_equal(result, expected)
    assert labels == ["Perfect calibration", *models]
    assert list(result.model.unique()) == list(models)
    assert (result.groupby(["cohort", "model"]).size() == 20).all()
    assert result.query("model == 'G-slim' and lower == 0.95").n.to_list() == [3, 1]
    empty = result[result.lower == 0.25]
    assert len(empty) == 2 * len(models)
    assert (empty[["n", "mistakes"]] == 0).all().all()
    assert empty[["predicted", "observed"]].isna().all().all()
    assert section.count("| 25%–<30% |" + " 0 of 0 | — | — |" * len(models)) == 2
    header = "| Forecast bin |" + "".join(
        f" {name} mistakes | {name} mean | {name} observed |" for name in models)
    assert section.count(header) == 2
    last_bin = "| 95%–100% |" + " 0 of 0 | — | — |" * (len(models) - 1)
    assert last_bin + " 1 of 3 | 99.67% | 33.33% |" in section
