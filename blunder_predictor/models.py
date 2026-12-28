"""Estimate next-move mistake probabilities using training games only."""

from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LOGISTIC_FEATURES = ["rating", "time_left", "increment", "move_number"]
C_PLUS_FEATURES = LOGISTIC_FEATURES + ["win_chance"]
BOOSTING_FEATURES = C_PLUS_FEATURES + ["legal_moves", "material", "in_check"]


def band(values, cuts) -> pd.Categorical:
    """Group values into ordered bands. A value on a cut enters the higher band."""
    labels = [
        f"<{cuts[0]}",
        *(f"[{low}, {high})" for low, high in pairwise(cuts)),
        f"≥{cuts[-1]}",
    ]
    return pd.cut(
        np.asarray(values), [-np.inf, *cuts, np.inf], right=False, labels=labels
    )


def _cells(frame, settings):
    return pd.MultiIndex.from_arrays([
        band(frame["rating"], settings["rating_cuts"]),
        band(frame["time_left"], settings["time_cuts"]),
    ])


def predict(train: pd.DataFrame, test: pd.DataFrame, config: dict) -> dict[str, np.ndarray]:
    """Fit A–D and return probabilities aligned with the original test row order."""
    settings = config["model"]
    seed = config["seed"]
    y = train["mistake"].to_numpy()
    rate = y.mean()

    # Add prior positions at the overall training rate to each observed cell.
    prior = settings["band_prior_weight"]
    if not np.isfinite(prior) or prior < 0:
        raise ValueError("band_prior_weight must be finite and nonnegative")
    counts = pd.Series(y, index=_cells(train, settings)).groupby(
        level=[0, 1], observed=True
    ).agg(["sum", "size"])
    smoothed = (counts["sum"] + prior * rate) / (counts["size"] + prior)
    cell_rates = smoothed.reindex(_cells(test, settings)).fillna(rate)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    logistic.fit(train[LOGISTIC_FEATURES], y)

    def boosted(features):
        # A random early-stopping split could put one game's positions on both sides.
        model = HistGradientBoostingClassifier(
            max_iter=settings["boost_iterations"], early_stopping=False, random_state=seed
        )
        model.fit(train[features], y)
        return model.predict_proba(test[features])[:, 1]

    return {
        "A": np.full(len(test), rate),
        "B": cell_rates.to_numpy(),
        "C": logistic.predict_proba(test[LOGISTIC_FEATURES])[:, 1],
        "C+": boosted(C_PLUS_FEATURES),
        "D": boosted(BOOSTING_FEATURES),
    }
