"""Estimate next-move mistake probabilities using training games only."""

from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LOGISTIC_FEATURES = ["rating", "time_left", "increment", "move_number"]
BOOSTING_FEATURES = LOGISTIC_FEATURES + [
    "win_chance", "legal_moves", "material", "in_check"
]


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

    # Each observed cell gets its empirical rate. Unseen cells fall back to A.
    grouped = pd.Series(y, index=_cells(train, settings)).groupby(
        level=[0, 1], observed=True
    )
    cell_rates = grouped.mean().reindex(_cells(test, settings)).fillna(rate)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
    logistic.fit(train[LOGISTIC_FEATURES], y)

    # A random early-stopping split could put positions from one game on both sides.
    boosting = HistGradientBoostingClassifier(
        max_iter=settings["boost_iterations"], early_stopping=False, random_state=seed
    )
    boosting.fit(train[BOOSTING_FEATURES], y)

    return {
        "A": np.full(len(test), rate),
        "B": cell_rates.to_numpy(),
        "C": logistic.predict_proba(test[LOGISTIC_FEATURES])[:, 1],
        "D": boosting.predict_proba(test[BOOSTING_FEATURES])[:, 1],
    }
