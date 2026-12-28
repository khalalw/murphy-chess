"""Estimate next-move mistake probabilities using training games only."""

from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .policy import OUTPUTS as POLICY_FEATURES


LOGISTIC_FEATURES = ["rating", "time_left", "increment", "move_number"]
C_PLUS_FEATURES = LOGISTIC_FEATURES + ["win_chance"]
BOOSTING_FEATURES = C_PLUS_FEATURES + ["legal_moves", "material", "in_check"]
E_FEATURES = BOOSTING_FEATURES + [
    "initial_time", "opponent_time_left", "opponent_rating", "opponent_capture_gain", "capture_gain",
]
F_FEATURES = E_FEATURES + POLICY_FEATURES
G_FEATURES = F_FEATURES + ["mistake_chance"]
CLOCK_FEATURES = {"time_left", "initial_time", "increment", "opponent_time_left"}
G_LITE_FEATURES = [name for name in G_FEATURES if name not in CLOCK_FEATURES]

# The October coverage test did not establish a benefit for unscored mass.
G_SLIM_FEATURES = ["rating", "win_chance", "mistake_chance", *POLICY_FEATURES]

# Columns required for a complete run through each stage. Earlier models still
# need the four clock inputs even when fitting the reduced models.
FEATURES = {"D": BOOSTING_FEATURES, "E": E_FEATURES, "F": F_FEATURES,
            "G": G_FEATURES, "G-lite": G_FEATURES, "G-slim": G_FEATURES}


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


def boosted(train: pd.DataFrame, test: pd.DataFrame, features: list[str], config: dict) -> np.ndarray:
    """Fit one booster on an explicit feature list, with the same settings in every comparison."""
    # A random early-stopping split could put one game's positions on both sides.
    model = HistGradientBoostingClassifier(
        max_iter=config["model"]["boost_iterations"], early_stopping=False, random_state=config["seed"]
    )
    model.fit(train[features], train["mistake"].to_numpy())
    return model.predict_proba(test[features])[:, 1]


def predict(train: pd.DataFrame, test: pd.DataFrame, config: dict, *, through="D") -> dict[str, np.ndarray]:
    """Fit models in order, keeping booster settings identical for C+ through G-slim."""
    if through not in FEATURES:
        raise ValueError(f"Unknown last model: {through}")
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

    predictions = {
        "A": np.full(len(test), rate),
        "B": cell_rates.to_numpy(),
        "C": logistic.predict_proba(test[LOGISTIC_FEATURES])[:, 1],
    }
    for name, inputs in (("C+", C_PLUS_FEATURES), ("D", BOOSTING_FEATURES),
                         ("E", E_FEATURES), ("F", F_FEATURES),
                         ("G", G_FEATURES), ("G-lite", G_LITE_FEATURES),
                         ("G-slim", G_SLIM_FEATURES)):
        predictions[name] = boosted(train, test, inputs, config)
        if name == through:
            break
    return predictions
