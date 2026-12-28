"""Fit the accepted local-input G-slim once on all October games and check JSON parity."""

import argparse
from hashlib import sha256
import json
import os
import tomllib

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import frozen
from .reproduce import ROOT
from .local_eval import october
from .models import G_SLIM_FEATURES


def encode(model):
    """Leaf contributions already include the learning rate in the pinned sklearn version."""
    if (list(model.feature_names_in_) != frozen.FEATURES or model.classes_.tolist() != [0, 1]
            or model.n_trees_per_iteration_ != 1):
        raise ValueError("Expected the binary G-slim classifier")
    trees = []
    for predictor, in model._predictors:
        nodes = []
        for node in predictor.nodes:
            if node["is_categorical"]:
                raise ValueError("Only numerical thresholds are supported")
            if node["is_leaf"]:
                nodes.append([float(node["value"])])
            else:
                nodes.append([int(node["feature_idx"]), float(node["num_threshold"]),
                              int(node["left"]), int(node["right"])])
        trees.append(nodes)
    return dict(format=frozen.FORMAT, features=frozen.FEATURES,
                base=float(model._baseline_prediction.item()), trees=trees)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-csv", action="store_true", help="Save local Swift parity inputs and scores")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    config = tomllib.loads((ROOT / "config.toml").read_text())
    frame = october(ROOT / "data" / "full", config)
    x = frame[G_SLIM_FEATURES]
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Non-finite training inputs")
    estimator = HistGradientBoostingClassifier(max_iter=config["model"]["boost_iterations"],
                                              early_stopping=False, random_state=config["seed"])
    estimator.fit(x, frame.mistake.to_numpy())
    payload = encode(estimator)
    payload["training"] = dict(source=config["source"]["train"], games=int(frame.game_id.nunique()),
                               positions=len(frame), seed=config["seed"])
    payload["inputs"] = dict(win_chance="unrestricted local Stockfish, mover perspective, 0-100",
                             nodes=config["experiment"]["nodes"], max_moves=config["experiment"]["max_moves"],
                             coverage=config["experiment"]["coverage"],
                             maia_sha256=config["policy"]["weights_sha256"])
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    path = ROOT / config["frozen"]["path"]
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Export differs from the existing model. Refusing to overwrite it.")
    tmp = ROOT / ".cache" / "export.json"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_bytes(raw)
    expected = estimator.predict_proba(x)[:, 1]
    actual = frozen.predict(frozen.read_model(tmp), x)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    if not path.exists():
        tmp.replace(path)
    if args.parity_csv:
        x.assign(expected=expected).to_csv(ROOT / ".cache" / "predictions.csv", index=False, header=False)
    print(f"{payload['training']} | {len(payload['trees'])} trees | {len(raw):,} bytes")
    print("max_abs_difference", np.max(np.abs(actual - expected)))
    print("sha256", sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
