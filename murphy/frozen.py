"""Murphy 1 JSON inference. No fitting or scikit-learn objects are needed."""

from hashlib import sha256
import json
import math

import numpy as np


FORMAT = "blunder-predictor-g-slim-v1"
FEATURES = ["rating", "win_chance", "mistake_chance", "top_probability",
            "top_gap", "entropy", "moves_at_5pct"]


def read_model(path, expected_hash=None):
    raw = path.read_bytes()
    if expected_hash and sha256(raw).hexdigest() != expected_hash:
        raise ValueError("Saved model SHA-256 does not match the frozen file")
    model = json.loads(raw)
    if model["format"] != FORMAT or model["features"] != FEATURES:
        raise ValueError("Unexpected model format or feature order")
    if not math.isfinite(model["base"]) or not model["trees"]:
        raise ValueError("Invalid base or missing trees")
    for tree in model["trees"]:
        pending, visited = [0], set()
        while pending:
            i = pending.pop()
            if type(i) is not int or i in visited or not 0 <= i < len(tree):
                raise ValueError("Invalid tree topology")
            visited.add(i)
            node = tree[i]
            if len(node) == 1 and math.isfinite(node[0]):
                continue
            if (len(node) != 4 or type(node[0]) is not int or not 0 <= node[0] < len(FEATURES)
                    or not math.isfinite(node[1])):
                raise ValueError("Invalid node")
            pending.extend(node[2:])
        if len(visited) != len(tree):
            raise ValueError("Unreachable tree node")
    return model


def load(root, config):
    """Verify the saved bytes and pinned search and policy settings before inference."""
    spec = config["frozen"]
    model = read_model(root / spec["path"], spec["sha256"])
    for key in ("nodes", "coverage", "max_moves"):
        if model["inputs"][key] != config["experiment"][key]:
            raise ValueError("The configured searches do not match the exported model")
    if model["inputs"]["maia_sha256"] != config["policy"]["weights_sha256"]:
        raise ValueError("The configured Maia weights do not match the exported model")
    return model


def predict(model, frame):
    """Use double precision and numeric <= splits, as in scikit-learn and Swift."""
    x = frame[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("All seven Murphy 1 inputs must be finite")
    logits = np.full(len(x), model["base"], dtype=np.float64)
    rows = np.arange(len(x))
    for tree in model["trees"]:
        pending = [(0, rows)]
        while pending:
            index, indices = pending.pop()
            node = tree[index]
            if len(node) == 1:
                logits[indices] += node[0]
                continue
            feature, threshold, left, right = node
            mask = x[indices, feature] <= threshold
            pending.append((left, indices[mask]))
            pending.append((right, indices[~mask]))
    odds = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1 / (1 + odds), odds / (1 + odds))
