"""Sparse-feedback learners for the one-counterfactual study; see PROTOCOL.md.

Indices i, j are global flat indices into the filtered, flattened option lists that `farm_voice.readout.design`
produced (anchor, challenger). Checkpoints hold weights only, never features, prompts or ids.
"""

import numpy as np

from lab.farm_voice import readout as ro
from lab.voice_transfer.prepare import require

ARMS = ("rate", "random", "runner", "single", "gap", "inverted", "crop", "late", "raw_mlp")
KEYS = ("random", "runner", "single")
RIDGE = {
    "random": "context",
    "runner": "context",
    "single": "context",
    "gap": "context",
    "crop": "crop",
    "late": "late",
}
WEIGHTS = {*RIDGE, *(f"raw_mlp_{u}" for u in range(6))}


def _number(v):
    return isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool) and np.isfinite(v)


def _index(v):
    return isinstance(v, int | np.integer) and not isinstance(v, bool)


def check(records, n):
    """Validate record structure and that one global index always carries one verified profit."""
    require(len(records) > 0, "no records")
    seen = {}

    def note(k, v):
        require(seen.setdefault(int(k), float(v)) == float(v), "profit differs for one option")

    for r in records:
        require(isinstance(r, dict) and tuple(sorted(r)) == tuple(sorted(KEYS)), "record keys")
        for key in KEYS:
            row = r[key]
            require(len(row) == 4 and _index(row[0]) and _index(row[1]), f"{key} row")
            require(0 <= row[0] < n and 0 <= row[1] < n and row[0] != row[1], f"{key} index")
        a, b = r["random"], r["single"]
        require(list(r["runner"][:1]) == list(a[:1]) and list(b[:2]) == list(a[:2]), "anchor or pair mismatch")
        for key in ("random", "runner"):
            require(_number(r[key][2]) and _number(r[key][3]), f"{key} profit")
            note(r[key][0], r[key][2])
            note(r[key][1], r[key][3])
        x, y = b[2:]
        require((x is None) != (y is None), "single needs exactly one observation")
        require(_number(x if y is None else y), "single profit")
        if y is None:
            note(b[0], x)
        else:
            note(b[1], y)


def single_targets(rows):
    """Targets 2*sign*(logged - running mean of earlier logged)/1000 from single rows only.

    Takes only the single rows so no other arm's reward can reach it. Returns (targets, centers).
    """
    total = 0.0
    out = []
    centers = []
    for k, (_, _, x, y) in enumerate(rows):
        require((x is None) != (y is None), "single needs exactly one observation")
        sign, v = (-1, x) if y is None else (1, y)
        center = total / k if k else 0.0
        out.append(2 * sign * (v - center) / 1000)
        centers.append(center)
        total += v
    return np.array(out, dtype="d"), np.array(centers, dtype="d")


def ridge(x, i, j, y):
    """Exact row-space (dual) ridge on raw differences x[j] - x[i]; only endpoints in use are touched.

    Penalty is the mean squared difference norm, as in farm_voice.readout.linear. Targets may be floats.
    """
    i, j = np.asarray(i, dtype="i8"), np.asarray(j, dtype="i8")
    y = np.asarray(y, dtype="d")
    require(len(i) == len(j) == len(y) > 0, "pairs")
    used, inv = np.unique(np.concatenate([i, j]), return_inverse=True)
    i, j = inv[: len(i)], inv[len(i) :]
    rows = np.asarray(x, dtype="d")[used]
    if rows.shape[1] > len(rows):
        q, r = np.linalg.qr(rows.T, mode="reduced")
        basis = r.T
    else:
        q, basis = None, rows
    v = basis[j] - basis[i]
    s = np.sqrt(np.sum(v * v) / len(v))
    require(s > 0, "no differences")
    w = np.linalg.solve(v.T @ v + np.eye(v.shape[1]) * s**2, v.T @ y)
    return w if q is None else q @ w


def sign_pairs(rows):
    """Strict signed pairs (i, j, +-1) from raw profits; ties are skipped."""
    out = [(i, j, 1 if y > x else -1) for i, j, x, y in rows if y != x]
    require(out, "no preferences")
    i, j, y = map(np.array, zip(*out, strict=True))
    return i.astype("i8"), j.astype("i8"), y.astype("i8")


def arm_pairs(records):
    """Per-arm (i, j, target) with integer indices; single only ever sees its own rows."""
    rows = {k: [r[k] for r in records] for k in KEYS}
    random = sign_pairs(rows["random"])
    single = rows["single"]
    gap = [(y - x) / 1000 for _, _, x, y in rows["random"]]
    return {
        "random": random,
        "runner": sign_pairs(rows["runner"]),
        "single": (
            np.array([r[0] for r in single], dtype="i8"),
            np.array([r[1] for r in single], dtype="i8"),
            single_targets(single)[0],
        ),
        "gap": (
            np.array([r[0] for r in rows["random"]], dtype="i8"),
            np.array([r[1] for r in rows["random"]], dtype="i8"),
            np.array(gap, dtype="d"),
        ),
        "crop": random,
        "late": random,
        "raw_mlp": random,
    }


def train(features, records, path):
    """Fit every learned arm on its own assigned feedback; write one weights NPZ; return a JSON-safe log."""
    for k in ("rate", "context", "crop", "late", "raw"):
        require(k in features, f"missing feature {k}")
    n = len(features["rate"])
    require(np.ndim(features["rate"]) == 1 and n > 0, "rate shape")
    for k in ("context", "crop", "late", "raw"):
        require(np.ndim(features[k]) == 2 and len(features[k]) == n, f"{k} shape")
        require(np.isfinite(features[k]).all(), f"{k} values")
    check(records, n)
    pairs = arm_pairs(records)
    weights = {}
    arms = {k: {"pairs": 0, "distinct": 0} for k in ARMS}
    union = set()
    for arm, p in pairs.items():
        ends = np.unique(np.concatenate(p[:2]))
        union.update(ends.tolist())
        arms[arm] = {"pairs": len(p[0]), "distinct": len(ends)}
    arms["inverted"] = dict(arms["random"])
    arms["random"]["ties"] = arms["inverted"]["ties"] = len(records) - len(pairs["random"][0])
    arms["runner"]["ties"] = len(records) - len(pairs["runner"][0])
    single = [r["single"] for r in records]
    arms["single"]["observed_anchor"] = sum(r[3] is None for r in single)
    arms["single"]["observed_rival"] = sum(r[2] is None for r in single)
    for arm, name in RIDGE.items():
        i, j, y = pairs[arm]
        w = ridge(features[name], i, j, y)
        weights[arm] = w
        pred = features[name] @ w
        arms[arm]["loss"] = float(np.mean((pred[j] - pred[i] - y) ** 2))
    # Normalization counts only endpoints of the selected random pairs (readout.scale).
    net, curve = ro.neural(features["raw"], np.stack(pairs["raw_mlp"]))
    weights.update({f"raw_mlp_{u}": v for u, v in enumerate(net)})
    arms["raw_mlp"].update(loss=float(curve[-1]), loss_start=float(curve[0]))
    require(all(np.isfinite(v).all() for v in weights.values()), "weights")
    with open(path, "wb") as f:
        np.savez(f, **weights)
    restored = _load(path)
    require(set(restored) == set(weights), "resume keys")
    require(all(np.array_equal(restored[k], v) for k, v in weights.items()), "resume")
    again = predict(features, path)
    direct = _score(features, weights)
    require(all(np.array_equal(again[k], direct[k]) for k in ARMS), "reload predict")
    return {"forks": len(records), "union_distinct": len(union), "arms": arms}


def _load(path):
    with np.load(path, allow_pickle=False) as f:
        weights = dict(f)
    require(set(weights) == WEIGHTS and all(np.isfinite(v).all() for v in weights.values()), "unexpected payload")
    return weights


def _score(features, w):
    out = {"rate": np.asarray(features["rate"], dtype="d")}
    for arm, name in RIDGE.items():
        out[arm] = features[name] @ w[arm]
    out["inverted"] = -out["random"]
    out["raw_mlp"] = ro.apply([w[f"raw_mlp_{u}"] for u in range(6)], features["raw"])
    require(all(v.ndim == 1 and np.isfinite(v).all() for v in out.values()), "scores")
    return {k: out[k] for k in ARMS}


def predict(features, path):
    """Score every option in input order for every arm; each score is pointwise in its option."""
    w = _load(path)
    n = len(features["rate"])
    require(np.ndim(features["rate"]) == 1, "rate shape")
    for name in ("context", "crop", "late", "raw"):
        x = features[name]
        require(np.ndim(x) == 2 and len(x) == n, f"{name} shape")
    for arm, name in RIDGE.items():
        require(w[arm].shape == (features[name].shape[1],), f"{arm} weight shape")
    require(w["raw_mlp_0"].shape == (features["raw"].shape[1],), "raw_mlp shape")
    return _score(features, w)
