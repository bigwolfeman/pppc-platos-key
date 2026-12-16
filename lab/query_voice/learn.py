"""Source-only feature conditioning, matched and unmatched ridge. No executor imported."""

import numpy as np

from lab.voice_transfer.prepare import require


def coords(cases):
    n, q, p = np.array(cases, dtype="d").T
    return np.stack([np.log(n / 1000), q / 10, p / 100, q * p / 1000], axis=1)


def norm(x):
    center = x.mean(0)
    scale = np.sqrt(np.sum((x - center) ** 2) / len(x))
    require(np.isfinite(scale) and scale > 0, "feature scale")
    return center, np.array(scale)


def states(x, fields):
    require(x.ndim == 4 and x.shape[:3] == (len(fields), 2, 4) and np.isfinite(x).all(), "training states")
    raw = x[:, :, 1].mean(1)
    mu = raw.mean(0)
    a = raw - mu
    y = fields - fields.mean(0)
    g = a @ a.T
    g.flat[:: len(g) + 1] += 0.01 * np.trace(g) / len(g)
    target = np.c_[y, y[np.random.default_rng(0).permutation(len(y))]]
    combined = a.T @ np.linalg.solve(g, target)
    w = {
        "mean": mu,
        "bias": fields.mean(0),
        "basis": combined,
        "proj": np.random.default_rng(0).normal(size=(a.shape[1], 4)) / np.sqrt(a.shape[1]),
    }
    for k, t in represent(x, fields, w).items():
        w["m_" + k], w["s_" + k] = norm(t)
    return w


def represent(x, fields, w):
    raw = x[:, :, 1].mean(1)
    a = raw - w["mean"]
    z = a @ w["basis"]
    return {
        "raw": raw,
        "one": x[:, 0, 1],
        "early": x[:, :, 0].mean(1),
        "late": x[:, :, 2].mean(1),
        "head": x[:, :, 3].mean(1),
        "translated": z[:, :4] + w["bias"],
        "sham": z[:, 4:] + w["bias"],
        "random": a @ w["proj"],
        "exact": fields,
        "additive": fields[:, :3],
    }


def apply(x, fields, w):
    return {k: np.c_[(v - w["m_" + k]) / w["s_" + k], np.ones(len(v))] for k, v in represent(x, fields, w).items()}


def train(x, y, kind, stream):
    require(kind in ("contrast", "ordinary", "shuffled", "independent") and len(x) == len(y) == 24, "arm")
    if kind in ("contrast", "shuffled"):
        j = np.arange(len(x)) if kind == "contrast" else np.random.default_rng(stream).permutation(len(x))
        a, b = j[::2], j[1::2]
        c = np.sqrt(1.5)
        x = np.vstack([x, c * (x[a] - x[b])])
        y = np.r_[y, c * (y[a] - y[b])]
    return x.T @ np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), y)


def fit(data, y):
    n = len(y) // 48
    require(len(y) == n * 48, "size")
    out = {}
    for name, x in data.items():
        for arm in ["ordinary", "contrast", "shuffled", "independent"]:
            a = 24 * n if arm == "independent" else 0
            out[f"{name}.{arm}"] = np.stack(
                [train(x[j : j + 24], y[j : j + 24], arm, i) for i, j in enumerate(range(a, a + 24 * n, 24))]
            )
    return out


def predict(data, weights, fields, z, n):
    require(z.shape == (len(fields), 2, 2) and np.isfinite(z).all(), "logits")
    per = len(z) // n
    result = {}
    for k, w in weights.items():
        b = data[k.split(".")[0]]
        result[k] = np.concatenate([b[i * per : i * per + per] @ w[i] for i in range(n)])
    native = z[:, :, 1] - z[:, :, 0]
    q, p = fields[:, 1] * 10, fields[:, 2]
    result.update(
        native=(native[:, 0] - native[:, 1]) / 2,
        first=native[:, 0],
        index=np.ones(len(z)),
        scan=-np.ones(len(z)),
        proxy=3 * q * (1 - p) - 9,
        queries=q - 6.5,
        frequency=0.505 - p,
    )
    return result
