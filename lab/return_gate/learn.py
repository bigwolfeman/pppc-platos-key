"""Learner receives only individual states, frozen weights, authorized plan ticks. No phrase tags."""

import numpy as np

from lab.voice_transfer.prepare import require

STEPS = (2, 4, 8, 16, 32, 48)
SELECTORS = ("uniform", "actionable", "uncertain")


def margin(x, w):
    return x @ w[..., :-1].T + w[..., -1]


def ridge(x, y, fallback):
    if len(y) == 0:
        return fallback.copy()
    if np.ptp(y) == 0:
        return np.r_[np.zeros(x.shape[1]), y.mean()]
    a = x - x.mean(0)
    g = a @ a.T
    penalty = 0.01 * np.trace(g) / len(x)
    if penalty <= 0:
        return np.r_[np.zeros(x.shape[1]), y.mean()]
    coef = a.T @ np.linalg.solve(g + np.eye(len(y)) * penalty, y - y.mean())
    return np.r_[coef, y.mean() - x.mean(0) @ coef]


def orders(x, reader, stream):
    v = margin(x, reader)
    disagree = (v[:, 1] > 0) != (v[:, 2] > 0)
    rand = np.random.default_rng(6100 + stream).permutation(len(x))
    return {
        "uniform": rand,
        "actionable": rand[np.argsort(~disagree[rand], kind="stable")],
        "uncertain": rand[np.argsort(abs(v[rand, 0]), kind="stable")],
    }


def fit(x, reader, ticks, stream):
    require(len(x) == len(ticks) and ticks.shape == (len(x), 2) and np.all(ticks > 0), "feedback")
    v = margin(x, reader)
    paths = (v[:, 1:] > 0).astype(int)
    realized = np.take_along_axis(ticks, paths, axis=1)
    gap = (realized[:, 0] - realized[:, 1]) / ticks.min(1)
    ok = gap != 0
    idx = np.arange(len(x))
    rival = ticks[idx, 1 - paths[idx, (v[:, 0] > 0).astype(int)]]
    labels = np.sign(gap[ok])
    old = reader[0]
    out = {
        "sign": ridge(x[ok], labels, old),
        "weighted": ridge(x[ok], gap[ok], old),
        "shuffled": ridge(x[ok], np.random.default_rng(1000 + stream).permutation(labels), old),
        "direct": ridge(x, np.sign(ticks[:, 0] - ticks[:, 1]), old),
        "constant": np.r_[np.zeros(x.shape[1]), int(sum(gap) > 0)],
    }
    return out, {
        "informative": int(sum(ok)),
        "disagree": int(sum(paths[:, 0] != paths[:, 1])),
        "favor_second": int(sum(labels > 0)),
        "rival_ticks": int(sum(rival)),
        "both_ticks": int(ticks.sum()),
    }


def collect(x, readers, ticks):
    models = {}
    logs = []
    for i, reader in enumerate(readers):
        block = slice(i * 48, (i + 1) * 48)
        feats = x[block]
        c = ticks[block]
        plan = orders(feats, reader, i)
        events = {}
        for k in STEPS:
            for rule, order in plan.items():
                seen = np.sort(order[:k])
                params, info = fit(feats[seen], reader, c[seen], i)
                key = f"{rule}.{k}"
                events[key] = {"indices": seen.tolist(), **info}
                for name, w in params.items():
                    models.setdefault(f"{key}.{name}", []).append(w)
        logs.append(events)
    m = {k: np.stack(v) for k, v in models.items()}
    for rule in SELECTORS:
        require(np.array_equal(m[rule + ".48.sign"], m["uniform.48.sign"]), "order dependence")
    return m, logs


def predict(x, readers, models):
    # No pairing or ordering branch; all observations scored pointwise.
    out = {}
    require(len(x) == len(readers) * 96, "coverage")
    for i, w in enumerate(readers):
        feats = x[i * 96 : i * 96 + 96]
        z = margin(feats, w)
        first, second = z[:, 1], z[:, 2]
        local = {"first": first, "second": second, "frozen": np.where(z[:, 0] > 0, second, first)}
        for name, v in models.items():
            m = margin(feats, v[i])
            local[name] = m if name.endswith(".direct") else np.where(m > 0, second, first)
        for k, j in local.items():
            out.setdefault(k, []).extend(j)
    return {k: np.array(z).reshape(-1, 6) for k, z in out.items()}
