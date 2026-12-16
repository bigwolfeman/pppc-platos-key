"""Fit a regularized residual; fold source-only transforms into a single affine branch."""

import numpy as np
import torch

from lab.query_voice.learn import norm
from lab.voice_transfer.prepare import require


def solve(x, y, native):
    # Solve only in row span; QR can include null directions, regularization handles them.
    q, r = np.linalg.qr(x.T, mode="reduced")
    a = r.T
    w = np.zeros(len(r))

    def loss(v):
        t = native + a @ v
        return np.sum(np.logaddexp(t, 0) - y * t) + 0.05 * (v @ v)

    first = loss(w)
    for i in range(60):
        t = native + a @ w
        p = np.exp(-np.logaddexp(-t, 0))
        g = a.T @ (p - y) + 0.1 * w
        if np.linalg.norm(g) < 1.0e-8:
            break
        h = a.T @ ((p * (1 - p))[:, None] * a) + 0.1 * np.eye(len(w))
        d = np.linalg.solve(h, g)
        step = 1.0
        while loss(w - step * d) > loss(w) - 1.0e-4 * step * (d @ g) + 1.0e-13:
            step /= 2
            require(step >= 1.0e-12, "backtracking")
        w -= step * d
    full = q @ w
    z = native + x @ full
    g = x.T @ (np.exp(-np.logaddexp(-z, 0)) - y) + 0.1 * full
    require(loss(w) <= first + 1e-11 and np.linalg.norm(g) < 1.0e-6, "fit gate")
    return full, [float(first), float(loss(w)), float(np.linalg.norm(g)), i]


def projection(x, y):
    mu = x.mean(0)
    a = x - mu
    g = a @ a.T
    g.flat[:: len(g) + 1] += 0.01 * np.trace(g) / len(g)
    p = a.T @ np.linalg.solve(g, y - y.mean(0))
    return p, y.mean(0) - mu @ p


def train(x, fields, m, y, source):
    n = len(y) // 24
    require(n * 24 == len(y) and len(x) == source + len(y), "labels")
    p, b = projection(x[:source], fields[:source])
    data = {"raw": x, "translated": x @ p + b, "calibrated": m[:, None], "exact": fields}
    w = {}
    stats = {}
    for name in ["bias", "calibrated", "raw", "translated", "standalone", "alone_translated", "exact"]:
        target = {"standalone": "raw", "alone_translated": "translated"}.get(name, name)
        a = data.get(target, x)
        mu, scale = norm(a[:source])
        v = (a[source:] - mu) / scale
        u = np.ones((len(v), 1)) if name == "bias" else np.c_[v, np.ones(len(v))]
        models = []
        records = []
        for i in range(n):
            s = slice(i * 24, (i + 1) * 24)
            offset = m[source:][s] if name not in ("standalone", "alone_translated") else np.zeros(24)
            coef, record = solve(u[s], y[s], offset)
            records.append(record)
            if name != "bias":
                r = coef[:-1] / scale
                c = coef[-1] - mu @ r
                if target == "translated":
                    c += b @ r
                    r = p @ r
                coef = np.r_[r, c]
                input_rows = {"raw": x, "calibrated": m[:, None], "translated": x, "exact": fields}[target][source:][s]
                np.testing.assert_allclose(
                    input_rows @ r + c, u[s] @ solve(u[s], y[s], offset)[0], rtol=1e-8, atol=1e-8
                )
            models.append(coef)
        stats[name] = records
        w[name] = np.stack(models)
    return w, stats


def replay(x, fields, m, h, head, w, fixture=False):
    require(h.dtype == head.dtype == torch.bfloat16 and head.shape == (2, h.shape[1]), "precision")
    v = head[1].float() - head[0].float()
    direction = v / (v @ v)
    require(torch.isfinite(direction).all(), "zero label arrow")
    native = (h.float() @ v).numpy().astype("d")
    err = np.max(abs(native - m))
    require(err <= 0.25 and np.all((abs(m) <= 0.25) | ((m > 0) == (native > 0))), "baseline dot parity")
    scores = {}
    dots = {}
    n = len(w["bias"])
    size = len(x) // n
    for name in ["native", *w, "invert"]:
        if name == "native":
            delta = np.zeros_like(m)
        else:
            blocks = w["raw" if name == "invert" else name]
            a = {"calibrated": m[:, None], "exact": fields, "bias": x[:, :0]}.get(name, x)
            delta = np.concatenate([a[i * size : (i + 1) * size] @ vec[:-1] + vec[-1] for i, vec in enumerate(blocks)])
            if name in ("standalone", "alone_translated"):
                delta -= m
            if name == "invert":
                delta = -delta
        new = (h.float() + torch.from_numpy(delta).float()[:, None] * direction).bfloat16()
        scores[name] = m + ((new.float() - h.float()) @ v).numpy()
        dots[name] = (new.float() @ v).numpy()
    require(np.array_equal(scores["native"], m), "zero parity")
    return scores, dots, float(err)


def summary(costs, sc, dot):
    n = len(costs) // 48 if len(costs) > 24 else 1
    best = costs.min(1)
    diff = costs[:, 0] - costs[:, 1]
    flip = np.sign(diff).reshape(-1, 2).prod(1) < 0
    arms = {}
    effects = {}
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    loss = {}
    right = {}
    for k, z in sc.items():
        p = (z > 0).astype(int)
        b = costs[np.arange(len(p)), p]
        loss[k] = (b - best) / best
        right[k] = b == best
        arms[k] = {
            "optimum": int(sum(b == best)),
            "both": int(sum(right[k].reshape(-1, 2).all(1) & flip)),
            "regret": float(loss[k].mean()),
            "total": int(sum(b)),
            "index": int(p.sum()),
            "changed": int(sum(p != (sc["native"] > 0))),
            "direct_disagreements": int(sum(p != (dot[k] > 0))),
        }
    for a, b in [("raw", k) for k in sc if k != "raw"] + [
        ("translated", "bias"),
        ("standalone", "bias"),
        ("exact", "bias"),
    ]:
        d = (loss[b] - loss[a]).reshape(n, -1).mean(1)
        effects[a + "-" + b] = {
            "saved": float(d.mean()),
            "ci": np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
            "better": int(sum(right[a] & ~right[b])),
            "worse": int(sum(right[b] & ~right[a])),
            "up": int(sum(d > 0)),
            "down": int(sum(d < 0)),
        }
    return {"arms": arms, "effects": effects, "reversals": int(sum(flip))}
