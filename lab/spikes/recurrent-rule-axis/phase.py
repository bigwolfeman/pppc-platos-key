"""Secondary signed-vs-magnitude exchange. See NOTES.md. No sweep or new weight updates."""

from pathlib import Path

import torch
from check import encode, filehash, make, margins, read, require, write_json

HERE = Path(__file__).parent
ROOT = HERE.parents[1] / "experiments/results/2026-12-16-delayed-rule-control"


def cycles(p):
    x = torch.zeros(2, 17, dtype=torch.float64)
    x[:, 0] = torch.tensor([-1.0, 1.0])
    x[:, 2] = 1
    z = torch.tanh(x @ p["W"].T + p["b"]) @ p["n"] / 32
    x.zero_()
    x[:, 3] = 1

    def step(v):
        return torch.tanh(x[0] @ p["W"].T + p["b"] + 2 * v @ p["m"].T) @ p["n"] / 32

    for _ in range(2048):
        z = step(z)
    out = []
    for v in z:
        a = step(v)
        b = step(a)
        jac = torch.autograd.functional.jacobian(lambda u: step(step(u)), v)
        out.append(
            {
                "two_step_rho": float(torch.linalg.eigvals(jac).abs().max()),
                "endpoints": torch.stack([v, a]).tolist(),
                "one_step_residual": float((a - v).norm()),
                "two_step_residual": float((b - v).norm()),
            }
        )
    return out


def probe(p):
    u = encode(p, make(46100, 64, 8))
    axis = (u[1::2] - u[::2]).mean(0)
    axis /= axis.norm()
    perp = torch.stack([-axis[1], axis[0]])
    mu = u.mean(0)
    audit = make(46101, 64, 12)
    h, mask, a, b, delay = audit
    keep = (delay >= 4) & (delay <= 8)
    z = encode(p, audit)
    y = h[:, 0, 0]
    target = y * b[:, 1] > 0
    q = (z - mu) @ perp
    swap = q.reshape(-1, 2).flip(1).reshape(-1)
    base = (u - mu) @ perp

    def classify(features, test):
        centers = features.reshape(-1, 2).mean(0)
        label = (test[:, None] - centers).abs().argmin(1)
        return int((label[keep] == (y[keep] > 0)).sum())

    out = {
        "cycles": cycles(p),
        "centroid_signed": classify(base, q),
        "centroid_absolute": classify(base.abs(), q.abs()),
        "mean": mu.tolist(),
        "perp": perp.tolist(),
    }
    for k, v in [
        ("normal", q),
        ("exchange_magnitude", q.sign() * swap.abs()),
        ("exchange_sign", swap.sign() * q.abs()),
        ("reflect", -q),
    ]:
        gap = margins(p, z + (v - q)[:, None] * perp, a, b)
        ok = ((gap > 0) == target)[keep]
        out[k] = [int(ok.sum()), int(ok.reshape(-1, 2).all(1).sum())]
    prior = encode(p, (h, mask * (torch.arange(mask.shape[1])[None, :] < torch.as_tensor(delay)[:, None]), a, b, delay))
    flip = ((prior - mu) @ perp) * q < 0
    for k, sign in [("minus", -1), ("plus", 1)]:
        sub = (y == sign) & torch.as_tensor(keep)
        out[k] = {
            "sign_flips_at_last_step": int(flip[sub].sum()),
            "median_absolute_coordinate": float(q[sub].abs().median()),
            "range": [float(q[sub].abs().min()), float(q[sub].abs().max())],
        }
    return out


def analyze():
    require(read(ROOT / "receipt.json")["files"]["models.pt"] == filehash(ROOT / "models.pt"), "checkpoint mismatch")
    models = torch.load(ROOT / "models.pt", map_location="cpu", weights_only=True)
    return {str(seed): probe(models[f"trained_hidden/{seed}"]) for seed in range(3)}


if __name__ == "__main__":
    out = analyze()
    write_json(HERE / "phase.json", out)
    for s, r in out.items():
        print(s, {k: v for k, v in r.items() if k not in ("cycles", "mean", "perp")})
        print([(v["one_step_residual"], v["two_step_residual"], v["two_step_rho"]) for v in r["cycles"]])
