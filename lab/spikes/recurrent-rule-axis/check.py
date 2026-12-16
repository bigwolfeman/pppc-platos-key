"""One learned-axis intervention. See NOTES.md. All fits of axes use training examples only."""

import sys
from pathlib import Path

import numpy as np
import torch

from lab.delayed_rule.run import filehash, make, model, read, require, write_json


def encode(p, batch):
    h, mask, _a, _b, _delay = batch
    z = torch.zeros(len(h), 2, dtype=h.dtype)
    for j in range(h.shape[1]):
        state = torch.tanh(h[:, j] @ p["W"].T + p["b"] + 2 * z @ p["m"].T)
        z = torch.where(mask[:, j, None] > 0, state @ p["n"] / len(p["b"]), z)
    return z


def margins(p, z, a, b):
    drive = 2 * z @ p["m"].T + p["b"]
    return torch.tanh(drive + b @ p["W"].T) @ p["w"] - torch.tanh(drive + a @ p["W"].T) @ p["w"]


def blank(p):
    x = torch.zeros((2, 17), dtype=p["b"].dtype)
    x[:, 0] = torch.tensor([-1.0, 1.0])
    x[:, 2] = 1

    def step(z, x):
        return torch.tanh(x @ p["W"].T + p["b"] + 2 * z @ p["m"].T) @ p["n"] / len(p["b"])

    def diag(z):
        fn = lambda point: step(point, x[0])
        jac = torch.autograd.functional.jacobian(fn, z)
        return {"rho": float(torch.linalg.eigvals(jac).abs().max()), "residual": float((fn(z) - z).norm())}

    z = step(torch.zeros_like(x[:, :2]), x)
    x.zero_()
    x[:, 3] = 1
    traces = [z.tolist()]
    for _ in range(64):
        z = step(z, x)
        traces.append(z.tolist())
    return {
        "states": traces,
        "separation": float((z[0] - z[1]).norm()),
        "negative": diag(z[0]),
        "positive": diag(z[1]),
        "origin": diag(torch.zeros_like(z[0])),
    }


def run(root):
    rec = read(root / "receipt.json")
    require(all(filehash(root / k) == h for k, h in rec["files"].items()), "seal")
    models = torch.load(root / "models.pt", weights_only=True, map_location="cpu")
    train = make(46100, 64, 8)
    audit = make(46101, 64, 12)
    out = {}
    with np.load(root / "scores.npz", allow_pickle=False) as original:
        for key, p in models.items():
            arm, _seed = key.split("/")
            if arm not in model.ARMS or not model.ARMS[arm][1]:
                continue
            u = encode(p, train)
            axis = (u[1::2] - u[::2]).mean(0)
            axis /= axis.norm()
            h, _mask, a, b, delay = audit
            z = encode(p, audit)
            swap = z.reshape(-1, 2, 2).flip(1).reshape(-1, 2)
            proj = ((swap - z) @ axis[:, None]) * axis
            truth = (h[:, 0, 0] * b[:, 1]) > 0
            keep = (delay >= 4) & (delay <= 8)
            result = {"axis": axis.tolist(), "blank": blank(p)}
            for name, features in [("native", z), ("along", z + proj), ("orthogonal", swap - proj), ("both", swap)]:
                gap = margins(p, features, a, b)
                if name == "native":
                    np.testing.assert_allclose(gap.numpy(), original[key], rtol=1e-8, atol=1e-12)
                correct = ((gap > 0) == truth)[keep]
                result[name] = {"singles": int(correct.sum()), "pairs": int(correct.reshape(-1, 2).all(1).sum())}
            out[key] = result
    return out


if __name__ == "__main__":
    out = run(Path(sys.argv[1]))
    write_json(Path(__file__).with_name("result.json"), out)
    for k, r in out.items():
        print(
            k,
            [r[u]["singles"] for u in ["native", "along", "orthogonal", "both"]],
            round(r["blank"]["separation"], 6),
            [round(r["blank"][u]["rho"], 3) for u in ["negative", "positive", "origin"]],
        )
