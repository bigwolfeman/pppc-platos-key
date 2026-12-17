"""Fit from new unlabeled pairs, preserve earlier weights. See PROTOCOL.md."""

import os
from pathlib import Path

import numpy as np
import torch

from lab.blind_bridge.run import ridge
from lab.format_bridge.analysis import bridge
from lab.format_bridge.offline import ROOT, load, read, require, sha

from . import build, score


def library(width):
    path = Path(os.environ["KNOWN_BANK"])
    receipt = ROOT / "lab/experiments/results/2026-12-16-format-calibration"
    require(
        sha(path) == read(receipt / "capture-seal.json")["files"]["practice.pt"]
        and sha(receipt / "cal.npz") == read(receipt / "receipts/trial-fit.json")["files"]["cal.npz"],
        "old library",
    )
    x = (
        torch.load(path, map_location="cpu", weights_only=True)["x"][:, :width]
        .double()
        .numpy()
        .reshape(9, 32, 2, width)
        .mean(2)
    )
    centers = x.mean(1)
    radii = np.linalg.norm(x - centers[:, None, :], axis=2).max(1) * 32 / 31
    return {"centers": centers, "radii": radii, "known": load(receipt / "cal.npz")["affine"]}


def project(x, w):
    d = x.shape[-1]
    return (x - w["mean"][:d]) @ w["basis"][:d, :4] + w["bias"]


def fit(x, w):
    z = project(x, w)
    out = library(x.shape[-1])
    targets = z[:, [0, 0, 5, 5, 5, 5]]
    out["pooled"] = ridge(x.reshape(-1, x.shape[-1]), targets.reshape(-1, 4))
    perm = np.random.default_rng(0).permutation(len(x))
    for key, y in [("semantic", targets), ("surface", z[:, [0, 0, 0, 0, 0, 5]]), ("shuffled", targets[perm])]:
        out[key] = np.stack([np.eye(5, 4) if j in (0, 5) else np.vstack(bridge(z[:, j], y[:, j])) for j in range(6)])
    return out


def predict(x, logits, rows, w, r, t):
    b = r["translated.contrast"]
    n = len(x)
    require(n == 16 * len(b), "size")
    z = project(x, w)
    aug = np.concatenate([z, np.ones((n, 6, 1))], axis=-1)

    def emit(features):
        normalized = (features - w["m_translated"]) / w["s_translated"]
        return (normalized * np.repeat(b[:, :4], 16, axis=0)[:, None, :]).sum(-1) + np.repeat(b[:, 4], 16)[:, None]

    distances = np.sum(x * x, axis=-1)[..., None] + np.sum(t["centers"] ** 2, axis=-1) - 2 * x @ t["centers"].T
    idx = distances.argmin(-1)
    ratio = np.sqrt(np.maximum(0, distances.min(-1))) / t["radii"][idx]
    accepted = ratio <= 1
    raw = emit(z)
    routed = emit(np.einsum("nij,nijk->nik", aug, t["known"][idx]))
    typed = []
    for v in rows[::2]:
        _, q, p, _ = build.parse(v["prompt"])
        typed.append(3 * q * (100 - p) - 900)
    scores = {
        "native": logits,
        "original": raw,
        "routed": routed,
        "gated": np.where(accepted, routed, raw),
        "typed": np.asarray(typed).reshape(n, 6),
        "pooled": emit(x @ t["pooled"][:-1] + t["pooled"][-1]),
    }
    for key in ("semantic", "surface", "shuffled"):
        scores[key] = emit(np.einsum("nij,ijk->nik", aug, t[key]))
    return scores, {"accepted": accepted, "ratio": ratio, "selection": idx, "estimates": z}


def paired(v):
    def ci(x):
        return np.percentile(np.random.default_rng(0).choice(x, (10000, len(x))).mean(1), [2.5, 97.5]).tolist()

    return {
        "mean": float(v.mean()),
        "ci": ci(v),
        "block": ci(v.reshape(-1, 16).mean(1)),
        "positive": int(sum(v > 0)),
        "negative": int(sum(v < 0)),
    }


def grade(c, gate, s):
    report = score.report(c, gate, s)
    best = c.min(-1)
    flip = np.prod(np.sign(c[..., 0] - c[..., 1]), axis=1) < 0
    require(sum(flip) >= (1 if len(c) == 16 else 60), "reversal support")

    def reg(k, j):
        z = int(j >= 2)
        return np.where(s[k][:, j] > 0, c[:, z, 1], c[:, z, 0]) / best[:, z] - 1

    values = {k: paired(reg(k, 2) - reg("semantic", 2)) for k in ("surface", "original", "shuffled", "typed", "gated")}
    values["pool"] = paired(sum(reg("original", j) - reg("pooled", j) for j in (0, 2)) / 2)
    values["same_world"] = paired(reg("routed", 2) - reg("routed", 5))
    values["admission"] = paired(gate[:, 2].astype(int) - gate[:, 3])
    return report, values
