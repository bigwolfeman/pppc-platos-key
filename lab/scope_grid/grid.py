"""Fixed independent observations, deployment comparisons and stream inference."""

import numpy as np

from lab.query_voice.offline import ROOT, load, sha
from lab.voice_transfer.prepare import require

from .build import HERE, decode


def weights(streams, width):
    root = ROOT / "lab/experiments/results"
    p = root / "2026-12-17-activation-addressing/compiled.npz"
    q = root / "2026-12-17-return-trained-switch/uniform16.npz"
    d = HERE / "domain.npz"
    require(
        sha(p) == "3cf7917ae33198094a00e20ffb7665228136d43a99569261d568a470ee5f0fc6"
        and sha(q) == "bd8bc5c0baa89c50f0676acb78a7b0612884070a662323190d80425900db3ccd"
        and sha(d) == "be31c8a6b339ca3b312f7552d6231834be99dc7fad72aaadaad22d1abc9aee96",
        "prior",
    )
    a = load(p)
    x = load(q)["gates"]
    support = load(d)["models"]
    return np.stack(
        [
            np.vstack([a["values"][i], a["gate"], x[i], support[i], support[0]])[:, np.r_[np.arange(width), -1]]
            for i in range(streams)
        ]
    )


def policies(x, w, rows, logits):
    n = len(w)
    require(len(x) == 144 * n, "shape")
    z = np.vstack([v @ a[:, :-1].T + a[:, -1] for v, a in zip(np.split(x, n), w, strict=True)]).reshape(-1, 12, 6)
    first, second, pre, post, local, common = z.transpose(2, 0, 1)
    fields = [decode(r["prompt"]) for r in rows[::2]]
    h = np.array([t[3] for t in fields]).reshape(local.shape)
    typed = np.array([3 * q * (100 - p) - 900 for _, q, p, _ in fields]).reshape(local.shape)
    old = np.where(pre > 0, second, first)
    new = np.where(post > 0, second, first)
    flags = {
        "support": local > 0,
        "common": common > 0,
        "lexical": h,
        "random": np.random.default_rng(0).random(h.shape) < 0.5,
        "invert": local <= 0,
    }
    scores = {
        "old": old,
        "new": new,
        "first": first,
        "second": second,
        "native": logits.reshape(h.shape),
        "typed": typed,
        "sign": np.where(np.arange(12) % 2 == 1, second, first),
    }
    scores.update({k: np.where(v, new, old) for k, v in flags.items()})
    return scores, flags


def report(scores, flags, c):
    n = len(c) // 12
    require(n in (1, 32) and len(c) == 12 * n and min(c.ravel()) > 0, "coverage")
    sg = np.sign(c[:, :, 0] - c[:, :, 1]).prod(1)
    flip = sg < 0
    stable = sg > 0
    require(sum(flip) >= (1 if n == 1 else 50), "support")
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    u = np.tile(c, (1, 6, 1))
    best = u.min(2)
    reg = {}
    hit = {}
    info = {}
    for k, v in scores.items():
        require(v.shape == (len(c), 12) and np.isfinite(v).all(), "scores")
        idx = v > 0
        paid = np.where(idx, u[:, :, 1], u[:, :, 0])
        h = paid == best
        hit[k] = h
        reg[k] = paid / best - 1
        info[k] = {
            "correct": int(h.sum()),
            "ticks": int(paid.sum()),
            "excess": float(reg[k].mean()),
            "reversals": ((h[:, ::2] & h[:, 1::2]) & flip[:, None]).sum(0).tolist(),
            "false": ((idx[:, ::2] != idx[:, 1::2]) & stable[:, None]).sum(0).tolist(),
            "group_cost": reg[k].reshape(len(c), 6, 2).mean((0, 2)).tolist(),
            "group_optimal": h.reshape(len(c), 6, 2).sum((0, 2)).tolist(),
        }
    eff = {}
    for section, cols in [("all", slice(None)), ("standard", slice(0, 6)), ("reordered", slice(6, 12))]:
        eff[section] = {}
        for k in scores:
            d = (reg[k][:, cols] - reg["support"][:, cols]).reshape(n, -1).mean(1)
            a = hit["support"][:, cols]
            b = hit[k][:, cols]
            eff[section][k] = {
                "gain": float(d.mean()),
                "ci": np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
                "better": int((a & ~b).sum()),
                "worse": int((b & ~a).sum()),
                "streams": d.tolist(),
                "up": int(sum(d > 0)),
                "down": int(sum(d < 0)),
            }
    return {
        "flip": int(sum(flip)),
        "stable": int(sum(stable)),
        "methods": info,
        "savings": eff,
        "admissions": {k: v.sum(0).tolist() for k, v in flags.items()},
        "gate_changes": ((scores["new"] > 0) != (scores["old"] > 0)).sum(0).tolist(),
        "ceiling": {
            "either_gate": int((hit["new"] | hit["old"]).sum()),
            "either_branch": int((hit["first"] | hit["second"]).sum()),
            "perfect_ticks": int(best.sum()),
        },
    }
