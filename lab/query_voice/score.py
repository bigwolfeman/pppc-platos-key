"""Paired differences over whole learning streams; no checker result is used during learning."""

import numpy as np

from lab.voice_transfer.prepare import require


def evaluate(costs, scores, small=False):
    n = 1 if small else 32
    size = 24 if small else 48
    require(costs.shape == (n * size, 2) and np.isfinite(costs).all() and np.min(costs) > 0, "costs")
    best = costs.min(1)
    diff = costs[:, 0] - costs[:, 1]
    sg = np.sign(diff).reshape(n, -1, 2).prod(-1)
    flip = sg < 0
    same = sg > 0
    den = flip.sum(1)
    require(den.sum() >= (1 if small else 100) and (den > 0).sum() >= (1 if small else 20), "reversal gate")
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    arms = {}
    solves = {}
    regret = {}
    correct = {}
    for k, p in scores.items():
        require(p.shape == best.shape and np.isfinite(p).all(), "scores")
        pick = (p > 0).astype(int)
        b = costs[np.arange(len(best)), pick]
        right = b == best
        allok = right.reshape(n, -1, 2).all(-1)
        change = np.diff(pick.reshape(n, -1, 2), axis=-1).reshape(n, -1) != 0
        both = allok & flip
        solves[k] = both
        correct[k] = right
        regret[k] = (b - best) / best
        arms[k] = {
            "optimum": int(right.sum()),
            "cost": int(b.sum()),
            "both": int(both.sum()),
            "wrong_both": int(((~right).reshape(n, -1, 2).all(-1) & flip).sum()),
            "false_switch": int((change & same).sum()),
            "switch": int((change & flip).sum()),
            "index": int(pick.sum()),
            "regret": float(regret[k].mean()),
        }
    pairs = (
        [("raw.contrast", "raw.ordinary"), ("translated.contrast", "raw.contrast"), ("raw.ordinary", "raw.independent")]
        + [(a + ".contrast", a + ".ordinary") for a in ["translated", "exact", "additive", "early", "late", "head"]]
        + [("raw.contrast", k) for k in ["raw.shuffled", "native", "proxy", "exact.contrast", "one.contrast"]]
        + [("translated.contrast", k) for k in ["random.contrast", "sham.contrast", "exact.contrast", "native"]]
    )
    out = {}
    for a, b in pairs:
        d = solves[a].astype(int) - solves[b]
        s = d.sum(1)
        z = den[draws].sum(1)
        mask = z > 0
        bootstrap = s[draws].sum(1)[mask] / z[mask]
        g = (regret[b] - regret[a]).reshape(n, -1).mean(1)
        out[a + "-" + b] = {
            "delta": float(s.sum() / den.sum()),
            "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()),
            "ci": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            "up": int(sum(s > 0)),
            "down": int(sum(s < 0)),
            "corrected": int(sum(correct[a] & ~correct[b])),
            "damaged": int(sum(correct[b] & ~correct[a])),
            "regret_saved": float(g.mean()),
            "saved_ci": np.percentile(g[draws].mean(1), [2.5, 97.5]).tolist(),
        }
    return {
        "reversals": int(den.sum()),
        "same": int(same.sum()),
        "tied_tasks": int(sum(diff == 0)),
        "oracle_cost": int(sum(best)),
        "arms": arms,
        "effects": out,
    }
