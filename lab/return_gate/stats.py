"""Paired stream tables from sealed marginal decisions. No fitting."""

import numpy as np

from lab.voice_transfer.prepare import require

from .learn import SELECTORS, STEPS


def compare(s, cost, logs):
    best = cost.min(2)
    n = len(cost) // 16
    require(len(cost) == 16 * n and len(logs) == n and np.all(best > 0), "outcomes")
    sign = np.sign(cost[:, :, 0] - cost[:, :, 1]).prod(1)
    flip, stable = sign < 0, sign > 0
    require(sum(flip) >= (1 if n == 1 else 60), "reversal support")
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    out = {"reversals": int(sum(flip)), "stable": int(sum(stable)), "work": {}, "pairs": {}}
    for method in SELECTORS:
        for k in STEPS:
            key = f"{method}.{k}"
            out["work"][key] = {
                m: sum(a[key][m] for a in logs)
                for m in ("informative", "disagree", "favor_second", "rival_ticks", "both_ticks")
            }
    for idx, name in enumerate(("trained", "transfer", "prior")):
        arm = {}
        hit = {}
        reg = {}
        values = {}
        oracle = None
        for label, z in s.items():
            require(z.shape == (len(cost), 6) and np.isfinite(z).all(), "sealed margins")
            choose = z[:, 2 * idx : 2 * idx + 2] > 0
            v = np.where(choose, cost[:, :, 1], cost[:, :, 0])
            values[label] = v
            h = v == best
            hit[label] = h
            reg[label] = v / best - 1
            arm[label] = {
                "regret": float(reg[label].mean()),
                "optimal": int(h.sum()),
                "ticks": int(v.sum()),
                "both": int((flip & h.all(1)).sum()),
                "false": int((stable & (choose[:, 0] != choose[:, 1])).sum()),
            }
        oracle = np.minimum(values["first"], values["second"])
        results = {}

        def effect(a, b, reg=reg, hit=hit, values=values):
            v = (reg[b] - reg[a]).reshape(n, 32).mean(1)
            return {
                "mean": float(v.mean()),
                "ci": np.percentile(v[draws].mean(1), [2.5, 97.5]).tolist(),
                "better": int((hit[a] & ~hit[b]).sum()),
                "worse": int((hit[b] & ~hit[a]).sum()),
                "up": int(sum(v > 0)),
                "down": int(sum(v < 0)),
                "streams": v.tolist(),
                "ticks": int((values[b] - values[a]).sum()),
            }

        for k in STEPS:
            a = f"uniform.{k}.sign"
            b = f"actionable.{k}.sign"
            for u, v in [
                (a, "frozen"),
                (a, f"uniform.{k}.constant"),
                (a, f"uniform.{k}.direct"),
                (a, f"uniform.{k}.shuffled"),
                (a, f"uniform.{k}.weighted"),
                (b, a),
                (b, f"uncertain.{k}.sign"),
                (b, "frozen"),
            ]:
                results[u + "-" + v] = effect(u, v)
        out["pairs"][name] = {
            "arms": arm,
            "effects": results,
            "best_of_branches": {
                "optimal": int((oracle == best).sum()),
                "regret": float((oracle / best - 1).mean()),
                "both": int(((oracle == best).all(1) & flip).sum()),
                "ticks": int(oracle.sum()),
            },
            "min_ticks": int(best.sum()),
        }
    return out
