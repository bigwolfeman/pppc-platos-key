"""Aggregation over mapping blocks and paired block bootstrap (same draws as lab/bank_dates/score.py)."""

import numpy as np

METRICS = ("correct", "better", "worse", "ptrue", "maxshare", "realized", "shadow")


def collect(block_outputs, noise):
    """-> {arm: {metric: [noise, block, rot, P(, ...)]}}; noise-free arms are copied across noise levels."""
    arms = block_outputs[0].keys()
    out = {}
    nn = len(noise)
    for arm in arms:
        rec = {}
        for k in (*METRICS, "intent"):
            per = np.stack([b[arm][k] for b in block_outputs])  # [B, R, P(, ...)]
            B, R = per.shape[:2]
            if R == 4 * nn:
                per = per.reshape(B, nn, 4, *per.shape[2:]).transpose(1, 0, *range(2, per.ndim + 1))
            elif R == 4:
                per = np.broadcast_to(per[None], (nn, *per.shape)).copy()
            else:
                raise ValueError(f"replicas {R}")
            rec[k] = per
        rec["calls"] = np.array([b[arm]["calls"] for b in block_outputs])
        out[arm] = rec
    return out


def draws(blocks, n=10000):
    return np.random.default_rng(0).integers(0, blocks, (n, blocks))


def interval(v, d):
    return np.percentile(v[d].mean(1), [2.5, 97.5]).tolist()


def block_rate(rec, key, n_rows, ni, pi):
    return rec[key][ni, :, :, pi].mean(1) / n_rows  # [blocks]


def contrast(a, b, d):
    diff = a - b
    return {"mean": float(diff.mean()), "ci": interval(diff, d), "up": int((diff > 0).sum()), "down": int((diff < 0).sum())}


CONTRASTS = (
    ("C1_fixed", "failure_aware", "fixed_first"),
    ("C2_context_free", "failure_aware", "context_free"),
    ("C3_positive_only", "failure_aware", "positive_only"),
    ("C4_baseline_pg", "failure_aware", "baseline_pg"),
    ("C5_epsilon", "failure_aware", "epsilon_failure"),
    ("C6a_supervised_gap", "supervised", "failure_aware"),
    ("C6b_ridge_gap", "ridge_privileged", "failure_aware"),
)


def summarize(col, noise, prefixes, n_rows, jobs, intent_rows):
    n_intents = len(intent_rows)
    blocks = next(iter(col.values()))["correct"].shape[1]
    d = draws(blocks)
    res = {"arms": {}, "contrasts": {}, "prequential": {}, "audit_rows": {}, "charges": {}}
    for arm, rec in col.items():
        res["charges"][arm] = int(rec["calls"].sum())
        for ni, q in enumerate(noise):
            for pi, p in enumerate(prefixes):
                v = block_rate(rec, "correct", n_rows, ni, pi)
                key = f"{arm}|{q}|{p}"
                res["arms"][key] = {
                    "mean": float(v.mean()),
                    "ci": interval(v, d),
                    "ptrue": float(np.nanmean(rec["ptrue"][ni, :, :, pi])),
                    "maxshare": float(rec["maxshare"][ni, :, :, pi].mean()),
                }
                res["audit_rows"][key] = {
                    "improved": int(rec["better"][ni, :, :, pi].sum()),
                    "regressed": int(rec["worse"][ni, :, :, pi].sum()),
                }
            fin = rec["intent"][ni, :, :, -1].reshape(-1, n_intents).mean(0)
            rate = fin / intent_rows
            res["arms"][f"{arm}|{q}|final_per_intent"] = {
                "intents_below_quarter": int((rate < 0.25).sum()),
                "min": float(rate.min()),
                "max": float(rate.max()),
            }
            if arm in ("fixed_first", "uniform_random") or np.isnan(rec["realized"][ni]).any():
                continue
            edges = [0, *prefixes]
            for wi in range(len(prefixes)):
                length = edges[wi + 1] - edges[wi]
                real = rec["realized"][ni, :, :, wi].mean(1) / length
                shadow = rec["shadow"][ni, :, :, wi].mean(1) / length
                res["prequential"][f"{arm}|{q}|window{wi}"] = {
                    "realized": float(real.mean()),
                    "greedy_shadow": float(shadow.mean()),
                    "exploration_cost": float((shadow - real).mean()),
                }
            cum = rec["realized"][ni].sum(2).mean(1) / jobs
            res["prequential"][f"{arm}|{q}|cumulative"] = {"realized": float(cum.mean()), "ci": interval(cum, d)}
    for name, a, b in CONTRASTS:
        for ni, q in enumerate(noise):
            for pi, p in enumerate(prefixes):
                va = block_rate(col[a], "correct", n_rows, ni, pi)
                vb = block_rate(col[b], "correct", n_rows, ni, pi)
                res["contrasts"][f"{name}|{q}|{p}"] = contrast(va, vb, d)
            ca = col["failure_aware"]["realized"][ni].sum(2).mean(1) / jobs
            cu = col["uniform_random"]["realized"][ni].sum(2).mean(1) / jobs
            res["contrasts"][f"C7_prequential_vs_uniform|{q}|cumulative"] = contrast(ca, cu, d)
    return res
