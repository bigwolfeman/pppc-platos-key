"""Paired statistics over independent streams. Reads a finished run directory; never executes SQLite.

    python -m lab.sql_watch.report lab/experiments/results/2026-12-16-sql-watch/trial

pseudocode
    per stream s and arm a: T[s,a] = sum of executed ticks of the arm's choices on held-out test jobs
    reduction[s,a] = 1 - T[s,a]/T[s,frozen]                       # primary, ticks
    net[s,a]       = (T[s,frozen]-T[s,a]) - verification_ticks[s,a]   # what the verification spend bought on this test length
    95% interval: bootstrap 10,000 resamples of WHOLE streams, default_rng(0), percentile
    k/n: streams with reduction > 0; job level: test jobs where the arm chose the cheaper plan vs the frozen choice
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ARMS = [
    "watch",
    "watch_random",
    "watch_all",
    "watch_nogate",
    "watch_shuffled",
    "watch_cpu",
    "expert_cal",
    "expert_prior",
    "table",
    "always_index",
    "always_scan",
    "oracle",
]


def boot(x, draws=10000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load(d):
    d = Path(d)
    res = json.loads((d / "result.json").read_text())
    return res, json.loads((d / "tasks.json").read_text()), json.loads((d / "costs.json").read_text())


def fmt(t, pct=False):
    m, lo, hi = t
    if pct:
        return f"{100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    return f"{m:+,.0f} [{lo:+,.0f}, {hi:+,.0f}]"


def analyse(d):
    res, tasks, costs = load(d)
    S = res["streams"]
    ids = sorted(S, key=int)
    n = len(ids)
    out = {"n_streams": n, "gates": res["gates"], "arms": {}, "contrasts": {}, "promotion": {}, "checks": {}}
    T = {a: np.array([S[i][a]["test_ticks"] for i in ids], float) for a in ARMS + ["frozen"]}
    C = {a: np.array([S[i][a]["test_cpu"] for i in ids], float) for a in ARMS + ["frozen"]}
    V = {a: np.array([S[i][a].get("verif_ticks", 0) for i in ids], float) for a in ARMS}
    jobs_by_stream = {i: {"test": t["test"]} for t in tasks for i in [str(t["stream"])]}
    for a in ARMS:
        red = 1 - T[a] / T["frozen"]
        redc = 1 - C[a] / C["frozen"]
        net = (T["frozen"] - T[a]) - V[a]
        imp = reg = 0
        for i in ids:
            test = jobs_by_stream[i]["test"]
            from .worlds import job_id

            for j, df, da in zip(test, S[i]["frozen"]["dec"], S[i][a]["dec"]):
                c = costs[i][job_id(j)]
                cf, ca = c[int(df)][0], c[int(da)][0]
                imp += ca < cf
                reg += ca > cf
        out["arms"][a] = {
            "ticks_reduction": boot(red),
            "ticks_streams_better": int((red > 0).sum()),
            "cpu_reduction": boot(redc),
            "cpu_streams_better": int((redc > 0).sum()),
            "net_ticks_after_verification": boot(net),
            "net_streams_positive": int((net > 0).sum()),
            "jobs_improved": int(imp),
            "jobs_regressed": int(reg),
            "optimal_jobs": int(sum(S[i][a]["optimal"] for i in ids)),
            "optimal_jobs_cpu": int(sum(S[i][a]["optimal_cpu"] for i in ids)),
            "mean_test_ticks": float(T[a].mean()),
            "mean_verif_ticks": float(V[a].mean()),
            "mean_served_ticks": float(np.mean([S[i][a].get("served_ticks", 0) for i in ids])),
            "mean_verified": float(np.mean([S[i][a].get("verified", 0) for i in ids])),
            "promotions": float(np.mean([S[i][a].get("promotions", 0) for i in ids])),
            "snapshot_bytes": float(np.mean([S[i][a].get("snapshot_bytes", 0) for i in ids])),
        }
    out["frozen_mean_test_ticks"] = float(T["frozen"].mean())
    for a, b in [
        ("watch", "watch_random"),
        ("watch", "expert_cal"),
        ("watch", "table"),
        ("watch", "watch_nogate"),
        ("watch", "watch_all"),
        ("watch", "watch_shuffled"),
        ("watch", "always_index"),
        ("watch", "expert_prior"),
    ]:
        d = (T[b] - T[a]) / T["frozen"]
        out["contrasts"][f"{a}-{b}"] = {
            "reduction_diff": boot(d),
            "streams_a_better": int((d > 0).sum()),
            "streams_b_better": int((d < 0).sum()),
        }
    # reference family regression, per family reductions
    fam = {}
    for f in ["sum_eq", "exists_limit", "count_range", "cover2_sum", "order_limit"]:
        row = {}
        for a in ["watch", "expert_cal", "table", "always_index"]:
            fa = np.array([S[i][a]["fam_ticks"][f] for i in ids], float)
            ff = np.array([S[i]["frozen"]["fam_ticks"][f] for i in ids], float)
            row[a] = {
                "reduction": boot(1 - fa / ff),
                "streams_better": int((fa < ff).sum()),
                "streams_worse": int((fa > ff).sum()),
            }
        fam[f] = row
    out["families"] = fam
    # promotion policy: candidate vs the snapshot being served
    for arm in ("watch", "watch_random", "watch_nogate", "watch_shuffled"):
        t = {
            "promoted_better": 0,
            "promoted_worse": 0,
            "refused_better": 0,
            "refused_worse": 0,
            "ties": 0,
            "no_gate": 0,
        }
        for i in ids:
            active = S[i]["frozen"]["test_ticks"]
            for b in S[i][arm]["batches"]:
                if "cand_test_ticks" not in b:
                    continue
                g = b.get("gate")
                if g is None:  # nogate arm has no gate: skip
                    continue
                if g["n"] < 6 and not b["promote"]:
                    t["no_gate"] += 1
                delta = active - b["cand_test_ticks"]
                if delta == 0:
                    t["ties"] += 1
                else:
                    key = ("promoted_" if b["promote"] else "refused_") + ("better" if delta > 0 else "worse")
                    t[key] += 1
                if b["promote"]:
                    active = b["cand_test_ticks"]
        out["promotion"][arm] = t
    chk = [S[i]["_checks"] for i in ids]
    out["checks"] = {
        "shuffled_rejected": sum(sum(c["shuffled_receipts_rejected"].values()) for c in chk),
        "shuffled_accepted": sum(c["shuffled_receipts_accepted"] for c in chk),
        "shuffled_submitted": sum(c["shuffled_receipts_submitted"] for c in chk),
        "shuffled_reject_reasons": _merge([c["shuffled_receipts_rejected"] for c in chk]),
        "restart_identical": f"{sum(c['restart_identical'] for c in chk)}/{n}",
        "genuine_receipts_rejected": sum(sum(c["watch_rejected"].values()) for c in chk),
    }
    return out


def _merge(ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def render(o):
    n = o["n_streams"]
    L = [f"# Paired results over {n} independent streams\n", f"Gates: `{json.dumps(o['gates'])}`\n"]
    L.append(f"Frozen heuristic mean test ticks per stream: {o['frozen_mean_test_ticks']:,.0f}.\n")
    L.append(
        "| Arm | Tick reduction vs frozen [95% CI] | Streams better | CPU reduction [95% CI] | Net ticks after verification [95%] | Jobs better / worse than frozen | Optimal jobs (ticks) | Mean verification ticks | Verified jobs | Promotions |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a, r in o["arms"].items():
        L.append(
            f"| `{a}` | {fmt(r['ticks_reduction'], True)} | {r['ticks_streams_better']} / {n} | {fmt(r['cpu_reduction'], True)} | {fmt(r['net_ticks_after_verification'])} ({r['net_streams_positive']} / {n} > 0) | {r['jobs_improved']} / {r['jobs_regressed']} | {r['optimal_jobs']} | {r['mean_verif_ticks']:,.0f} | {r['mean_verified']:.1f} | {r['promotions']:.1f} |"
        )
    L.append(
        "\nPaired contrasts (positive = first arm executes fewer test ticks, fraction of the frozen stream total):\n"
    )
    L.append("| Contrast | Difference [95%] | Streams first better / second better |")
    L.append("|---|---:|---:|")
    for k, r in o["contrasts"].items():
        L.append(f"| `{k}` | {fmt(r['reduction_diff'], True)} | {r['streams_a_better']} / {r['streams_b_better']} |")
    L.append("\nPer family tick reduction vs frozen (watch, calibrated expert, table, always index):\n")
    L.append("| Family | watch | expert_cal | table | always_index |")
    L.append("|---|---:|---:|---:|---:|")
    for f, row in o["families"].items():
        L.append(
            f"| `{f}` | "
            + " | ".join(
                f"{fmt(row[a]['reduction'], True)} ({row[a]['streams_better']}/{row[a]['streams_worse']})"
                for a in ["watch", "expert_cal", "table", "always_index"]
            )
            + " |"
        )
    L.append(
        "\nPromotion gate versus what the candidate then did on held-out test jobs (candidate vs the snapshot being served, checkpoint level):\n"
    )
    L.append("| Arm | promoted and better | promoted and worse | refused and better | refused and worse | ties |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for a, t in o["promotion"].items():
        L.append(
            f"| `{a}` | {t['promoted_better']} | {t['promoted_worse']} | {t['refused_better']} | {t['refused_worse']} | {t['ties']} |"
        )
    L.append(f"\nChecks: `{json.dumps(o['checks'])}`")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    d = Path(sys.argv[1])
    o = analyse(d)
    (d / "analysis.json").write_text(json.dumps(o, indent=1))
    (d / "paired.md").write_text(render(o))
    print(render(o))
