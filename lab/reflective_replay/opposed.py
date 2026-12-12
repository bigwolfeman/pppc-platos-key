"""New-world test: reverse motions, not targets. See opposed motion rehearsal filing.

Reconstruct from observations; score candidates; take four and their opposites or controls.
Fit each agent from eight rows only. Reveal simulator truth only to the final evaluator.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np

from platokey.stats import paired_diff

from .dynamics import NOMINAL, fit, fresh_test, make_world, predict
from .night import _local, _order
from .run import ROOT, forecast, outcome, require


def reflect(x):
    return x * np.array([-1.0, -1.0, -1.0, -1.0, 1.0])


def prepare(prior, wake, pool, perm, center):
    teacher = fit(center, wake, 1.0)
    xy = predict(teacher, pool)[:, :2]
    mine = _local(prior, pool, xy)
    a, b = [_local(fit(center, half, 1.0), pool, xy) - mine for half in np.split(wake, 2)]
    order = _order((a * b).sum(axis=1))
    hard = pool[order[:4]]
    other = perm[~np.isin(perm, order[:4])][:4]
    random = pool[perm[:4]]
    sets = {
        "top": pool[order[:8]],
        "opposed": np.vstack([hard, reflect(hard)]),
        "repeated": np.vstack([hard, hard]),
        "mixed": np.vstack([hard, pool[other]]),
        "uniform": pool[perm[:8]],
        "uniform_opposed": np.vstack([random, reflect(random)]),
    }
    models = {"base": prior, "full": fit(prior, wake, 2.0), "teacher": teacher}
    for arm, states in sets.items():
        require(
            states.shape == (8, 5) and len(set(map(tuple, states))) == (4 if arm == "repeated" else 8),
            "wrong update budget",
        )
        if arm in ("opposed", "uniform_opposed"):
            require(np.array_equal(states[4:], reflect(states[:4])), "not opposed")
        records = np.column_stack([states, predict(teacher, states)])
        models[arm] = fit(prior, records, 2.0)
    require(all(np.isfinite(m).all() for m in models.values()), "invalid fit")
    return models, order[:8].tolist()


def simulate(index, smoke):
    seed = np.random.SeedSequence([17102 if smoke else 20261212, index])
    gen, night, test = map(np.random.default_rng, seed.spawn(3))
    truth, priors, mods, wake, pool = make_world(gen)
    perm = night.permutation(len(pool))
    frozen = {}
    for i, prior in enumerate(priors):
        for condition, center in [("shared", NOMINAL), ("personal", prior)]:
            frozen[i, condition] = prepare(prior, wake, pool, perm, center)
    states = fresh_test(test)
    seen = set(map(tuple, np.vstack([wake[:, :5], pool, reflect(pool)])))
    require(seen.isdisjoint(map(tuple, states.reshape(-1, 5))), "audit overlap")
    ref = forecast(truth, states)
    goals = states[:, :, 4]
    feasible = outcome(ref, ref, goals)
    rows = []
    for (i, condition), (models, top) in frozen.items():
        before = outcome(forecast(priors[i], states), ref, goals)
        data = {}
        for arm, theta in models.items():
            pred = forecast(theta, states)
            require(np.isfinite(pred).all(), "invalid prediction")
            hits = outcome(pred, ref, goals)
            require(not (hits & ~feasible).any(), "impossible hit")
            data[arm] = {
                "z": float(np.mean((pred[:, :, 2] - ref[:, :, 2]) ** 2)),
                "success": int(hits.sum()),
                "fixed": int((hits & ~before).sum()),
                "broken": int((before & ~hits).sum()),
            }
        rows.append(
            {
                "world": index,
                "learner": i,
                "condition": condition,
                "module": int(mods[i]),
                "top": top,
                "uniform": perm[:8].tolist(),
                "oracle": int(feasible.sum()),
                "metrics": data,
            }
        )
    return rows


def aggregate(rows, condition):
    records = sorted((r for r in rows if r["condition"] == condition), key=lambda r: (r["world"], r["learner"]))
    n = len(records) // 2
    require(
        [(r["world"], r["learner"]) for r in records] == [(w, i) for w in range(n) for i in (0, 1)], "incomplete worlds"
    )
    means, counts = {}, {}
    for name in records[0]["metrics"]:
        cells = [r["metrics"][name] for r in records]
        means[name] = np.array([m["z"] for m in cells]).reshape(-1, 2).mean(axis=1)
        counts[name] = {
            "z": float(means[name].mean()),
            **{k: sum(m[k] for m in cells) for k in ("success", "fixed", "broken")},
        }
    contrasts = {}
    for other in ("top", "uniform_opposed", "mixed", "uniform", "repeated"):
        a, b = means["opposed"], means[other]
        contrasts[other] = {**paired_diff(a, b), "lower_worlds": int(sum(a < b))}
    return {
        "arms": counts,
        "opposed_minus": contrasts,
        "decisions": len(records) * 128,
        "worlds": n,
        "oracle_success": sum(r["oracle"] for r in records),
    }


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="opposed_motion")
def main(cfg):
    start = time.monotonic()
    require(cfg.mode in ("smoke", "registered"), "unknown mode")
    smoke = cfg.mode == "smoke"
    folder = Path(cfg.output)
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "do not overwrite runs")
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if not smoke:
        require(not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]), "dirty checkout")
    rows = []
    with (folder / "rows.jsonl").open("x") as f:
        for i in range(3 if smoke else 256):
            for row in simulate(i, smoke):
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                rows.append(row)
    report = {"git": sha, "config": dict(cfg), "seed": 17102 if smoke else 20261212, "numpy": np.__version__}
    if not smoke:
        report.update({k: aggregate(rows, k) for k in ("shared", "personal")})
    report["seconds"] = time.monotonic() - start
    (folder / "result.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("gates passed", folder)


if __name__ == "__main__":
    main()
