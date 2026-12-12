"""One preregistered comparison: same world and log, swap which learner sets the curriculum.

Generate experience -> freeze updates without simulator calls -> intervene on fresh states
-> aggregate both learners within world -> bootstrap independent worlds, not actions.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np

from platokey.stats import paired_diff

from .dynamics import COMMANDS, TOL, fit, fresh_test, make_world, predict
from .night import ARMS, MODELS, rehearse

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checks(models, info, priors, wake, proposals):
    require(set(models) == set(MODELS), "wrong arms")
    require(all(v.shape == (2, 3, 4) and np.isfinite(v).all() for v in models.values()), "invalid fit")
    require(np.array_equal(models["base"], priors), "base changed")
    require(np.allclose(models["self_confirm"], priors, rtol=0, atol=1e-10), "self confirmation changed prior")
    ix = info["indices"]
    require(np.array_equal(ix["own"][::-1], ix["partner"]), "not a yoked comparison")
    success = np.abs(wake[:, 7] - wake[:, 4]) <= TOL
    require(success.any(), "no successful waking transition")
    for arm in ARMS:
        pool = wake if arm in ("positive", "observed") else proposals
        indices = np.asarray(ix[arm])
        require(indices.shape == (2, 8) and np.issubdtype(indices.dtype, np.integer), "wrong sample budget")
        require(indices.min() >= 0 and indices.max() < len(pool), "bad selection")
        if arm == "positive":
            require(success[indices].all(), "positive replay included a failure")
        for agent, selected in enumerate(indices):
            if arm not in ("positive", "observed", "self_confirm"):
                x = proposals[selected]
                common = np.column_stack((x, predict(models["reconstruction"][0], x)))
                require(
                    np.allclose(models[arm][agent], fit(priors[agent], common, 2.0), rtol=0, atol=1e-10),
                    "imagined labels or update differed between arms",
                )
            expected = min(8, int(success.sum())) if arm == "positive" else 8
            require(len(set(selected)) == expected, "unjustified duplicate example")


def forecast(theta, states):
    return predict(theta, states.reshape(-1, 5)).reshape(*states.shape[:2], 3)


def outcome(predictions, truth, goal):
    action = np.argmin(np.abs(predictions[:, :, 2] - goal), axis=1)
    actual = truth[np.arange(len(action)), action, 2]
    return np.abs(actual - goal[:, 0]) <= TOL


def world(index, *, smoke=False):
    # Independent child streams keep test scenes fixed even if a policy uses a different number of draws.
    seed = np.random.SeedSequence([17001 if smoke else 20261211, index])
    gen, night, test = map(np.random.default_rng, seed.spawn(3))
    truth, priors, injected, wake, proposals = make_world(gen)
    for a in (priors, wake, proposals):
        a.flags.writeable = False
    models, info = rehearse(priors, wake, proposals, night)
    checks(models, info, priors, wake, proposals)
    states = fresh_test(test)
    require(states.shape == (128, 9, 5) and np.all(states[:, :, 2] == COMMANDS), "incomplete interventions")
    pools = [set(map(tuple, x)) for x in (wake[:, :5], proposals, states.reshape(-1, 5))]
    require(all(pools[i].isdisjoint(pools[j]) for i, j in [(0, 1), (0, 2), (1, 2)]), "overlapping states")
    ref = forecast(truth, states)
    require(np.isfinite(ref).all(), "nonfinite outcomes")
    goal = states[:, :, 4]
    oracle = outcome(ref, ref, goal)
    rows = []
    for i in range(2):
        before = outcome(forecast(priors[i], states), ref, goal)
        metrics = {}
        for arm, pair in models.items():
            pred = forecast(pair[i], states)
            require(np.isfinite(pred).all(), "nonfinite forecasts")
            ok = outcome(pred, ref, goal)
            require(not (ok & ~oracle).any(), "impossible success")
            ex, ey, ez = np.mean((pred - ref) ** 2, axis=(0, 1))
            metrics[arm] = {
                "x": float(ex),
                "y": float(ey),
                "z": float(ez),
                "success": int(ok.sum()),
                "fixed": int((ok & ~before).sum()),
                "broken": int((~ok & before).sum()),
            }
        rows.append(
            {
                "world": index,
                "agent": i,
                "injected": int(injected[i]),
                "diagnosed": int(info["diagnosed"][i]),
                "oracle": int(oracle.sum()),
                "metrics": metrics,
            }
        )
    return rows, info


def summary(rows):
    n = len(rows)

    def vals(arm, key):
        return np.array([r["metrics"][arm][key] for r in rows]).reshape(-1, 2).mean(axis=1)

    def compare(a, b, key="z"):
        x, y = vals(a, key), vals(b, key)
        if key == "success":
            x, y = x / 128, y / 128
        return {**paired_diff(x, y), "lower_worlds": int(sum(x < y)), "higher_worlds": int(sum(x > y))}

    arms = {}
    for arm in MODELS:
        m = [row["metrics"][arm] for row in rows]
        arms[arm] = {key: float(np.mean([r[key] for r in m])) for key in ("x", "y", "z")}
        arms[arm].update({key: sum(r[key] for r in m) for key in ("success", "fixed", "broken")})
    return {
        "worlds": n // 2,
        "learners": n,
        "decisions": 128 * n,
        "command_forecasts_per_arm": 128 * 9 * n,
        "correct_module": sum(r["diagnosed"] == r["injected"] for r in rows),
        "oracle_success": sum(r["oracle"] for r in rows),
        "arms": arms,
        "own_minus_partner_z": compare("own", "partner"),
        "own_minus_endpoint_z": compare("own", "endpoint"),
        "own_minus_base_success": compare("own", "base", "success"),
    }


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="reflective_replay")
def main(cfg):
    start = time.monotonic()
    require(cfg.mode in ("smoke", "registered"), "unknown mode")
    smoke = cfg.mode == "smoke"
    folder = Path(cfg.output)
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "never overwrite a run")
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if not smoke:
        require(not subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"]), "dirty repository")
    rows = []
    with (folder / "rows.jsonl").open("x") as result, (folder / "selection.jsonl").open("x") as trace:
        for j in range(3 if smoke else 256):
            pair, info = world(j, smoke=smoke)
            rows.extend(pair)
            for row in pair:
                result.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            trace.write(json.dumps({"world": j, **info}, allow_nan=False, sort_keys=True) + "\n")
    report = {
        "git": sha,
        "mode": cfg.mode,
        "numpy": np.__version__,
        "config": dict(cfg),
        "protocol_sha256": hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest(),
        "seed": 17001 if smoke else 20261211,
        "seconds": time.monotonic() - start,
    }
    if not smoke:
        report.update(summary(rows))
    (folder / "result.json").write_text(json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n")
    print("gates passed:", len(rows) // 2, "worlds;", folder)


if __name__ == "__main__":
    main()
