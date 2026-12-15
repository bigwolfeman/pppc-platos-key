"""Stages train -> prepare -> read -> grade, each a separate process chained by receipt hashes. See PROTOCOL.md."""

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.farm_challenge import expert
from lab.farm_search import cohort as base
from lab.farm_search import policy, stats
from lab.farm_search.engine import rollout
from lab.farm_search.run import filehash
from lab.strong_repair import cohort, learn
from lab.voice_transfer.prepare import read, require

STAGES = ("train", "prepare", "read", "grade")
LEARNED = ("repair", "crop_only", "no_fallback", "inverted")
ARMS = ("expert4", "repair", "crop_only", "no_fallback", "inverted", "weak_swap")
OLD = base.ROOT / "lab/experiments/results/2026-12-15-farm-proposal-construction"
VISIBLE = {
    "task_id",
    "difficulty",
    "initial_money",
    "farmland_count",
    "duration_days",
    "available_crops",
    "crop_catalog",
    "rules",
}
N = {3: 64, 5: 128}


def old_weights():
    src = OLD / "weights/learned.npz"
    require(filehash(src) == read(OLD / "receipts/trial-train.json")["result"]["weights"]["learned"], "checkpoint")
    return policy.restore(src)


def train(out, mode):
    start = time.process_time()
    tasks, public = cohort.make(mode, ["practice3", "practice5"])
    bench = base.pinned()[0].FarmBenchmark([0])
    pairs, log, calls = learn.forks(public, lambda i, b, p: base.execute(bench, tasks[i], b, p))
    budget = len(public) * (4 + 3 * 12)
    require(0 < calls["rollouts"] <= budget, "fork budget")
    weights, curves, counts = {}, {}, {}
    for name in LEARNED:
        weights[name], curves[name], counts[name] = learn.fit(pairs, name)
    (out / "weights").mkdir()
    hashes = {}
    for name, w in weights.items():
        path = out / "weights" / (name + ".npz")
        np.savez(path, **w)
        back = policy.restore(path)
        require(all(np.array_equal(v, back[k]) for k, v in w.items()), "checkpoint mismatch")
        hashes[name] = filehash(path)
    forks = [f for r in log for f in r["forks"]]
    opp = {
        "tasks": len(public),
        "forks": len(forks),
        "forks_with_strict_raw_gap": sum(len(set(f["end"])) > 1 for f in forks),
        "forks_with_strict_kept_gap": sum(len(set(f["kept"])) > 1 for f in forks),
        "tasks_head0_best_alone": sum(r["own"] > r["fallback"] for r in log),
        "tasks_raw_improves_on_fallback": sum(any(max(f["end"]) > r["fallback"] for f in r["forks"]) for r in log),
        "tasks_raw_improves_on_own": sum(any(max(f["end"]) > r["own"] for f in r["forks"]) for r in log),
    }
    write_json(out / "forks.json", log)
    write_json(out / "losses.json", curves)
    write_json(
        out / "pairs.json", [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in p.items()} for p in pairs]
    )
    return {
        "weights": hashes,
        "calls": calls,
        "counts": counts,
        "opportunities": opp,
        "loss_first_last": {k: [v[0], v[-1]] for k, v in curves.items()},
        "cpu_seconds": time.process_time() - start,
    }


def prepare(out, mode):
    tasks, public = cohort.make(mode, ["test3", "test5"])
    write_json(out / "public.json", public)
    write_json(out / "private.json", tasks)
    return {"n": len(public), "public": digest(public), "private": digest(tasks)}


def rule(h, arm, w):
    if h != learn.SLOT or arm == "expert4":
        return learn.expert_adjust(h)
    if arm == "weak_swap":
        return lambda x: policy.forward(w["old"], x)
    return lambda x: expert.adjust(h, x) + policy.forward(w[arm], x, arm == "crop_only")


def slot_proposal(v, arm, w):
    """Four trajectories: expert heads minus the slot, plus the slot head under the arm's rule."""
    start = time.process_time()
    plans, cash = [], []
    for h in policy.HEADS:
        plan, profit, _ = rollout(v, h, adjust=rule(h, arm, w))
        plans.append(policy.encode(plan))
        cash.append(profit)
    best = int(np.argmax(cash))
    elapsed = time.process_time() - start
    require(elapsed <= 1.0, "time cap")
    return {
        "body": plans[best],
        "head": best,
        "profit": cash[best],
        "cash": cash,
        "hashes": list(map(policy.sha, plans)),
        "unique": len(set(plans)),
        "seconds": elapsed,
    }


def select(out, public, train_dir, hashes):
    w = {}
    for name in LEARNED:
        src = train_dir / "weights" / (name + ".npz")
        require(filehash(src) == hashes[name], "changed checkpoint")
        w[name] = policy.restore(src)
    w["old"] = old_weights()
    plans = []
    for i, v in enumerate(public):
        require(set(v) == VISIBLE, "unexpected field")
        order = ARMS[i % len(ARMS) :] + ARMS[: i % len(ARMS)]
        arms = {a: slot_proposal(v, a, w) for a in order}
        for a in arms.values():
            require(
                a["head"] == int(np.argmax(a["cash"])) and policy.sha(a["body"]) == a["hashes"][a["head"]], "invalid"
            )
        plans.append({"id": v["task_id"], "arms": arms})
    write_json(out / "proposals.json", plans)
    return {"n": len(plans), "seal": digest(plans)}


def summarize(rows):
    out = {}
    for d, n in N.items():
        sub = sorted([r for r in rows if r["difficulty"] == d], key=lambda r: r["id"])
        require(len(sub) == n, "size")
        idx = np.random.default_rng(0).integers(0, n, (10000, n))
        ref = {a: stats._contrast(sub, a, "expert4", idx) for a in ARMS if a != "expert4"}
        pair = {
            f"repair_vs_{b}": stats._contrast(sub, "repair", b, idx)
            for b in ("crop_only", "weak_swap", "no_fallback", "inverted")
        }
        slot = {a: sum(r["arms"][a]["head"] == learn.SLOT for r in sub) for a in ARMS}
        rep, e4 = [r["arms"]["repair"]["profit"] for r in sub], [r["arms"]["expert4"]["profit"] for r in sub]
        solo = [r["arms"]["expert4"]["cash"][0] > max(r["arms"]["expert4"]["cash"][1:]) for r in sub]
        out[f"d{d}"] = {
            "arms": {a: stats._arm_table(sub, a) for a in ARMS},
            "vs_expert4": ref,
            "paired_controls": pair,
            "slot_won": slot,
            "regressions_where_removed_head_mattered": sum(s and r < e for s, r, e in zip(solo, rep, e4, strict=True)),
            "removed_head_was_uniquely_best": int(sum(solo)),
            "repair_changed_profit_fraction": float(np.mean([r != e for r, e in zip(rep, e4, strict=True)])),
        }
    return out


def grade(out, plans, tasks):
    bench = base.pinned()[0].FarmBenchmark([0])
    rows = []
    for t, r in zip(tasks, plans, strict=True):
        require(t["task_id"] == r["id"] and set(r["arms"]) == set(ARMS), "identity")
        arms, seen = {}, {}
        for a, m in r["arms"].items():
            h = policy.sha(m["body"])
            y = base.execute(bench, t, m["body"], m["profit"])
            require(seen.setdefault(h, y) == y, "nonrepeatable")
            arms[a] = {
                **y,
                "plan": h,
                "unique": m["unique"],
                "proposals": 4,
                "seconds": m["seconds"],
                "head": m["head"],
                "cash": m["cash"],
            }
        rows.append({"id": r["id"], "difficulty": t["difficulty"], "arms": arms})
    write_json(out / "rows.json", rows)
    if len(rows) == sum(N.values()):
        write_json(out / "result.json", summarize(rows))
    return {
        "completed": len(ARMS) * len(rows),
        "official_runs_distinct_plans": len({h for r in rows for h in (a["plan"] for a in r["arms"].values())}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--mode", choices=("smoke", "trial"), required=True)
    ap.add_argument("--stage", choices=STAGES, required=True)
    a = ap.parse_args()
    start = time.monotonic()
    root = Path(a.root) / a.mode
    out = root / a.stage
    require(os.environ.get("OMP_NUM_THREADS") == "1", "threads")
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "dirty tree")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if a.mode == "trial":
        gate = read(root.parent / "smoke/grade/receipt.json")
        require(gate["git"] == git and gate["passed"], "smoke")
    prev, past = None, {}
    out.mkdir(parents=True, exist_ok=False)
    for k in STAGES[: STAGES.index(a.stage)]:
        r = read(root / k / "receipt.json")
        require(r["passed"] and r["previous"] == prev and r["git"] == git and r["stage"] == k, "broken chain")
        prev = digest(r)
        past[k] = r["result"]
    if prev:
        require(prev == os.environ["PRIOR"], "unsealed")
    if a.stage == "train":
        result = train(out, a.mode)
    elif a.stage == "prepare":
        result = prepare(out, a.mode)
    elif a.stage == "read":
        pub = read(root / "prepare/public.json")
        require(digest(pub) == past["prepare"]["public"], "public role")
        result = select(out, pub, root / "train", past["train"]["weights"])
    else:
        plans, tasks = read(root / "read/proposals.json"), read(root / "prepare/private.json")
        require(digest(tasks) == past["prepare"]["private"] and digest(plans) == past["read"]["seal"], "changed")
        result = grade(out, plans, tasks)
    rec = {
        "passed": True,
        "git": git,
        "stage": a.stage,
        "mode": a.mode,
        "seconds": time.monotonic() - start,
        "pin": base.farm.PIN,
        "previous": prev,
        "result": result,
        "files": {p.name: filehash(p) for p in sorted(out.glob("*.json"))},
    }
    write_json(out / "receipt.json", rec)
    print(a.mode, a.stage, round(rec["seconds"], 2), digest(rec))


if __name__ == "__main__":
    main()
