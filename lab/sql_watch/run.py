"""Paired experiment runner (Hydra). See lab/experiments/planned|refuted|successes 2026-12-16-sql-watch-*.md

pseudocode
    for each stream (own seeds, own practice and test jobs, all keys globally unique):
        execute BOTH plans for every job once (ticks exact, cpu min of reps); every answer checked against Python
        arms that learn run through a real `Store` in a scratch dir:
            for each batch of practice jobs:
                serve with the active reader (None = frozen); verify gate jobs and k targeted fit jobs by running the rival
                (cost of the rival plan is charged), sign, observe (replay verification), stage, gate, maybe promote
        every arm then decides the held-out test jobs from public descriptions only; costs are looked up afterwards
    write tasks, executed costs, per-arm decisions and per-stream metrics; report.py computes paired statistics
Test jobs never reach a learner. Gate receipts never reach a fit.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from . import arms as A
from .features import expert, frozen
from .learn import decide
from .policy import select_targets
from .receipt import role_of
from .store import Store
from .worlds import FAMILIES, REFERENCE, both, draw_jobs, job_id, key

ROOT = Path(__file__).resolve().parents[2]
DEV_SEED = 20261215  # pilot pool, never used in any stream


def streams_for(cfg):
    forbidden = set()
    draw_jobs(np.random.default_rng(DEV_SEED), 40, forbidden)  # reserve the development pool
    for o in cfg.reserve:  # the other mode's jobs are reserved so smoke and trial never share a key
        for i in range(int(o.streams)):
            r = np.random.default_rng([int(o.seed), i])
            draw_jobs(r, o.practice, forbidden)
            draw_jobs(r, o.test, forbidden)
    out = []
    for s in range(cfg.streams):
        rng = np.random.default_rng([int(cfg.seed_base), s])
        practice = draw_jobs(rng, cfg.practice_per_family, forbidden)
        test = draw_jobs(rng, cfg.test_per_family, forbidden)
        out.append({"stream": s, "practice": practice, "test": test})
    return out


def execute_all(stream, reps):
    cost = {}
    for j in stream["practice"] + stream["test"]:
        cost[job_id(j)] = both(j, reps=reps)
    return cost


def tix(c, plan, metric="ticks"):
    return c[plan]["ticks" if metric == "ticks" else "cpu_ns"]


def totals(jobs, cost, dec):
    t = sum(tix(cost[job_id(j)], d) for j, d in zip(jobs, dec))
    c = sum(tix(cost[job_id(j)], d, "cpu_ns") for j, d in zip(jobs, dec))
    return t, c


def run_learner(name, stream, cost, cfg, tmp, rng):
    """One learning arm through a real Store. Returns (final reader, log)."""
    metric = "cpu_ns" if name == "watch_cpu" else "ticks"
    replay = name != "watch_shuffled"
    store = Store(tmp / f"{name}-{stream['stream']}", metric=metric, replay=replay)
    nogate = name == "watch_nogate"
    served_reader = None
    log = {"batches": [], "verif_ticks": 0, "served_ticks": 0, "verified": 0}
    jobs = stream["practice"]
    for b0 in range(0, len(jobs), cfg.batch_size):
        batch = jobs[b0 : b0 + cfg.batch_size]
        decisions = [decide(served_reader, j) for j in batch]
        log["served_ticks"] += sum(tix(cost[job_id(j)], d) for j, d in zip(batch, decisions))
        belief = store.load_reader(store.status()["candidate"]) if store.status()["writer"] else None
        belief = belief if belief is not None else served_reader
        k = cfg.targets_per_batch
        if name in ("watch", "watch_cpu", "watch_nogate", "watch_shuffled"):
            pick = set(select_targets(batch, belief, k))
        elif name == "watch_random":
            fit = [i for i, j in enumerate(batch) if role_of(j) == "fit"]
            pick = set(rng.choice(fit, size=min(k, len(fit)), replace=False).tolist())
        elif name == "watch_all":
            pick = {i for i, j in enumerate(batch) if role_of(j) == "fit"}
        else:
            raise ValueError(name)
        pick |= {i for i, j in enumerate(batch) if role_of(j) == "gate"}
        idx = sorted(pick)
        chosen = [batch[i] for i in idx]
        costs = [cost[job_id(j)] for j in chosen]
        log["verif_ticks"] += sum(c[1 - decisions[i]]["ticks"] for i, c in zip(idx, costs))
        log.setdefault("verified_ids", []).extend(job_id(j) for j in chosen)
        log["verified"] += len(idx)
        if name == "watch_shuffled":  # labels attached to the wrong jobs, verifier bypassed in this control only
            costs = costs[1:] + costs[:1]
        store.compare(chosen, costs=costs)
        res = store.observe()
        entry = {"observe": res}
        if store.status()["writer"] and res["fit"]:
            digest = store.stage()
            cand = store.load_reader(digest)
            if nogate:
                served_reader = cand
                entry["promote"] = True
            else:
                v = store.promote(cfg.min_gate)
                entry["gate"] = v
                entry["promote"] = v["promote"]
                if v["promote"]:
                    served_reader = cand
            entry["candidate"] = cand
        log["batches"].append(entry)
    log["status"] = {k: v for k, v in store.status().items() if k != "fit_ids"}
    log["store"] = store
    log["served"] = served_reader
    return served_reader, log


def matched_bodies(store):
    return [
        json.loads(line)["body"]
        for line in (store.root / "receipts.jsonl").read_text().splitlines()
        if json.loads(line)["body"]["role"] == "fit"
    ]


def evaluate_stream(stream, cost, cfg, tmp):
    test = stream["test"]
    sid = stream["stream"]
    rng = np.random.default_rng([int(cfg.seed_base), sid, 7])
    dec = {}
    res = {}
    dec["frozen"] = [frozen(j) for j in test]
    dec["always_scan"] = [0] * len(test)
    dec["always_index"] = [1] * len(test)
    dec["oracle"] = [int(cost[job_id(j)][1]["ticks"] < cost[job_id(j)][0]["ticks"]) for j in test]
    dec["expert_prior"] = [expert(j) for j in test]
    logs = {}
    for name in ("watch", "watch_random", "watch_all", "watch_nogate", "watch_shuffled", "watch_cpu"):
        reader, log = run_learner(name, stream, cost, cfg, tmp, rng)
        dec[name] = [decide(reader, j) for j in test]
        logs[name] = log
    base = logs["watch"]["store"]
    fit_bodies = matched_bodies(base)
    coef = A.calibrate(fit_bodies)
    dec["expert_cal"] = [expert(j, coef) for j in test]
    tab = A.table_fit(fit_bodies)
    dec["table"] = [A.table_decide(j, tab) for j in test]
    # rejection check: the same shuffled receipts submitted to a verifying store
    shuf = logs["watch_shuffled"]["store"]
    ver = Store(tmp / f"verify-shuffled-{sid}", replay=True)
    (ver.root / "key").write_bytes(shuf.key)
    (ver.root / "receipts.jsonl").write_text((shuf.root / "receipts.jsonl").read_text())
    rej = ver.observe()
    # restart check: a clean store re-reading the same receipts rebuilds the identical snapshot
    clean = Store(tmp / f"restart-{sid}", replay=True)
    (clean.root / "key").write_bytes(base.key)
    (clean.root / "receipts.jsonl").write_text((base.root / "receipts.jsonl").read_text())
    clean.observe()
    same = clean.stage() == base.stage()
    for arm, d in dec.items():
        t, c = totals(test, cost, d)
        fam = {f: sum(tix(cost[job_id(j)], x) for j, x in zip(test, d) if j["family"] == f) for f in FAMILIES}
        opt = sum(
            tix(cost[job_id(j)], x) == min(tix(cost[job_id(j)], 0), tix(cost[job_id(j)], 1)) for j, x in zip(test, d)
        )
        optc = sum(
            tix(cost[job_id(j)], x, "cpu_ns")
            == min(tix(cost[job_id(j)], 0, "cpu_ns"), tix(cost[job_id(j)], 1, "cpu_ns"))
            for j, x in zip(test, d)
        )
        r = {
            "test_ticks": t,
            "test_cpu": c,
            "optimal": int(opt),
            "optimal_cpu": int(optc),
            "fam_ticks": fam,
            "dec": "".join(map(str, d)),
        }
        lg = logs.get(arm)
        if lg:
            r.update(
                served_ticks=lg["served_ticks"],
                verif_ticks=lg["verif_ticks"],
                verified=lg["verified"],
                verified_ids=lg["verified_ids"],
                promotions=lg["status"]["promotions"],
                rejected=lg["status"]["rejected"],
                snapshot_bytes=(lg["store"].root / "readers" / (lg["status"]["active"] + ".json")).stat().st_size
                if lg["status"]["active"]
                else 0,
            )
            ev = []
            for e in lg["batches"]:
                row = {"gate_n": e.get("gate", {}).get("n"), "promote": e.get("promote")}
                if "gate" in e:
                    row["gate"] = {k: e["gate"][k] for k in ("n", "gain", "improved", "regressed")}
                if "candidate" in e:
                    cd = [decide(e["candidate"], j) for j in test]
                    ct, cc = totals(test, cost, cd)
                    row["cand_test_ticks"] = ct
                    row["cand_test_cpu"] = cc
                ev.append(row)
            r["batches"] = ev
        res[arm] = r
    res["_checks"] = {
        "shuffled_receipts_rejected": rej["rejected"],
        "shuffled_receipts_accepted": rej["accepted"],
        "shuffled_receipts_submitted": logs["watch_shuffled"]["verified"],
        "restart_identical": bool(same),
        "watch_rejected": logs["watch"]["status"]["rejected"],
        "calibrated_coef": coef,
    }
    return res


def gates(streams, costs):
    ref = [
        (j, costs[s["stream"]][job_id(j)])
        for s in streams
        for j in s["practice"] + s["test"]
        if j["family"] == REFERENCE
    ]
    ok = sum(frozen(j) == int(c[1]["ticks"] < c[0]["ticks"]) for j, c in ref)
    keys = [key(j) for s in streams for j in s["practice"] + s["test"]]
    agree = {}
    for s in streams:
        for j in s["practice"] + s["test"]:
            c = costs[s["stream"]][job_id(j)]
            a, n = agree.get(j["family"], (0, 0))
            agree[j["family"]] = (a + int((c[1]["ticks"] < c[0]["ticks"]) == (c[1]["cpu_ns"] < c[0]["cpu_ns"])), n + 1)
    return {
        "reference_frozen_optimal": [ok, len(ref)],
        "keys_unique": len(keys) == len(set(keys)),
        "ticks_cpu_winner_agree": agree,
    }


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="2026-12-16-sql-watch-smoke")
def main(cfg):
    if cfg.wandb.mode != "disabled":
        raise SystemExit("W&B is waived for this study; set wandb.mode=disabled")
    out = Path(cfg.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite a finished run")
    out.mkdir(parents=True)
    t0 = time.process_time()
    streams = streams_for(cfg)
    tmp = Path(tempfile.mkdtemp(prefix="sqlwatch-run-"))
    costs, results = {}, {}
    try:
        for st in streams:
            costs[st["stream"]] = execute_all(st, cfg.cpu_reps)
            results[st["stream"]] = evaluate_stream(st, costs[st["stream"]], cfg, tmp)
            print("stream", st["stream"], "done", round(time.process_time() - t0, 1), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    g = gates(streams, costs)
    (out / "tasks.json").write_text(json.dumps(streams, separators=(",", ":")))
    (out / "costs.json").write_text(
        json.dumps(
            {str(s): {k: [[c["ticks"], c["cpu_ns"]] for c in v] for k, v in cs.items()} for s, cs in costs.items()},
            separators=(",", ":"),
        )
    )
    (out / "result.json").write_text(
        json.dumps(
            {
                "config": OmegaConf.to_container(cfg, resolve=True),
                "gates": g,
                "cpu_seconds": time.process_time() - t0,
                "streams": results,
            },
            separators=(",", ":"),
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )
    )
    print("gates", g)


if __name__ == "__main__":
    main()
