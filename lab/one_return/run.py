"""Mask all unchosen payoffs before fitting the single-reward address. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.return_gate import build, learn
from lab.return_gate import offline as base
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

STEPS = (4, 8, 16, 32, 48)


def mask(x, reader, cost, n, q, s):
    u = np.random.default_rng(s + 777100).integers(0, 2, size=48)
    j = np.arange(48)
    choices = learn.margin(x, reader[1:]) > 0
    plan = choices[j, u].astype(int)
    return np.column_stack([u, plan, cost[j, plan], n, q, np.full(48, 0.5)])


def fit(x, reader, log, s):
    require(
        log.shape == (48, 6) and np.isfinite(log).all() and np.all(log[:, 5] == 0.5), "only randomized observations"
    )
    u, a, c, n, q, p = log.T
    choices = learn.margin(x, reader[1:]) > 0
    require(
        np.isin(u, [0, 1]).all()
        and np.array_equal(choices[np.arange(48), u.astype(int)], a)
        and min(c) > 0
        and min(n) > 0,
        "logging drift",
    )
    keep = choices[:, 0] != choices[:, 1]
    order = learn.orders(x, reader, s)["uniform"]
    w = {}
    for k in STEPS:
        ix = order[:k]
        ix = np.sort(ix[keep[ix]])
        for label, b in [("center", 3 * q), ("plain", np.zeros(len(q)))]:
            y = (1 - 2 * u) * (100 * c / n - b) / p
            w[f"{label}.{k}"] = learn.ridge(x[ix], y[ix], reader[0])
    return w


def report(c, sc, base_scores, logs, train, ref, exercise):
    n = len(ref)
    best = c.min(2)
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    out = {}
    diff = np.sign(c[:, :, 0] - c[:, :, 1]).prod(1)
    flip = diff < 0
    stable = diff > 0
    for k in STEPS:
        spent = 0
        extra = 0
        both = 0
        informed = 0
        for i, r in enumerate(ref):
            sl = slice(48 * i, 48 * i + 48)
            v = learn.margin(exercise[sl], r)
            order = np.random.default_rng(6100 + i).permutation(48)
            ix = order[:k]
            t = train[sl]
            old = np.where(v[:, 0] > 0, v[:, 2], v[:, 1]) > 0
            costs = logs[sl, 2]
            spent += int(sum(costs[ix]))
            extra += int(sum(costs[ix] - t[ix, old[ix].astype(int)]))
            both += int(t[order[: k // 2]].sum())
            informed += int(sum((v[ix, 1] > 0) != (v[ix, 2] > 0)))
        stats = {"spent": spent, "extra": extra, "paired_spent": both, "disagree": informed}
        data = {"center": sc[f"center.{k}"], "plain": sc[f"plain.{k}"], "frozen": base_scores["frozen"]}
        if k != 48:
            data["paired"] = base_scores[f"uniform.{k // 2}.sign"]
        if k != 4 or "uniform.4.sign" in base_scores:
            data["paired_same_jobs"] = base_scores[f"uniform.{k}.sign"]
        for j, nm in enumerate(["trained", "transfer", "prior"]):
            vals = {}
            hit = {}
            risks = {}
            scores = {}
            base = {}
            for a, z in data.items():
                index = z[:, j * 2 : j * 2 + 2] > 0
                v = np.where(index, c[:, :, 1], c[:, :, 0])
                vals[a] = v
                hit[a] = v == best
                risks[a] = v / best - 1
                scores[a] = {
                    "regret": float(risks[a].mean()),
                    "optimal": int(hit[a].sum()),
                    "both": int(sum(hit[a].all(1) & flip)),
                    "false": int(sum((index[:, 0] != index[:, 1]) & stable)),
                    "ticks": int(v.sum()),
                }
            for a in data:
                if a == "center":
                    continue
                d = (risks[a] - risks["center"]).reshape(n, 32).mean(1)
                base[a] = {
                    "saved": float(d.mean()),
                    "ci": np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
                    "better": int((hit["center"] & ~hit[a]).sum()),
                    "worse": int((hit[a] & ~hit["center"]).sum()),
                    "up": int(sum(d > 0)),
                    "down": int(sum(d < 0)),
                }
            stats[nm] = {
                "scores": scores,
                "effects": base,
                "net_vs_frozen": int((vals["frozen"] - vals["center"]).sum()) - extra,
            }
        out[str(k)] = stats
    return out


def readers(d, ns):
    path = base.ROOT / "lab/experiments/results/2026-12-17-activation-addressing/compiled.npz"
    require(sha(path) == "3cf7917ae33198094a00e20ffb7665228136d43a99569261d568a470ee5f0fc6", "weights")
    old = base.load(path)
    return np.stack([np.vstack([old["gate"], v])[:, np.r_[np.arange(d), -1]] for v in old["values"][:ns]])


def captured(job, root, phase, role):
    src = job / "farm_voice" / phase
    bank = read(root / "bank.json")
    require(digest(bank) == read(build.HERE / "lock.json")[phase]["bank"], "bank")
    return base.inputs(src, read(src / "manifest.json"), role, bank[role])[0]


def sealed(root, stage, name):
    path = root / stage / name
    require(sha(path) == read(path.parent / "receipt.json")["files"][name], "checksum")
    return base.load(path)


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="one_return")
def main(cfg):
    start = time.monotonic()
    mode, stage = cfg.mode.split("_")
    root = Path(cfg.root)
    p = root / mode
    job = root / "gpujob"
    small = mode == "smoke"
    phase = "smoke" if small else "capture"
    n = 1 if small else 32
    out = p / "single" / stage
    out.mkdir(parents=True, exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    stages = ["mask", "fit", "predict", "grade"]
    require(cfg.wandb.mode == "disabled" and cfg.seed == 0 and mode in ("smoke", "trial"), "cfg")
    prev = None
    if not small:
        require(read(root / "smoke/single/grade/receipt.json")["git"] == git, "smoke")
    for k in stages[: stages.index(stage)]:
        a = p / "single" / k
        rec = read(a / "receipt.json")
        require(
            rec["previous"] == prev and rec["git"] == git and all(sha(a / f) == h for f, h in rec["files"].items()),
            "receipt",
        )
        prev = digest(rec)
    if prev:
        require(prev == os.environ["SINGLE_PRIOR"], "prior")
    if stage != "grade":
        require(not (p / "grade").exists(), "audit exposed")
    x = captured(job, p, phase, "audit" if stage == "predict" else "practice")
    r = readers(x.shape[1], n)
    blocks = [slice(i * 48, (i + 1) * 48) for i in range(n)]
    if stage == "mask":
        fb = sealed(p, "fit", "feedback.npz")["observations"][:, :2]
        tasks = read(p / "tasks.json")["practice"]
        N, Q = np.array([(t["n"], t["q"]) for t in tasks]).T
        rows = np.vstack([mask(x[b], r[i], fb[b], N[b], Q[b], i) for i, b in enumerate(blocks)])
        base.save(out / "log.npz", {"rows": rows})
    elif stage == "fit":
        rows = base.load(p / "single/mask/log.npz")["rows"]
        weights = [fit(x[b], r[i], rows[b], i) for i, b in enumerate(blocks)]
        base.save(out / "weights.npz", {k: np.stack([w[k] for w in weights]) for k in weights[0]})
    elif stage == "predict":
        base.save(out / "scores.npz", learn.predict(x, r, base.load(p / "single/fit/weights.npz")))
    else:
        result = report(
            sealed(p, "grade", "cost.npz")["observations"][:, :, :2],
            base.load(p / "single/predict/scores.npz"),
            sealed(p, "predict", "scores.npz"),
            base.load(p / "single/mask/log.npz")["rows"],
            sealed(p, "fit", "feedback.npz")["observations"][:, :2],
            r,
            x,
        )
        write_json(out / "result.json", result)
    receipt = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git": git,
        "previous": prev,
        "seconds": time.monotonic() - start,
        "files": {f.name: sha(f) for f in out.iterdir()},
    }
    write_json(out / "receipt.json", receipt)
    print(cfg.mode, round(receipt["seconds"], 3))


if __name__ == "__main__":
    main()
