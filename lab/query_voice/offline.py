"""New process for each step. Inputs, teacher, reader and evaluation linked by digests."""

import os
import sqlite3
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.active_voice.run import BASE, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import learn, score, worlds


def save(p, obj):
    np.savez(p, **obj)
    v = load(p)
    require(all(np.array_equal(a, v[k]) for k, a in obj.items()), "roundtrip")


def load(p):
    with np.load(p, allow_pickle=False) as f:
        v = dict(f)
    require(all(np.isfinite(a).all() for a in v.values()), "nonfinite")
    return v


def inputs(src, meta, role, bank):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(bank) == meta["roles"][role]["inputs"], "vectors")
    d = torch.load(f, weights_only=True, map_location="cpu")
    m = len(bank) // 2
    x = d["x"].float().numpy().reshape(m, 2, 4, -1)
    z = d["z"].double().numpy().reshape(m, 2, 2)
    fields = learn.coords([worlds.parse(r["prompt"]) for r in bank[::2]])
    return x, z, fields


def fit(root, out, src, meta, tasks, bank, small):
    ns = len(tasks["source"])
    x, _z, y = inputs(src, meta, "practice", bank["practice"])
    w = learn.states(x[:ns].astype("d"), y[:ns])
    save(out / "state.npz", w)
    data = learn.apply(x[ns:].astype("d"), y[ns:], w)
    train = tasks["matched"] + tasks["separate"]
    cost = np.array([worlds.costs(t, small) for t in train])
    save(out / "feedback.npz", {"observations": cost})
    target = (cost[:, 0] - cost[:, 1]) * 100 / np.array([a["n"] for a in train])
    weights = learn.fit(data, target)
    save(out / "weights.npz", weights)
    return {"plans": 2 * len(train), "n": len(weights), "source": ns}


def predict(root, out, src, meta, bank, small):
    w = load(root / "fit/state.npz")
    weights = load(root / "fit/weights.npz")
    x, z, y = inputs(src, meta, "audit", bank["audit"])
    n = 1 if small else 32
    length = len(y) // 2
    require(np.array_equal(y[:length], y[length:]), "wordings")
    diagnostics = {}
    for i, name in enumerate(["standard", "changed"]):
        s = slice(i * length, (i + 1) * length)
        xx = x[s].astype("d")
        data = learn.apply(xx, y[s], w)
        sc = learn.predict(data, weights, y[s], z[s], n)
        save(out / (name + ".npz"), sc)
        est = learn.represent(xx, y[s], w)["translated"]
        actual = y[s]
        diagnostics[name] = {
            "r2": (1 - np.sum((est - actual) ** 2, axis=0) / np.sum((actual - actual.mean(0)) ** 2, axis=0)).tolist()
        }
    return diagnostics


def grade(root, out, tasks, small):
    cost = np.array([worlds.costs(t, small or i % 97 == 0) for i, t in enumerate(tasks["audit"])])
    save(out / "cost.npz", {"observations": cost})
    vals = {}
    for name in ["standard", "changed"]:
        vals[name] = score.evaluate(cost[:, :2], load(root / f"predict/{name}.npz"), small)
    write_json(out / "result.json", vals)
    return {"result": digest(vals), "plans": len(cost) * 2, "reversals": vals["standard"]["reversals"]}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="query_voice")
def main(cfg):
    start = time.monotonic()
    base = Path(cfg.root)
    mode, stage = cfg.mode.split("_")
    small = mode == "smoke"
    tiny = bool(cfg.get("tiny", False))
    phase = "smoke" if small else "capture"
    root = base / mode
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    job = base / "gpujob"
    src = job / "farm_voice" / phase
    meta = read(src / "manifest.json")
    info = read(worlds.HERE / "lock.json")[phase]
    bank = read(root / "bank.json")
    tasks = read(root / "tasks.json")
    out = root / stage
    out.mkdir(exist_ok=False)
    require(
        mode in ("trial", "smoke") and cfg.seed == 0 and cfg.wandb.mode == "disabled" and (small or not tiny), "config"
    )
    require(
        sqlite3.sqlite_version == info["sqlite"]
        and digest(tasks) == info["hashes"]["tasks"]
        and digest(bank) == meta["bank"] == info["bank"]
        and meta["passed"]
        and worlds.bank(tasks) == bank,
        "setup",
    )
    if not tiny:
        require(meta == read(job / (phase + "-seal.json")) and meta["git"] == git and meta["parent"] == BASE, "parent")
    if not small:
        require(
            meta["previous"] == digest(read(job / "smoke-seal.json"))
            and read(base / "smoke/grade/receipt.json")["git"] == git,
            "smoke",
        )
    previous = None
    for part in ["fit", "predict", "grade"][: ["fit", "predict", "grade"].index(stage)]:
        path = root / part
        r = read(path / "receipt.json")
        require(
            r["git"] == git and r["previous"] == previous and all(sha(path / k) == h for k, h in r["files"].items()),
            "chain",
        )
        previous = digest(r)
    if previous:
        require(previous == os.environ["PRIOR"], "seal")
    if stage == "fit":
        result = fit(root, out, src, meta, tasks, bank, small)
    elif stage == "predict":
        result = predict(root, out, src, meta, bank, small)
    else:
        result = grade(root, out, tasks, small)
    rec = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "mode": cfg.mode,
        "git": git,
        "previous": previous,
        "files": {f.name: sha(f) for f in out.iterdir()},
        "seconds": time.monotonic() - start,
        "result": result,
        "sqlite": sqlite3.sqlite_version,
    }
    write_json(out / "receipt.json", rec)
    print(cfg.mode, result, round(rec["seconds"], 3))


if __name__ == "__main__":
    main()
