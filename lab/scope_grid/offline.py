"""Hydra controller; separate fit/predict/grade, forecasts chained before any main executions."""

import os
import sqlite3
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.near_scope.build import invert
from lab.query_voice import worlds
from lab.query_voice.offline import BASE, ROOT, load, save
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import build, grid


def inputs(src, meta, role, rows):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(rows) == meta["roles"][role]["inputs"], "role")
    d = torch.load(f, weights_only=True, map_location="cpu")
    x = d["x"].double().numpy()
    z = d["z"].double().numpy().reshape(-1, 2, 2)
    m = z[..., 1] - z[..., 0]
    return x.reshape(-1, 2, x.shape[-1]).mean(1), (m[..., 0] - m[..., 1]) / 2


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="scope_grid")
def main(cfg):
    start = time.monotonic()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = Path(cfg.root)
    mode, part = cfg.mode.split("_")
    small = mode == "smoke"
    phase = "smoke" if small else "capture"
    job = root / "gpujob"
    src = job / "farm_voice" / phase
    meta = read(src / "manifest.json")
    p = root / mode
    out = p / part
    out.mkdir(exist_ok=False)
    lock = read(build.HERE / "lock.json")[phase]
    tasks = read(p / "tasks.json")
    bank = read(p / "bank.json")
    tiny = cfg.get("tiny", False)
    require(
        cfg.seed == 0 and cfg.wandb.mode == "disabled" and mode in ("smoke", "trial") and (small or not tiny), "config"
    )
    require(
        lock["bank"] == meta["bank"] == digest(bank)
        and lock["hashes"]["tasks"] == digest(tasks)
        and build.bank(tasks) == bank
        and meta["passed"]
        and sqlite3.sqlite_version == lock["sqlite"],
        "bank",
    )
    if not tiny:
        require(meta == read(job / (phase + "-seal.json")) and meta["parent"] == BASE and meta["git"] == git, "capture")
    if not small:
        require(
            read(root / "smoke/grade/receipt.json")["git"] == git
            and digest(read(job / "smoke-seal.json")) == meta["previous"],
            "smoke",
        )
    prev = None
    for k in ["fit", "predict", "grade"][: ["fit", "predict", "grade"].index(part)]:
        rec = read(p / k / "receipt.json")
        require(
            rec["git"] == git and rec["previous"] == prev and all(sha(p / k / f) == v for f, v in rec["files"].items()),
            "chain",
        )
        prev = digest(rec)
    if prev:
        require(prev == os.environ["PRIOR"], "exposure")
    if part == "grade":
        obs = np.array(
            [[worlds.costs(v, small or i % 53 == 0) for v in (t, invert(t))] for i, t in enumerate(tasks["audit"])]
        )
        save(out / "cost.npz", {"observations": obs})
        report = grid.report(load(p / "predict/scores.npz"), load(p / "predict/flags.npz"), obs[:, :, :2])
        write_json(out / "result.json", report)
        result = {"plans": 4 * len(obs), "digest": digest(report)}
    elif part == "fit":
        w = grid.weights(1 if small else 32, 64 if tiny else 4096)
        save(out / "frozen.npz", {"w": w})
        result = {"new_comparisons": 0}
    else:
        x, logits = inputs(src, meta, "audit", bank["audit"])
        scores, flags = grid.policies(x, load(p / "fit/frozen.npz")["w"], bank["audit"], logits)
        save(out / "scores.npz", scores)
        save(out / "flags.npz", flags)
        result = {"cases": len(x)}
    rec = {
        "git": git,
        "previous": prev,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "seconds": time.monotonic() - start,
        "files": {f.name: sha(f) for f in out.iterdir()},
        "result": result,
    }
    write_json(out / "receipt.json", rec)
    print(cfg.mode, result, round(rec["seconds"], 2))


if __name__ == "__main__":
    main()
