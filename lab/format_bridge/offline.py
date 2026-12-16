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
from lab.query_voice import learn, worlds
from lab.query_voice.offline import BASE, ROOT, load, save
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import analysis, build


def previous(small):
    p = Path(os.environ["SOURCE_WEIGHTS"])
    s = read(ROOT / "lab/experiments/results/2026-12-16-sqlite-conditional-reader/receipts/trial-fit.json")
    require(all(sha(p / f) == s["files"][f] for f in ("state.npz", "weights.npz")), "source weights")
    w = load(p / "state.npz")
    r = {k: v[:1] if small else v for k, v in load(p / "weights.npz").items()}
    return w, r


def inputs(src, meta, role, rows):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(rows) == meta["roles"][role]["inputs"], "role")
    d = torch.load(f, weights_only=True, map_location="cpu")
    x = d["x"].double().numpy()
    z = d["z"].double().numpy().reshape(9, -1, 2, 2)
    m = z[..., 1] - z[..., 0]
    return x.reshape(9, -1, 2, x.shape[-1]).mean(2), (m[..., 0] - m[..., 1]) / 2


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="format_bridge")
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
        and build.render(tasks) == bank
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
        cost = np.array([worlds.costs(v, small or i % 67 == 0) for i, v in enumerate(tasks["audit"])])
        save(out / "cost.npz", {"observations": cost})
        report = analysis.report(load(p / "predict/scores.npz"), cost[:, :2])
        write_json(out / "result.json", report)
        result = {"plans": 2 * len(cost), "digest": digest(report)}
    else:
        role = "practice" if part == "fit" else "audit"
        w, r = previous(small)
        x, m = inputs(src, meta, role, bank[role])
        fields = learn.coords([(t["n"], t["q"], t["p"]) for t in tasks[role]])
        d = x.shape[-1]
        require(d == (64 if tiny else 4096), "width")
        if part == "fit":
            z = (x - w["mean"][:d]) @ w["basis"][:d, :4] + w["bias"]
            cal = analysis.maps(z, fields)
            save(out / "cal.npz", cal)
            result = {"anchors": len(fields)}
        else:
            scores = analysis.predict(x, m, fields, w, r, load(p / "fit/cal.npz"))
            save(out / "scores.npz", scores)
            result = {"cases": len(fields), "views": len(x)}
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
