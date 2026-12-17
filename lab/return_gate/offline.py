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

from . import build, learn, stats


def inputs(src, meta, role, rows):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(rows) == meta["roles"][role]["inputs"], "role")
    d = torch.load(f, weights_only=True, map_location="cpu")
    x = d["x"].double().numpy()
    z = d["z"].double().numpy().reshape(-1, 2, 2)
    m = z[..., 1] - z[..., 0]
    return x.reshape(-1, 2, x.shape[-1]).mean(1), (m[..., 0] - m[..., 1]) / 2


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="return_gate")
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
        c = np.array(
            [[worlds.costs(v, small or i % 59 == 0) for v in (w, invert(w))] for i, w in enumerate(tasks["audit"])]
        )
        save(out / "cost.npz", {"observations": c})
        report = stats.compare(load(p / "predict/scores.npz"), c[:, :, :2], read(p / "fit/log.json"))
        write_json(out / "result.json", report)
        result = {"plans": len(c) * 4, "digest": digest(report)}
    else:
        role = "practice" if part == "fit" else "audit"
        x, logits = inputs(src, meta, role, bank[role])
        d = x.shape[1]
        require(d == (64 if tiny else 4096), "width")
        path = ROOT / "lab/experiments/results/2026-12-17-activation-addressing/compiled.npz"
        require(sha(path) == "3cf7917ae33198094a00e20ffb7665228136d43a99569261d568a470ee5f0fc6", "reader")
        old = load(path)
        ns = 1 if small else 32
        readers = np.stack([np.vstack([old["gate"], v])[:, np.r_[np.arange(d), -1]] for v in old["values"][:ns]])
        if part == "fit":
            receipts = np.array(
                [worlds.costs(invert(t) if t["style"] else t, small or i % 67 == 0) for i, t in enumerate(tasks[role])]
            )
            save(out / "feedback.npz", {"observations": receipts})
            models, logs = learn.collect(x, readers, receipts[:, :2])
            save(out / "models.npz", models)
            write_json(out / "log.json", logs)
            result = {"plans": len(receipts) * 2}
        else:
            predictions = learn.predict(x, readers, load(p / "fit/models.npz"))
            predictions["native"] = logits.reshape(-1, 6)
            predictions["privileged"] = np.where(
                np.array([False, True] * 3), predictions["second"], predictions["first"]
            )
            predictions["typed"] = np.array(
                [[3 * w["q"] * (w["p"] if j % 2 else 100 - w["p"]) - 900 for j in range(6)] for w in tasks[role]]
            )
            save(out / "scores.npz", predictions)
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
