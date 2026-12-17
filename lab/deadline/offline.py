"""Hydra controller; separate fit/predict/grade, forecasts chained before any main executions."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.query_voice.offline import BASE, ROOT, load, save
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import build, learn, score


def inputs(src, meta, role, rows):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(rows) == meta["roles"][role]["inputs"], "role")
    d = torch.load(f, weights_only=True, map_location="cpu")
    x = d["x"].double().numpy()
    return x.reshape(-1, 3, 4, x.shape[-1]), d["z"].double().numpy().reshape(-1, 3, 4)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="deadline")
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
    bank = read(p / "bank.json")
    tiny = cfg.get("tiny", False)
    require(
        cfg.seed == 0 and cfg.wandb.mode == "disabled" and mode in ("smoke", "trial") and (small or not tiny), "config"
    )
    require(
        lock["bank"] == meta["bank"] == digest(bank) and meta["passed"],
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
    if part in ("fit", "grade"):
        role = "practice" if part == "fit" else "audit"
        items = read(p / (role + ".json"))
        require(
            digest(items) == lock["hashes"][role]
            and [r["text"] for r in items] == [r["prompt"] for r in bank[role][::3]],
            "metadata",
        )
    if part == "grade":
        forecasts = load(p / "predict/scores.npz")
        report = score.summary(items, forecasts, small)
        write_json(out / "result.json", report)
        result = {"plans": len(items) * 4, "decisions": report["n"], "digest": digest(report)}
    else:
        role = "practice" if part == "fit" else "audit"
        x, logits = inputs(src, meta, role, bank[role])
        texts = [v["prompt"] for v in bank[role][::3]]
        if part == "fit":
            receipts = score.verify(items, small)
            save(out / "receipts.npz", {"accepted": receipts})
            books = {k: learn.vocab(texts, k) for k in ("word", "char")}
            write_json(out / "vocab.json", books)
            data = learn.inputs(x, texts, books)
            w = learn.fit(data, receipts)
            save(out / "point.npz", {k: v for k, v in w.items() if not k.startswith("support_") and k != "memory"})
            save(out / "nearest.npz", {k: v for k, v in w.items() if k.startswith("support_") or k == "memory"})
            result = {
                "charged": receipts.size,
                "ranks": {k: int(np.linalg.matrix_rank(v - v.mean(0))) for k, v in data.items()},
            }
        else:
            model = load(p / "fit/point.npz")
            other = load(p / "fit/nearest.npz")
            books = read(p / "fit/vocab.json")
            data = learn.inputs(x, texts, books)
            pred = learn.predict(data, model | other, logits)
            save(out / "scores.npz", pred)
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
