"""Hydra controller; separate fit/predict/grade, forecasts chained before any main executions."""

import os
import subprocess
import time
from pathlib import Path

import hydra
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
    return x.reshape(-1, 2, 4, x.shape[-1])


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="bank_dates")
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
    shots = (1, 2, 4) if small else (1, 2, 4, 8, 16)
    topics = 8 if small else 77
    if part in ("fit", "grade"):
        role = "audit" if part == "grade" else "practice"
        items = read(p / (role + ".json"))
        require(digest(items) == lock["hashes"][role], "tasks")
    if part == "grade":
        tables = {str(j): score.report(load(p / f"predict/{j}.npz"), items, small) for j in shots}
        write_json(out / "result.json", tables)
        result = {"digest": digest(tables), "cases": len(items)}
    else:
        gather = read(p / "gather.json")
        require(digest(gather) == lock["hashes"]["gather"], "indices")

        def features(role):
            rows = bank[role]
            states = inputs(src, meta, role, rows)
            idx = gather[role]
            return states[idx], [rows[2 * j]["prompt"] for j in idx]

        x, texts = features("practice")
        result = {}
        if part == "fit":
            y = score.receipts(items, small)
            save(out / "receipts.npz", {"accepted": y})
            for j in shots:
                count = topics * j
                w = learn.train(x[:count], texts[:count], y[:, :count])
                save(out / f"{j}.npz", w)
                result[str(j)] = int(y[:, :count].size)
        else:
            z, queries = features("audit")
            require(not set(texts) & set(queries), "overlap")
            result = {"casefold": len({t.casefold() for t in texts} & {q.casefold() for q in queries})}
            for j in shots:
                count = topics * j
                w = load(p / f"fit/{j}.npz")
                pred = learn.choose(x[:count], texts[:count], z, queries, w)
                save(out / f"{j}.npz", pred)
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
