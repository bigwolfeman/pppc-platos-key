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

from . import build, core, score


def inputs(src, meta, role, rows):
    f = src / (role + ".pt")
    require(sha(f) == meta["files"][f.name] and digest(rows) == meta["roles"][role]["inputs"], "role")
    d = torch.load(f, weights_only=True, map_location="cpu")
    require(d.ndim == 2 and d.dtype == torch.bfloat16 and len(d) == len(rows) and torch.isfinite(d).all(), "shape")
    return d.float().numpy()


def same(a, b):
    return set(a) == set(b) and all(np.array_equal(t, b[k]) for k, t in a.items())


def stream(x, truth, draws, i, prefixes, out):
    snapshots, ledger = core.train(x, truth, draws, prefixes=prefixes)
    for k, v in snapshots.items():
        save(out / f"{i}_{k}.npz", v)
    acts = ledger["actions"]
    bits = ledger["bits"]
    earned = acts == truth[None]
    flips = draws[:, 2][None, :] < core.NOISE[:, None]
    for h, name in enumerate(core.NAMES):
        require(np.all(ledger["charges"][h] == len(x) * core.CHARGE[name]), "charges")
        if name in core.RECEIPT:
            require(np.array_equal(bits[h], earned[h] ^ flips), "receipt")
        if name in core.SHADOW_SOURCE:
            a = core.NAMES.index(core.SHADOW_SOURCE[name])
            require(np.array_equal(bits[h], bits[a]) and np.array_equal(acts[h], acts[a]), "shadow")
    if i == 0:
        k = prefixes[1]
        part, replay = core.train(x, truth, draws, prefixes=prefixes, resume=load(out / f"{i}_{k}.npz"))
        require(
            same(part[prefixes[-1]], snapshots[prefixes[-1]]) and np.array_equal(acts[:, :, k:], replay["actions"]),
            "restart",
        )
        # Change all alternative outcomes while preserving observed responses of primary actor.
        j = core.NAMES.index("eps1_zero")
        changed = np.where(earned[j], truth, (truth + 1 + (acts[j] == ((truth + 1) % 4))) % 4)
        require(np.array_equal(changed == acts[j], earned[j]), "mask")
        other, trace = core.train(x, changed, draws, prefixes=prefixes)
        require(
            np.array_equal(trace["actions"][j], acts[j])
            and np.array_equal(
                other[prefixes[-1]]["W"][core.WIDX["eps1_zero"]], snapshots[prefixes[-1]]["W"][core.WIDX["eps1_zero"]]
            ),
            "future data",
        )
    save(out / f"ledger{i}.npz", ledger)
    return earned


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="bias_stream")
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
    n = 1 if small else 32
    prefixes = (8, 16, 32) if small else core.PREFIXES
    if part in ("fit", "grade"):
        role = "practice" if part == "fit" else "audit"
        items = read(p / (role + ".json"))
        require(digest(items) == lock["hashes"][role], "metadata")
    if part == "grade":
        z = load(p / "predict/picks.npz")["y"]
        truth = np.stack([score.labels(items, i, small) for i in range(n)])
        hit = z == truth[:, None, None]
        train = load(p / "fit/training.npz")["ok"]
        report = score.report(hit, train, prefixes)
        write_json(out / "result.json", report)
        save(out / "outcomes.npz", {"hit": hit})
        result = {"digest": digest(report), "cases": len(items)}
    else:
        role = "practice" if part == "fit" else "audit"
        x = inputs(src, meta, role, bank[role])
        require(x.shape == (prefixes[-1], 64 if tiny else 4096), "shape")
        store = []
        for i in range(n):
            if part == "fit":
                perm, draws = score.schedule(i, len(x))
                truth = score.labels(items, i, small)[:, perm]
                store.append(stream(x[perm], truth, draws, i, prefixes, out))
            else:
                store.append(np.stack([core.predict(load(p / f"fit/{i}_{k}.npz"), x) for k in prefixes]).astype("u1"))
            if i % 8 == 7:
                print(part, i + 1, flush=True)
        if part == "fit":
            save(out / "training.npz", {"ok": np.stack(store)})
        else:
            save(out / "picks.npz", {"y": np.stack(store)})
        result = {"blocks": n, "prefixes": list(prefixes), "arms": core.NAMES}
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
