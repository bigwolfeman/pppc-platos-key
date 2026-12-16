"""CPU-only parent-head replay on the sealed SQLite bank; see PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.query_voice import learn, worlds
from lab.query_voice import offline as base
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from . import patch


def features(job, phase, role, bank):
    p = job / "farm_voice" / phase
    meta = read(p / "manifest.json")
    items = bank[role]
    require(
        meta["roles"][role]["inputs"] == digest(items) and sha(p / (role + ".pt")) == meta["files"][role + ".pt"],
        "file",
    )
    raw = torch.load(p / (role + ".pt"), weights_only=True, map_location="cpu")
    x = raw["x"][::2, 1].double().numpy()
    h = raw["x"][::2, 3]
    z = raw["z"][::2].double().numpy()
    fields = learn.coords([worlds.parse(r["prompt"]) for r in items[::2]])
    return x, fields, z[:, 1] - z[:, 0], h, raw["head"]


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="query_patch")
def main(cfg):
    start = time.monotonic()
    mode, k = cfg.mode.split("_")
    small = mode == "smoke"
    p = Path(cfg.root)
    root = p / mode
    job = p / "gpujob"
    phase = "smoke" if small else "capture"
    out = root / "patch" / k
    out.mkdir(parents=True, exist_ok=False)
    bank = read(root / "bank.json")
    info = read(worlds.HERE / "lock.json")[phase]
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(digest(bank) == info["bank"] and cfg.seed == 0 and cfg.wandb.mode == "disabled", "bank")
    prev = None
    if not small:
        require(read(p / "smoke/patch/grade/receipt.json")["git"] == git, "prerequisite")
    if k != "fit":
        early = root / "patch" / ("fit" if k == "predict" else "predict")
        past = read(early / "receipt.json")
        prev = digest(past)
        require(
            prev == os.environ["PATCH_PRIOR"]
            and past["git"] == git
            and all(sha(early / a) == h for a, h in past["files"].items()),
            "chain",
        )
    if k in ("fit", "predict"):
        require(not (root / "grade").exists(), "test exposed")
    if k == "fit":
        x, f, m, _, _ = features(job, phase, "practice", bank)
        ns = 32 if small else 1024
        n = 24 if small else 768
        file = root / "fit/feedback.npz"
        require(sha(file) == read(root / "fit/receipt.json")["files"]["feedback.npz"], "feedback")
        v = base.load(file)["observations"][:n]
        y = 0.5 + 0.5 * np.sign(v[:, 0] - v[:, 1])
        w, record = patch.train(x[: ns + n], f[: ns + n], m[: ns + n], y, ns)
        base.save(out / "weights.npz", w)
        write_json(out / "diagnostics.json", record)
        res = {"models": len(w) * len(w["raw"])}
    elif k == "predict":
        x, f, m, h, head = features(job, phase, "audit", bank)
        weights = base.load(root / "patch/fit/weights.npz")
        res = {}
        n = len(x) // 2
        for i, key in enumerate(("standard", "changed")):
            s = slice(n * i, n * (i + 1))
            scores, dots, err = patch.replay(x[s], f[s], m[s], h[s], head, weights)
            base.save(out / (key + ".npz"), scores)
            base.save(out / (key + "_direct.npz"), dots)
            require(np.array_equal(base.load(root / f"predict/{key}.npz")["first"], scores["native"]), "native")
            res[key] = err
    elif k == "grade":
        file = root / "grade/cost.npz"
        require(sha(file) == read(root / "grade/receipt.json")["files"]["cost.npz"], "costs")
        u = base.load(file)["observations"][:, :2]
        report = {
            key: patch.summary(u, base.load(early / (key + ".npz")), base.load(early / (key + "_direct.npz")))
            for key in ("standard", "changed")
        }
        write_json(out / "result.json", report)
        res = {"hash": digest(report)}
    else:
        raise ValueError("stage")
    receipt = {
        "git": git,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "previous": prev,
        "result": res,
        "seconds": time.monotonic() - start,
        "files": {f.name: sha(f) for f in out.iterdir()},
    }
    write_json(out / "receipt.json", receipt)
    print(mode, k, res)


if __name__ == "__main__":
    main()
