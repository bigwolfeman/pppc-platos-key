"""Observation, feature-only training, compiled scoring, then grade. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.deadline import build, learn, score
from lab.deadline import offline as base
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha

from .method import mask, predict, report, train


def features(p, src, phase, role):
    rows = read(p / "bank.json")
    require(digest(rows) == read(build.HERE / "lock.json")[phase]["bank"], "bank")
    x, _ = base.inputs(src, read(src / "manifest.json"), role, rows[role])
    books = read(p / "fit/vocab.json")
    data = learn.inputs(x, [r["prompt"] for r in rows[role][::3]], books)
    return {k: data[k] for k in ("semantic", "lexical")}


def locked(p, part, f):
    path = p / part / f
    require(sha(path) == read(path.parent / "receipt.json")["files"][f], "hash")
    return base.load(path)


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="deadline_sparse")
def main(cfg):
    start = time.monotonic()
    mode, k = cfg.mode.split("_")
    root = Path(cfg.root)
    small = mode == "smoke"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    phase = "smoke" if small else "capture"
    p = root / mode
    src = root / "gpujob/farm_voice" / phase
    out = p / "sparse" / k
    out.mkdir(parents=True, exist_ok=False)
    require(cfg.seed == 0 and cfg.wandb.mode == "disabled" and mode in ("smoke", "trial"), "cfg")
    prev = None
    if not small:
        require(read(root / "smoke/sparse/grade/receipt.json")["git"] == git, "smoke")
    if k != "grade":
        require(not (p / "grade").exists(), "outcome exposure")
    stages = ["mask", "fit", "predict", "grade"]
    for part in stages[: stages.index(k)]:
        d = p / "sparse" / part
        t = read(d / "receipt.json")
        require(
            t["previous"] == prev and t["git"] == git and all(sha(d / f) == h for f, h in t["files"].items()), "chain"
        )
        prev = digest(t)
    if prev:
        require(prev == os.environ["SPARSE_PRIOR"], "prior")
    if k == "mask":
        y = locked(p, "fit", "receipts.npz")["accepted"]
        _m, n, _ = y.shape
        summary = {}
        observed = {}
        for b in (n // 4, n // 2, n, 2 * n, 4 * n):
            for method in ("breadth", "complete", "economical"):
                name = f"{b}.{method}"
                v = np.stack([mask(t, method, b, j // 4) for j, t in enumerate(y)])
                observed[name] = v
                summary[name] = {
                    "paid": int((v != -1).sum()),
                    "accepted": int((v == 1).sum()),
                    "resolved": int(((v == 1).any(2) | ((v == 0).sum(2) == 3)).sum()),
                    "seen": int((v != -1).any(2).sum()),
                }
        base.save(out / "observed.npz", observed)
        write_json(out / "ledger.json", summary)
    if k == "fit":
        a = features(p, src, phase, "practice")
        masks = base.load(p / "sparse/mask/observed.npz")
        w = {}
        for space, u in a.items():
            mu = u.mean(0)
            X = learn.unit(u - mu)
            w["center_" + space] = mu
            w["inputs_" + space] = X
            for key, v in masks.items():
                for success in [False, True] if space == "semantic" and key.endswith("breadth") else [False]:
                    name = key + "." + ("yes" if success else space)
                    w["a_" + name], w["b_" + name] = train(X, v, success)
        base.save(out / "checkpoint.npz", w)
    if k == "predict":
        w = base.load(p / "sparse/fit/checkpoint.npz")
        x = features(p, src, phase, "audit")
        scores = {}
        source = locked(p, "predict", "scores.npz")
        for key, t in w.items():
            if not key.startswith("a_"):
                continue
            name = key[2:]
            space = "lexical" if name.endswith("lexical") else "semantic"
            a = w["inputs_" + space]
            f = learn.unit(x[space] - w["center_" + space])
            values = predict(a, f, t, w["b_" + name])
            scores[name] = values
            if name.startswith(str(4 * len(a)) + "."):
                np.testing.assert_allclose(values, source[space], atol=1e-9, rtol=1e-9)
                require(np.array_equal(values.argmax(2), source[space].argmax(2)), "full parity")
        base.save(out / "scores.npz", scores)
    if k == "grade":
        items = read(p / "audit.json")
        require(digest(items) == read(build.HERE / "lock.json")[phase]["hashes"]["audit"], "tasks")
        write_json(
            out / "result.json",
            report(base.load(p / "sparse/predict/scores.npz"), score.verify(items, small).argmax(2)),
        )
    rec = {
        "git": git,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "previous": prev,
        "files": {f.name: sha(f) for f in out.iterdir()},
        "seconds": time.monotonic() - start,
    }
    write_json(out / "receipt.json", rec)
    print(cfg.mode, round(rec["seconds"], 2))


if __name__ == "__main__":
    main()
