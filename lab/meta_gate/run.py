"""No labels from the current bank enter the utility model. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.return_gate import learn
from lab.scope_grid import build
from lab.scope_grid import offline as base
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def geometry(x, w):
    v = learn.margin(x, w[:5])
    length = np.linalg.norm(w[:5, :-1], axis=1)
    dist = v / np.where(length > 0, length, 1)
    old = np.where(v[:, 2] > 0, v[:, 1], v[:, 0])
    new = np.where(v[:, 3] > 0, v[:, 1], v[:, 0])
    f = np.c_[np.sign(dist), abs(dist), np.log1p(abs(dist)), new > 0, abs(dist[:, 0] - dist[:, 1])]
    return f, old, new, v[:, 4] > 0


def fit_model(f, y):
    if len(y) == 0:
        return np.zeros(f.shape[1] + 1)
    mu = f.mean(0)
    sigma = f.std(0)
    sigma[sigma == 0] = 1
    z = (f - mu) / sigma
    reg = 0.1 * np.sum(z * z) / len(z)
    if reg == 0:
        return np.r_[np.zeros_like(mu), y.mean()]
    beta = np.linalg.solve(z.T @ z + reg * np.eye(z.shape[1]), z.T @ (y - y.mean())) / sigma
    return np.r_[beta, y.mean() - beta @ mu]


def fit(x, cost, readers, log, small):
    features = []
    labels = []
    admission = []
    allgate = []
    rival = 0
    spent = 0
    positive = 0
    for i, w in enumerate(readers):
        block = slice(48 * i, 48 * i + 48)
        a = x[block]
        b = cost[block]
        prior = log[i]["uniform.16"]["indices"]
        ix = np.setdiff1d(np.arange(48), prior)
        require(len(ix) == 32, "holdout")
        f, old, new, _ = geometry(a, w)
        t = b[np.arange(48), (old > 0).astype(int)]
        u = b[np.arange(48), (new > 0).astype(int)]
        diff = (t - u) / b.min(1)
        admission.append(float(sum(diff[ix])) > 0)
        eligible = ix[(old[ix] > 0) != (new[ix] > 0)]
        features.append(f[eligible])
        labels.append(diff[eligible])
        spent += int(b[ix].sum())
        rival += int(b[ix].sum() - sum(t[ix]))
        positive += int(sum(diff[eligible] > 0))
        allgate.append(learn.fit(a, w[[2, 0, 1]], b, i)[0]["sign"])
    F = np.vstack(features)
    y = np.concatenate(labels)
    require(small or sum(y != 0) >= 32, "insufficient benefit observations")
    return {
        "value": fit_model(F, y),
        "shuffled": fit_model(F, np.random.default_rng(0).permutation(y)),
        "accept": np.array(admission),
        "allgate": np.stack(allgate),
    }, {
        "eligible": len(y),
        "nonzero": int(sum(y != 0)),
        "prefer_update": positive,
        "rival": rival,
        "both": spent,
        "n_accept": int(sum(admission)),
    }


def predict(x, w, t):
    output = {}
    for i, (rows, branch) in enumerate(zip(np.split(x, len(w)), w, strict=True)):
        f, old, new, allow = geometry(rows, branch)
        gate = learn.margin(f, t["value"]) > 0
        shuf = learn.margin(f, t["shuffled"]) > 0
        vals = learn.margin(rows, branch[:2])
        chosen = np.where(learn.margin(rows, t["allgate"][i]) > 0, vals[:, 1], vals[:, 0])
        mask = (old > 0) != (new > 0)
        d = {
            "domain": np.where(allow, new, old),
            "new": new,
            "old": old,
            "validation": np.where(allow & t["accept"][i], new, old),
            "value": np.where(allow & gate & mask, new, old),
            "unchecked": np.where(gate & mask, new, old),
            "shuffled": np.where(allow & shuf & mask, new, old),
            "refit": np.where(allow, chosen, old),
        }
        for k, v in d.items():
            output.setdefault(k, []).append(v)
    return {k: np.array(v).reshape(-1, 12) for k, v in output.items()}


def report(z, c):
    n = len(c) // 12
    u = np.tile(c, (1, 6, 1))
    b = u.min(2)
    d = np.random.default_rng(0).integers(0, n, (10000, n))
    out = {}
    saved = {}
    loss = {}
    hit = {}
    for name, y in z.items():
        a = np.where(y > 0, u[:, :, 1], u[:, :, 0])
        loss[name] = a / b - 1
        hit[name] = a == b
        out[name] = {
            "mean": float(loss[name].mean()),
            "correct": int(hit[name].sum()),
            "ticks": int(a.sum()),
            "changed": int(((z["old"] > 0) != (y > 0)).sum()),
            "cost_by_pair": loss[name].reshape(len(c), 6, 2).mean((0, 2)).tolist(),
        }
    for name, r in loss.items():
        delta = (r - loss["value"]).reshape(n, -1).mean(1)
        saved[name] = {
            "mean": float(delta.mean()),
            "ci": np.percentile(delta[d].mean(1), [2.5, 97.5]).tolist(),
            "better": int((hit["value"] & ~hit[name]).sum()),
            "worse": int((~hit["value"] & hit[name]).sum()),
            "up": int(sum(delta > 0)),
            "down": int(sum(delta < 0)),
        }
    return {"arms": out, "saved": saved}


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="meta_gate")
def main(cfg):
    mode, stage = cfg.mode.split("_")
    start = time.monotonic()
    root = Path(cfg.root)
    p = root / mode
    out = p / "value" / stage
    out.mkdir(parents=True, exist_ok=False)
    small = mode == "smoke"
    phase = "smoke" if small else "capture"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    prev = None
    require(mode in ("trial", "smoke") and cfg.seed == 0 and cfg.wandb.mode == "disabled", "cfg")
    if not small:
        require(read(root / "smoke/value/grade/receipt.json")["git"] == git, "smoke")
    for k in ["fit", "predict", "grade"][: ["fit", "predict", "grade"].index(stage)]:
        a = p / "value" / k
        t = read(a / "receipt.json")
        require(
            t["previous"] == prev and t["git"] == git and all(sha(a / j) == h for j, h in t["files"].items()), "receipt"
        )
        prev = digest(t)
    if prev:
        require(prev == os.environ["VALUE_PRIOR"], "chain")

    def locked(step, key):
        f = p / step / key
        require(sha(f) == read(f.parent / "receipt.json")["files"][key], "matching files")
        return base.load(f)

    if stage != "grade":
        require(not (p / "grade").exists(), "exposed")
    readers = locked("fit", "frozen.npz")["w"]
    result = {}
    if stage == "fit":
        src = Path(os.environ["SOURCE_PRACTICE"])
        rec = base.ROOT / "lab/experiments/results/2026-12-17-return-trained-switch"
        path = src / "gpujob/farm_voice" / phase / "practice.pt"
        require(sha(path) == read(rec / (phase + "-seal.json"))["files"]["practice.pt"], "previous bank")
        pr = src / mode / "fit"
        required = read(rec / f"receipts/{mode}-fit.json")["files"]
        require(all(sha(pr / k) == required[k] for k in ("feedback.npz", "log.json")), "practice")
        x = torch.load(path, weights_only=True, map_location="cpu")["x"].double().numpy().reshape(-1, 2, 4096).mean(1)
        w, result = fit(
            x[:, : readers.shape[-1] - 1],
            base.load(pr / "feedback.npz")["observations"][:, :2],
            readers,
            read(pr / "log.json"),
            small,
        )
        base.save(out / "models.npz", w)
    elif stage == "predict":
        src = root / "gpujob/farm_voice" / phase
        bank = read(p / "bank.json")
        require(digest(bank) == read(build.HERE / "lock.json")[phase]["bank"], "bank")
        x, _ = base.inputs(src, read(src / "manifest.json"), "audit", bank["audit"])
        scores = predict(x, readers, base.load(p / "value/fit/models.npz"))
        ref = locked("predict", "scores.npz")
        for k, r in [("old", "old"), ("new", "new"), ("domain", "support")]:
            np.testing.assert_allclose(scores[k], ref[r], atol=1.0e-8)
            require(np.array_equal(scores[k] > 0, ref[r] > 0), "unaligned")
        base.save(out / "scores.npz", scores)
    elif stage == "grade":
        write_json(
            out / "result.json",
            report(base.load(p / "value/predict/scores.npz"), locked("grade", "cost.npz")["observations"][:, :, :2]),
        )
    else:
        raise ValueError(stage)
    write_json(
        out / "receipt.json",
        {
            "git": git,
            "previous": prev,
            "config": OmegaConf.to_container(cfg, resolve=True),
            "seconds": time.monotonic() - start,
            "files": {a.name: sha(a) for a in out.iterdir()},
            "summary": result,
        },
    )
    print(cfg.mode, result)


if __name__ == "__main__":
    main()
