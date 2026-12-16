"""Unlabeled multiview translation training and descriptor-free routing. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.format_bridge import build
from lab.format_bridge import offline as parent
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def project(x, w):
    d = x.shape[-1]
    return (x - w["mean"][:d]) @ w["basis"][:d, :4] + w["bias"]


def ridge(x, y):
    a = x - x.mean(0)
    g = a @ a.T
    g.flat[:: len(a) + 1] += 0.01 * np.trace(g) / len(a)
    p = a.T @ np.linalg.solve(g, y - y.mean(0))
    return np.vstack([p, y.mean(0) - x.mean(0) @ p])


def fit(x, w, trans):
    ref = project(x[0], w)
    models = []
    for skip in [*range(2, len(x)), None]:
        blocks = x if skip is None else np.delete(x, skip, axis=0)
        models.append(ridge(np.vstack(blocks), np.tile(ref, (len(blocks), 1))))
    return {"global": np.stack(models), "centers": x.mean(1), "cal": trans}


def near(x, t, allowed):
    bank = t["centers"][allowed]
    d = (bank * bank).sum(1) - 2 * x @ bank.T
    return np.array(allowed)[d.argmin(1)]


def predict(x, t, w, r):
    # Controller selects the held-out fit and its list of allowed experts. Neither scoring rule receives the style id.
    def score(a):
        z = (a - w["m_translated"]) / w["s_translated"]
        return ((z.reshape(n, 16, 4) * weights[:, None, :4]).sum(2) + weights[:, 4, None]).ravel()

    weights = r["translated.contrast"]
    n = len(weights)
    data = {}
    routes = {}
    for j in range(2, 9):
        v = x[j]
        est = project(v, w)
        a = np.c_[est, np.ones(len(v))]
        for k, omit in [("familiar", False), ("unseen", True)]:
            ids = [i for i in range(9) if not omit or i != j]
            m = t["global"][j - 2 if omit else -1]
            selected = near(v, t, ids)
            routes.setdefault(k, []).append(selected)
            values = np.einsum("ij,ijk->ik", a, t["cal"][selected])
            data.setdefault("nearest_" + k, []).append(score(values))
            data.setdefault("pooled_" + k, []).append(score(v @ m[:-1] + m[-1]))
        data.setdefault("known", []).append(score(a @ t["cal"][j]))
        data.setdefault("original", []).append(score(est))
    return {k: np.stack(v) for k, v in (data | routes).items()}


def report(pred, cost):
    c = cost[:, :2]
    n = len(c) // 16
    oracle = c.min(1)
    sgn = np.sign(c[:, 0] - c[:, 1]).reshape(-1, 2).prod(-1)
    rev = sgn < 0
    stable = sgn > 0
    out = {}
    costs = {}
    hit = {}
    d = np.random.default_rng(0).integers(0, n, (10000, n))
    contrasts = {}
    per = {}
    for k, s in pred.items():
        if k in ["unseen", "familiar"]:
            continue
        index = s > 0
        res = np.where(index, c[:, 1], c[:, 0])
        reg = (res - oracle) / oracle
        costs[k] = reg
        hit[k] = res == oracle
        both = (hit[k][:, ::2] & hit[k][:, 1::2]) & rev
        false = (index[:, ::2] != index[:, 1::2]) & stable
        out[k] = {
            "regret": float(reg.mean()),
            "correct": int(hit[k].sum()),
            "both": int(both.sum()),
            "false": int(false.sum()),
            "ticks": int(res.sum()),
        }
        per[k] = reg.mean(1).tolist()
    for a, b in [
        ("pooled_unseen", "original"),
        ("pooled_unseen", "nearest_unseen"),
        ("nearest_familiar", "known"),
        ("pooled_familiar", "known"),
        ("pooled_familiar", "pooled_unseen"),
    ]:
        s = (costs[b] - costs[a]).mean(0).reshape(n, -1).mean(1)
        contrasts[a + "-" + b] = {
            "saved": float(s.mean()),
            "ci": np.percentile(s[d].mean(1), [2.5, 97.5]).tolist(),
            "better": int(sum((hit[a] & ~hit[b]).ravel())),
            "worse": int(sum((hit[b] & ~hit[a]).ravel())),
            "up": int(sum(s > 0)),
            "down": int(sum(s < 0)),
        }
    true = np.arange(2, 9)[:, None]
    require(not (pred["unseen"] == true).any(), "leak")
    return {
        "reversals": int(sum(rev)),
        "stable": int(sum(stable)),
        "styles": list(build.STYLES[2:]),
        "by_style": per,
        "arms": out,
        "effects": contrasts,
        "routed_correctly": int((pred["familiar"] == true).sum()),
        "known_agreement": int(((pred["nearest_familiar"] > 0) == (pred["known"] > 0)).sum()),
    }


@hydra.main(version_base="1.3", config_path=str(parent.ROOT / "configs"), config_name="blind_bridge")
def main(cfg):
    at = time.monotonic()
    mode, part = cfg.mode.split("_")
    p = Path(cfg.root)
    root = p / mode
    small = mode == "smoke"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    src = p / "gpujob/farm_voice" / ("smoke" if small else "capture")
    meta = read(src / "manifest.json")
    out = root / "blind" / part
    out.mkdir(parents=True, exist_ok=False)
    prev = None
    require(cfg.seed == 0 and cfg.wandb.mode == "disabled" and mode in ("trial", "smoke"), "cfg")
    if not small:
        require(read(p / "smoke/blind/grade/receipt.json")["git"] == git, "smoke")
    if part != "fit":
        last = root / "blind" / ("predict" if part == "grade" else "fit")
        prior = read(last / "receipt.json")
        prev = digest(prior)
        require(
            prev == os.environ["BLIND_PRIOR"]
            and prior["git"] == git
            and all(sha(last / k) == v for k, v in prior["files"].items()),
            "seal",
        )

    def locked(stage, k):
        a = root / stage
        require(sha(a / k) == read(a / "receipt.json")["files"][k], "companion")
        return parent.load(a / k)

    if part != "grade":
        require(not (root / "grade").exists(), "exposure")
        role = "practice" if part == "fit" else "audit"
        bank = read(root / "bank.json")
        x, _ = parent.inputs(src, meta, role, bank[role])
        w, r = parent.previous(small)
    if part == "fit":
        parent.save(out / "fits.npz", fit(x, w, locked("fit", "cal.npz")["affine"]))
    elif part == "predict":
        predictions = predict(x, parent.load(last / "fits.npz"), w, r)
        ref = locked("predict", "scores.npz")
        for a, b in [("known", "affine"), ("original", "none")]:
            np.testing.assert_allclose(predictions[a], ref[b][2:], atol=1e-7, rtol=1e-7)
            require(np.array_equal(predictions[a] > 0, ref[b][2:] > 0), "control")
        parent.save(out / "scores.npz", predictions)
    else:
        write_json(
            out / "result.json", report(parent.load(last / "scores.npz"), locked("grade", "cost.npz")["observations"])
        )
    rec = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "git": git,
        "previous": prev,
        "seconds": time.monotonic() - at,
        "files": {k.name: sha(k) for k in out.iterdir()},
    }
    write_json(out / "receipt.json", rec)
    print(mode, part, round(rec["seconds"], 3))


if __name__ == "__main__":
    main()
