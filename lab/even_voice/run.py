"""See the precommitted even-activation-readout method. Only report() sees the held-out returns."""

import json
import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.active_voice import offline
from lab.decision_replay.run import ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.farm_search.run import filehash
from lab.voice_transfer.prepare import read, require

ARMS = {"raw": (1, 0), "linear": (1, 0), "even": (0, 1), "mix": (0.5, 0.5)}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def score(w, x):
    z = x.astype("d") - w["center"]
    z = unit(z) if w["normalize"] else z
    return z @ w["linear"] + ((z @ w["axes"]) ** 2) @ w["eigenvalues"]


def fit(x, y, k):
    x = x.astype("d")
    require(len(x) == len(y) * 2, "pair count")
    a, b = ARMS[k]
    center = x.mean(0) if k != "raw" else np.zeros(x.shape[1])
    z = unit(x - center) if k != "raw" else x
    L = z @ z.T
    K = a * L + b * L**2
    V = K[1::2] - K[::2]
    G = V[:, 1::2] - V[:, ::2]
    scale = np.trace(G) / len(y)
    require(scale > 0, "degenerate pairs")
    alpha = np.linalg.solve(G + scale * np.eye(len(y)), y)
    c = np.column_stack([-alpha, alpha]).ravel()
    if b:
        q, r = np.linalg.qr(z.T, mode="reduced")
        v, u = np.linalg.eigh((r * (b * c)) @ r.T)
        axes = q @ u
    else:
        axes = np.empty((x.shape[1], 0))
        v = np.empty(0)
    w = {"center": center, "normalize": np.array(k != "raw"), "linear": a * (z.T @ c), "eigenvalues": v, "axes": axes}
    np.testing.assert_allclose(score(w, x), K @ c, rtol=1e-8, atol=1e-8)
    return w


def train(root, features, small, out):
    receipt = read(root / "fit-receipt.json")["result"]
    require(filehash(root / "requests.jsonl") == receipt["requests"], "assignment")
    log = [json.loads(s) for s in (root / "requests.jsonl").read_text().splitlines()]
    fb = read(root / "feedback.json")
    require(digest(fb) == receipt["feedback"], "feedback")
    obs = {
        r["request"]: r
        for r in fb
        if r["j"] == log[r["stream"] * (4 if small else 8) + r["event"]]["chosen"]["uniform"]
    }
    weights = {}
    steps = 4 if small else 8
    for s in range(1 if small else 32):
        x = []
        y = []
        for e in range(steps):
            i = s * steps + e
            sel = log[i]
            record = obs[digest(sel)]
            j = int(np.random.default_rng(np.random.SeedSequence([s + 48, e, 3])).permutation(8)[0])
            require(sel["chosen"]["uniform"] == j, "not uniform")
            x.extend(features[8 * i + j])
            y.append((record["profits"][1] - record["profits"][0]) / 1000)
        for k in ARMS:
            w = fit(np.stack(x), np.array(y), k)
            weights.update({f"{s}/{k}/{name}": value for name, value in w.items()})
    path = out / "parameters.npz"
    np.savez(path, **weights)
    with np.load(path, allow_pickle=False) as f:
        require(all(np.array_equal(f[k], v) for k, v in weights.items()), "resume")
    return {"weights": filehash(path), "bytes": path.stat().st_size}


def predict(root, x, forks, small, prev):
    path = root / "even/fit/parameters.npz"
    require(filehash(path) == prev["weights"], "bad params")
    original = read(root / "decisions.json")
    require(digest(original) == read(root / "choose-receipt.json")["result"]["seal"], "choices")
    rows = []
    with np.load(path, allow_pickle=False) as f:
        w = dict(f)
    for i, (features, fork, ref) in enumerate(zip(x, forks, original, strict=True)):
        require(ref["id"] == fork["task"] and ref["stream"] == i // 16, "identity")
        picks = {}
        for k in ARMS:
            weights = {n: w[f"{i // 16}/{k}/{n}"] for n in ["center", "normalize", "linear", "eigenvalues", "axes"]}
            values = score(weights, features)
            require(np.isfinite(values).all(), "bad readout")
            picks[k] = int(np.argmax(values))
        require(picks["raw"] == ref["picks"]["uniform__qwen"][-1], "raw replay")
        rows.append({"id": ref["id"], "stream": ref["stream"], "picks": picks})
    require(len(rows) == (4 if small else 512), "coverage")
    write_json(root / "even/choose/choices.json", rows)
    return {"seal": digest(rows), "n": len(rows)}


def summarize(picks, rows):
    require(
        all(
            r["id"] == t["id"] and r["stream"] == t["stream"] == i // 16
            for i, (r, t) in enumerate(zip(picks, rows, strict=True))
        ),
        "choice join",
    )
    val = {}
    arms = {}
    for k in ARMS:
        out = [r["outcomes"][p["picks"][k]] for p, r in zip(picks, rows, strict=True)]
        val[k] = np.array([t["score"] for t in out])
        arms[k] = {
            "mean": float(val[k].mean()),
            "profit": float(np.mean([t["profit"] for t in out])),
            "reference": sum(t["success"] for t in out),
            "best": sum(t["score"] == max(z["score"] for z in r["outcomes"]) for r, t in zip(rows, out, strict=True)),
        }
    intervals = {}
    n = len(rows) // 16
    if n:
        ix = np.random.default_rng(0).integers(0, n, (10000, n))
        for a, b in [("mix", "linear"), ("mix", "raw"), ("even", "linear"), ("linear", "raw")]:
            d = val[a] - val[b]
            stream = d.reshape(n, 16).mean(1)
            intervals[a + "-" + b] = {
                "difference": float(d.mean()),
                "ci": np.percentile(stream[ix].mean(1), [2.5, 97.5]).tolist(),
                "better": int(sum(d > 0)),
                "worse": int(sum(d < 0)),
                "ties": int(sum(d == 0)),
                "streams": stream.tolist(),
            }
    return {"arms": arms, "intervals": intervals}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="even_voice")
def main(cfg):
    base = Path(cfg.root)
    root = base / cfg.mode
    stage = cfg.stage
    out = root / "even" / stage
    small = cfg.mode == "smoke"
    st = time.monotonic()
    prev = None
    require(cfg.mode in ("smoke", "trial") and cfg.seed == 0 and cfg.wandb.mode == "disabled", "settings")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    phases = ["fit", "choose", "report"]
    for mode in phases[: phases.index(stage)]:
        r = read(root / "even" / mode / "receipt.json")
        require(r["previous"] == prev and r["git"] == git and r["stage"] == mode, "chain")
        prev = digest(r)
    if prev:
        require(os.environ["PRIOR"] == prev, "prior seal")
    if not small:
        require(read(base / "smoke/even/report/receipt.json")["git"] == git, "smoke")
    out.mkdir(parents=True, exist_ok=False)
    if stage != "report":
        phase = "smoke" if small else "capture"
        src = base / "gpujob/farm_voice" / phase
        manifest = read(src / "manifest.json")
        require(
            not (root / "rows.json").exists() and digest(manifest) == read(root / "fit-receipt.json")["bank"], "timing"
        )
        forks, x = offline.inputs(
            root, src, manifest, read(offline.HERE / "lock.json")[phase], "practice" if stage == "fit" else "audit"
        )
        result = (
            train(root, x["qwen"], small, out)
            if stage == "fit"
            else predict(root, x["qwen"], forks, small, r["result"])
        )
    else:
        picks = read(root / "even/choose/choices.json")
        require(digest(picks) == r["result"]["seal"], "unsealed")
        report = summarize(picks, read(root / "rows.json"))
        write_json(out / "result.json", report)
        result = {"hash": digest(report)}
    rec = {
        "git": git,
        "stage": stage,
        "result": result,
        "previous": prev,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "seconds": time.monotonic() - st,
    }
    write_json(out / "receipt.json", rec)
    print(stage, rec["seconds"], result)


if __name__ == "__main__":
    main()
