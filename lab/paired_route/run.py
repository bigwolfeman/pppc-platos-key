"""One activation gate, two local value maps. CPU-only companion. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.blind_bridge.run import ridge
from lab.decision_replay.scorer import digest, write_json
from lab.format_bridge.analysis import bridge, compile_branch
from lab.near_scope import build, method
from lab.near_scope import offline as base
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def affine(a, b):
    return np.vstack(bridge(a, b))


def fit(x, w, r):
    z = method.project(x, w)
    a, b = x[:, 0], x[:, 2]
    u, v = z[:, 0], z[:, 5]
    delta = (b - a).mean(0)
    mid = (a + b).mean(0) / 2
    require(np.linalg.norm(delta) > 0, "no switch signal")
    rand = np.random.default_rng(0).normal(size=len(delta))
    trans = np.stack([affine(u, u), affine(z[:, 2], v)])
    weights = np.stack([compile_branch(t, w, r, len(delta)) for t in trans])
    gate = np.r_[delta, -delta @ mid]
    compiled = np.stack([np.stack([gate, both[0], both[1]]) for both in weights.transpose(1, 0, 2)])
    return {
        "models": compiled,
        "trans": trans,
        "random": np.r_[rand, -rand @ mid],
        "pooled": ridge(np.vstack([a, b]), np.vstack([u, v])),
        "local": np.stack([ridge(a, u), ridge(b, v)]),
        "single": affine(np.vstack([u, z[:, 2]]), np.vstack([u, v])),
    }


def deploy(x, branch):
    """Only state vectors and [gate,positive,negative] with one appended bias each."""
    scores = x @ branch[:, :-1].T + branch[:, -1]
    flag = scores[..., 0] > 0
    return flag, np.where(flag, scores[..., 2], scores[..., 1])


def predict(x, t, w, r):
    n = len(x)
    z = method.project(x, w)
    aug = np.concatenate([z, np.ones((*z.shape[:2], 1))], axis=2)
    raw = np.concatenate([x, np.ones((*x.shape[:2], 1))], axis=2)
    ref = r["translated.contrast"]
    require(n == 16 * len(ref), "coverage")

    def emit(f):
        return ((f - w["m_translated"]) / w["s_translated"] * np.repeat(ref[:, :4], 16, axis=0)[:, None, :]).sum(
            2
        ) + np.repeat(ref[:, 4], 16)[:, None]

    gate, margin = map(
        np.vstack, zip(*(deploy(x[16 * i : 16 * i + 16], b) for i, b in enumerate(t["models"])), strict=True)
    )
    rng = raw @ t["random"] > 0
    known = np.broadcast_to(np.array([False, False, True, True, True, False]), gate.shape)
    a, b = [emit(aug @ transform) for transform in t["trans"]]
    lo, hi = [emit(raw @ m) for m in t["local"]]
    direct = np.where(gate, b, a)
    np.testing.assert_allclose(direct, margin, atol=1.0e-7, rtol=0)
    require(np.array_equal(direct > 0, margin > 0), "compiled parity")
    return {
        "switch": margin,
        "random": np.where(rng, b, a),
        "inverted": np.where(gate, a, b),
        "always": a,
        "oracle_gate": np.where(known, b, a),
        "single": emit(aug @ t["single"]),
        "pooled": emit(raw @ t["pooled"]),
        "local": np.where(gate, hi, lo),
    }, {"switch": gate, "random": rng, "labels": known, "difference": margin - direct}


def analyze(scores, routes, cost):
    report = method.score.report(
        cost,
        routes["switch"],
        {
            **scores,
            "routed": scores["switch"],
            "typed": scores["oracle_gate"],
            "gated": scores["switch"],
            "original": scores["always"],
        },
    )
    out = {
        "arms": {
            k: {
                "optimal": report["by_arm"][k]["optimal"],
                "regret": report["by_arm"][k]["regret"],
                "reversals": report["switch"][k],
            }
            for k in scores
        },
        "eligible": report["eligible"],
        "patch_error": float(abs(routes["difference"]).max()),
    }
    out["gate_correct"] = {k: (routes[k] == routes["labels"]).sum(0).tolist() for k in ["switch", "random"]}
    best = cost.min(2)
    diff = {}

    def avg(k, cols):
        a = [int(j >= 2) for j in cols]
        return (np.where(scores[k][:, cols] > 0, cost[:, a, 1], cost[:, a, 0]) / best[:, a] - 1).mean(1)

    for name, cols in [("trained", [0, 2]), ("new", [1, 4])]:
        diff[name] = {k: method.paired(avg(k, cols) - avg("switch", cols)) for k in scores if k != "switch"}
    out["saved"] = diff
    return out


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="paired_route")
def main(cfg):
    start = time.monotonic()
    stage, part = cfg.mode.split("_")
    root = Path(cfg.root)
    p = root / stage
    out = p / "route" / part
    out.mkdir(parents=True, exist_ok=False)
    small = stage == "smoke"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    prev = None
    require(stage in ("smoke", "trial") and cfg.seed == 0 and cfg.wandb.mode == "disabled", "settings")
    if not small:
        require(read(root / "smoke/route/grade/receipt.json")["git"] == git, "smoke")
    for k in ["fit", "predict", "grade"][: ["fit", "predict", "grade"].index(part)]:
        a = p / "route" / k
        rec = read(a / "receipt.json")
        require(
            rec["git"] == git and rec["previous"] == prev and all(sha(a / b) == h for b, h in rec["files"].items()),
            "sealed chain",
        )
        prev = digest(rec)
    if prev:
        require(prev == os.environ["ROUTE_PRIOR"], "seal")
    if part == "grade":
        f = p / "grade/cost.npz"
        require(sha(f) == read(p / "grade/receipt.json")["files"]["cost.npz"], "grade")
        result = analyze(
            base.load(p / "route/predict/scores.npz"),
            base.load(p / "route/predict/routes.npz"),
            base.load(f)["observations"][:, :, :2],
        )
        write_json(out / "result.json", result)
    else:
        require(not (p / "grade").exists(), "exposed")
        phase = "smoke" if small else "capture"
        bank = read(p / "bank.json")
        src = root / "gpujob/farm_voice" / phase
        require(digest(bank) == read(build.HERE / "lock.json")[phase]["bank"], "bank")
        role = "practice" if part == "fit" else "audit"
        x, _ = base.inputs(src, read(src / "manifest.json"), role, bank[role])
        w, r = base.previous(small)
        if part == "fit":
            base.save(out / "models.npz", fit(x, w, r))
        else:
            scores, routes = predict(x, base.load(p / "route/fit/models.npz"), w, r)
            base.save(out / "scores.npz", scores)
            base.save(out / "routes.npz", routes)
            other = base.load(p / "predict/scores.npz")
            np.testing.assert_allclose(
                scores["oracle_gate"][:, [0, 2]], other["semantic"][:, [0, 2]], rtol=0, atol=1e-7
            )
    rec = {
        "git": git,
        "previous": prev,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "files": {a.name: sha(a) for a in out.iterdir()},
        "seconds": time.monotonic() - start,
    }
    write_json(out / "receipt.json", rec)
    print(cfg.mode, round(rec["seconds"], 2))


if __name__ == "__main__":
    main()
