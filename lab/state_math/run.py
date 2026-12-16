"""Recover a situation, then use public rules to derive interactions. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search.run import ROOT, filehash
from lab.state_map import maps, parser
from lab.state_map import offline as base
from lab.voice_transfer.prepare import read, require

STATE = [7, 8, 9, 16]
ARMS = ("common", "pointwise", "legal_floor", "common_direct", "exact_action", "identity", "parsed")


def invert(u, min_days, min_cost):
    require(np.isfinite(u).all() and max(abs(u[2]), abs(u[3])) < 40, "invalid learned state")
    days = max(min_days, np.rint(24 * u[0]))
    free = max(1, np.rint(24 * u[1]))
    cash = max(min_cost, np.rint(50 * free * np.exp(u[2])))
    pending = max(0, np.rint((cash + 1) * np.expm1(u[3])))
    return np.array([days, cash, free, pending], dtype=np.float64)


def engineer(actions, est):
    # No true current resources enter this function.
    days = actions[:, 1].max()
    cost = actions[:, 0].max()
    u = est[:, STATE]
    common = invert(u.mean(0), days, cost)
    floor = np.array([days, cost, 1, 0])
    point = np.array([invert(row, days, cost) for row in u])
    out = {}
    for k, s in [
        ("common", np.tile(common, (len(u), 1))),
        ("pointwise", point),
        ("legal_floor", np.tile(floor, (len(u), 1))),
    ]:
        out[k] = np.stack([parser.engineer(row) for row in np.c_[actions, s]])
    out["common_direct"] = est.copy()
    out["common_direct"][:, STATE] = u.mean(0)
    out["common_direct"][:, :7] = out["common"][:, :7]
    return out, common


def design(forks, estimate, exact):
    blocks = []
    start = 0
    states = []
    for f in forks:
        options = f["options"]
        end = start + len(options)
        # Parse only the first line for these arms; the full parser is for the exact benchmarks.
        actions = np.stack(
            [np.array(parser._CROP.fullmatch(o["prompt"].splitlines()[0]).groups(), dtype="d") for o in options]
        )
        vals, u = engineer(actions, estimate[start:end])
        blocks.append(vals)
        states.append(u)
        start = end
    out = {k: np.vstack([x[k] for x in blocks]) for k in blocks[0]}
    out.update(exact_action=np.c_[exact[:, :7], estimate[:, 7:]], identity=exact[:, :7], parsed=exact)
    return out, np.stack(states)


def solve(feat, pairs, n):
    out = {}
    for k, x in feat.items():
        X = x.reshape(n, 8, 2, -1)
        D = X[:, :, 1] - X[:, :, 0]
        w = []
        for i, d in enumerate(D):
            y = np.diff([p["profit"] for p in pairs[i * 8 : i * 8 + 8]], axis=1).ravel() / 1000
            gram = d @ d.T
            scale = np.trace(gram) / 8
            w.append(d.T @ np.linalg.solve(gram + scale * np.eye(8), y) if scale > 0 else np.zeros(d.shape[1]))
        out[k] = np.array(w)
    return out


def predict(forks, features, w, checks):
    start = 0
    rows = []
    for i, (f, r) in enumerate(zip(forks, checks, strict=True)):
        require(r["id"] == f["task"] and r["stream"] == i // 16, "order")
        end = start + len(f["options"])
        scores = {k: (features[k][start:end] @ w[k][i // 16]).tolist() for k in ARMS}
        for k in ["parsed", "identity", "exact_action"]:
            np.testing.assert_allclose(scores[k], r["scores"][k], atol=1.0e-10, rtol=1.0e-10)
            require(np.argmax(scores[k]) == np.argmax(r["scores"][k]), "control mismatch")
        rows.append({"id": f["task"], "scores": scores})
        start = end
    return rows


def summarize(picks, rows, states, actual):
    require(all(a["id"] == b["id"] for a, b in zip(picks, rows, strict=True)) and len(picks) in (4, 512), "join")
    vals = {}
    arms = {}
    comp = {}
    n = len(rows) // 16
    draws = np.random.default_rng(0).integers(0, n, (10000, n)) if n else None
    for a in ARMS:
        chosen = [b["outcomes"][int(np.argmax(t["scores"][a]))] for b, t in zip(rows, picks, strict=True)]
        vals[a] = np.array([u["score"] for u in chosen])
        arms[a] = {
            "mean": float(vals[a].mean()),
            "profit": float(np.mean([u["profit"] for u in chosen])),
            "best": sum(
                u["score"] == max(t["score"] for t in b["outcomes"]) for b, u in zip(rows, chosen, strict=True)
            ),
            "reference": sum(u["success"] for u in chosen),
        }
    for b in ARMS[1:] if n else []:
        d = vals["common"] - vals[b]
        z = d.reshape(n, 16).mean(1)
        comp[b] = {
            "mean": float(d.mean()),
            "ci": np.percentile(z[draws].mean(1), [2.5, 97.5]).tolist(),
            "better": int(sum(d > 0)),
            "worse": int(sum(d < 0)),
            "tied": int(sum(d == 0)),
            "streams": z.tolist(),
        }
    return {
        "arms": arms,
        "common_minus": comp,
        "state_mae": np.mean(abs(states - actual), axis=0).tolist(),
        "exact": np.sum(states == actual, axis=0).tolist(),
    }


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="state_math")
def main(cfg):
    st = time.monotonic()
    basepath = Path(cfg.root)
    small = cfg.mode == "smoke"
    root = basepath / cfg.mode
    stage = cfg.stage
    out = root / "math" / stage
    out.mkdir(parents=True, exist_ok=False)
    require(
        cfg.mode in ("smoke", "trial")
        and cfg.seed == 0
        and cfg.wandb.mode == "disabled"
        and stage in ("fit", "predict", "grade"),
        "config",
    )
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    phase = "smoke" if small else "capture"
    info = read(base.HERE / "lock.json")[phase]
    prev = None
    if not small:
        require(read(basepath / "smoke/math/grade/receipt.json")["git"] == git, "smoke")
    if stage != "fit":
        r = read(root / "math" / ("fit" if stage == "predict" else "predict") / "receipt.json")
        prev = digest(r)
        require(prev == os.environ["MATH_PRIOR"] and r["git"] == git, "chain")
    if stage == "fit":
        require(not (root / "grade").exists(), "examiner")
        src = basepath / "gpujob/farm_voice" / phase
        manifest = read(src / "manifest.json")
        forks, feat = base.source.inputs(root, src, manifest, info, "practice")
        teacher = basepath / ("smoke" if cfg.fixture else "trial") / "teacher"
        m = read(teacher / "receipt.json")
        w = base.load(teacher / "map.npz", m["result"]["hash"])
        pairs = read(root / "fit/pairs.json")
        require(
            filehash(root / "fit/pairs.json") == read(root / "fit/receipt.json")["files"]["pairs.json"]
            and [r["id"] for r in pairs] == [f["task"] for f in forks],
            "practice label integrity",
        )
        est = maps.apply(w, np.vstack(feat["qwen"]))["learned"]
        d, _ = design(forks, est, base.typed(forks))
        trained = solve(d, pairs, 1 if small else 32)
        result = {"hash": base.save(out / "weights.npz", trained)}
    elif stage == "predict":
        require(not (root / "grade").exists(), "opened")
        w = base.load(root / "math/fit/weights.npz", r["result"]["hash"])
        c = read(root / "predict/receipt.json")["result"]
        checks = read(root / "predict/choices.json")
        require(digest(checks) == c["seal"], "parent choices")
        v = base.load(root / "predict/values.npz", c["features"])
        forks = base.load_role(root, info, "audit")
        d, u = design(forks, v["learned"], v["parsed"])
        choices = predict(forks, d, w, checks)
        write_json(out / "choices.json", choices)
        write_json(out / "resources.json", u.tolist())
        result = {"seal": digest(choices), "state": digest(u.tolist())}
    else:
        preds = read(root / "math/predict/choices.json")
        u = read(root / "math/predict/resources.json")
        require(digest(preds) == r["result"]["seal"] and digest(u) == r["result"]["state"], "choices")
        actual = np.array([f["options"][0]["raw"][3:] for f in base.load_role(root, info, "audit")])
        rows = read(root / "grade/rows.json")
        require(filehash(root / "grade/rows.json") == read(root / "grade/receipt.json")["files"]["rows.json"], "rows")
        report = summarize(preds, rows, np.array(u), actual)
        write_json(out / "result.json", report)
        result = {"hash": digest(report)}
    rec = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "previous": prev,
        "result": result,
        "git": git,
        "seconds": time.monotonic() - st,
    }
    write_json(out / "receipt.json", rec)
    print(cfg.mode, stage, result)


if __name__ == "__main__":
    main()
