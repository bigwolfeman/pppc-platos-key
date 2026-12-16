"""Fit state translation, verify sparse payoffs, freeze reader choices, and grade in separate CPU invocations."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.active_voice import offline as source
from lab.committee import run as base
from lab.decision_replay.scorer import digest, write_json
from lab.farm_search import cohort
from lab.farm_search.run import filehash
from lab.farm_voice.offline import load_role
from lab.voice_transfer.prepare import read, require

from . import maps, parser, score
from .build import HERE


def typed(forks):
    parsed = []
    for f in forks:
        for o in f["options"]:
            raw = parser.parse(o["prompt"])
            feat = parser.engineer(raw)
            require(np.array_equal(raw, o["raw"]) and np.max(np.abs(feat - o["features"])) < 1e-10, "parser mismatch")
            parsed.append(feat)
    return np.stack(parsed)


def save(path, w):
    np.savez(path, **w)
    with np.load(path, allow_pickle=False) as f:
        require(
            set(w) == set(f.files) and all(np.array_equal(v, f[k]) and np.isfinite(v).all() for k, v in w.items()),
            "resume",
        )
    return filehash(path)


def load(path, h):
    require(filehash(path) == h, "changed weights")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def teacher(out, archive, tiny):
    # No feedback files, test activations, simulator or application metadata needed here.
    src = archive / "gpujob/farm_voice/capture"
    m = read(src / "manifest.json")
    info = read(source.HERE / "lock.json")["capture"]
    require(
        m == read(archive / "gpujob/capture-seal.json")
        and m["parent"] == source.BASE
        and m["git"].startswith("1bac0d3")
        and m["bank"] == info["bank"],
        "prior bank",
    )
    f, feat = source.inputs(archive / "trial", src, m, info, "practice")
    x = np.vstack(feat["qwen"])
    y = typed(f)
    require(x.shape == (4096, 4096) and y.shape == (4096, 17), "source")
    if tiny:
        x = x[:64, :64]
        y = y[:64]
    weights = maps.fit(x, y)
    h = save(out / "map.npz", weights)
    return {"hash": h, "rows": len(x), "source": m["files"]["practice.pt"]}


def design(forks, x, w):
    y = typed(forks)
    x = np.stack([v for block in x for v in block]).astype("d")
    z = maps.apply(w, x)
    est = z["learned"]
    z.update(
        full=x,
        parsed=y,
        identity=y[:, :7],
        exact_action=np.c_[y[:, :7], est[:, 7:]],
        exact_context=np.c_[est[:, :7], y[:, 7:]],
    )
    require(set(z) == set(score.ARMS) - {"rate"}, "features")
    return z


def fit(root, out, info, forks, x, small):
    tasks = load_role(root, info, "practice-private")
    module, game = cohort.pinned()
    bench = module.FarmBenchmark([0])
    pairs = []
    for f, t in zip(forks, tasks, strict=True):
        v = base.public(game, t)
        original, _, anchor = base.event(v)
        indices = f["indices"]
        require(
            f["task"] == t["task_id"]
            and anchor == indices[0] != indices[1]
            and [original["options"][j] for j in indices] == f["options"],
            "identity",
        )
        results = [base.verify(bench, t, v, original, j, anchor) for j in indices]
        pairs.append(
            {"id": t["task_id"], "profit": [a["profit"] for a, _ in results], "hashes": [h for _, h in results]}
        )
    n = 1 if small else 32
    require(len(pairs) == 8 * n, "count")
    w = {}
    counts = {}
    for arm, features in x.items():
        ws = []
        zero = 0
        for s in range(n):
            block = features[16 * s : 16 * s + 16]
            d = block[1::2] - block[::2]
            y = np.diff([r["profit"] for r in pairs[8 * s : 8 * s + 8]], axis=1).ravel() / 1000
            g = d @ d.T
            scale = np.trace(g) / 8
            if scale > 0:
                ws.append(d.T @ np.linalg.solve(g + scale * np.eye(8), y))
            else:
                zero += 1
                ws.append(np.zeros(d.shape[1]))
        counts[arm] = zero
        w[arm] = np.stack(ws)
    write_json(out / "pairs.json", pairs)
    return {"hash": save(out / "readers.npz", w), "zero": counts, "calls": 2 * len(pairs)}


def predict(out, forks, x, w, small):
    require(len(forks) == (4 if small else 512), "coverage")
    rows = []
    start = 0
    for i, f in enumerate(forks):
        s = i // 16
        end = start + len(f["options"])
        scores = {k: (a[start:end] @ w[k][s]).tolist() for k, a in x.items()}
        scores["rate"] = [o["prior"] for o in f["options"]]
        start = end
        rows.append({"id": f["task"], "stream": s, "fork": digest(f), "scores": scores})
    write_json(out / "choices.json", rows)
    return {
        "seal": digest(rows),
        "features": save(out / "values.npz", {k: x[k] for k in ("learned", "parsed")}),
        "n": len(rows),
    }


def grade(root, out, info, past, small):
    choices = read(root / "predict/choices.json")
    require(digest(choices) == past["predict"]["seal"], "not sealed")
    audit = load_role(root, info, "audit")
    tasks = load_role(root, info, "audit-private")
    module, game = cohort.pinned()
    bench = module.FarmBenchmark([0])
    rows = []
    hashes = []
    for t, f, r in zip(tasks, audit, choices, strict=True):
        v = base.public(game, t)
        actual, x, a = base.event(v)
        require(f == actual and digest(f) == r["fork"] and t["task_id"] == r["id"], "menu changed")
        results = [base.verify(bench, t, v, f, j, a) for j in range(len(x))]
        rows.append({**r, "crops": [o["crop"] for o in f["options"]], "outcomes": [z for z, _ in results]})
        hashes.append([h for _, h in results])
    write_json(out / "rows.json", rows)
    write_json(out / "hashes.json", hashes)
    report = score.compare(rows, 1, 4) if small else score.compare(rows)
    sizes = [len(r["crops"]) for r in rows]
    values = load(root / "predict/values.npz", past["predict"]["features"])
    w = load(root / "fit/readers.npz", past["fit"]["hash"])
    report["diagnostics"] = maps.diagnostics(values["parsed"], values["learned"], sizes)
    report["swaps"] = {}
    records = {}
    for k, features in values.items():
        n = len(w[k])
        draws = np.random.default_rng(0).integers(0, n, (10000, n))
        report["swaps"][k], records[k] = score.swaps(rows, w[k], np.split(features, np.cumsum(sizes)[:-1]), draws, k)
    write_json(out / "result.json", report)
    write_json(out / "swaps.json", records)
    return {"plays": sum(sizes), "result": digest(report)}


@hydra.main(version_base="1.3", config_path=str(cohort.ROOT / "configs"), config_name="state_map")
def main(cfg):
    st = time.monotonic()
    root = Path(cfg.root)
    mode, stage = cfg.mode.split("_")
    small = mode == "smoke"
    tiny = bool(cfg.get("tiny", False))
    basepath = root / mode
    out = basepath / stage
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(
        mode in ("trial", "smoke") and cfg.wandb.mode == "disabled" and cfg.seed == 0 and (not tiny or small),
        "settings",
    )
    out.mkdir(exist_ok=False)
    if stage == "teacher":
        result = teacher(out, Path(os.environ["TEACHER_BANK"]), tiny)
        prev = None
    else:
        old = read(root / ("smoke" if tiny else "trial") / "teacher/receipt.json")
        prev = digest(old)
        past = {}
        for k in ["fit", "predict", "grade"][: ["fit", "predict", "grade"].index(stage)]:
            rec = read(basepath / k / "receipt.json")
            require(rec["previous"] == prev and rec["git"] == git, "chain")
            prev = digest(rec)
            past[k] = rec["result"]
        require(prev == os.environ["PRIOR"] and old["git"] == git, "teacher chain")
        phase = "smoke" if small else "capture"
        job = root / "gpujob"
        src = job / "farm_voice" / phase
        meta = read(src / "manifest.json")
        info = read(HERE / "lock.json")[phase]
        require(meta["passed"] and meta["bank"] == info["bank"], "bank")
        if not tiny:
            require(
                meta == read(job / (phase + "-seal.json")) and meta["git"] == git and meta["parent"] == source.BASE,
                "model seal",
            )
        if not small:
            require(
                meta["previous"] == digest(read(job / "smoke-seal.json"))
                and read(root / "smoke/grade/receipt.json")["git"] == git,
                "smoke",
            )
        if stage == "grade":
            result = grade(basepath, out, info, past, small)
        else:
            w = load(root / ("smoke" if tiny else "trial") / "teacher/map.npz", old["result"]["hash"])
            forks, features = source.inputs(basepath, src, meta, info, "practice" if stage == "fit" else "audit")
            x = design(forks, features["qwen"], w)
            if stage == "fit":
                result = fit(basepath, out, info, forks, x, small)
            else:
                result = predict(out, forks, x, load(basepath / "fit/readers.npz", past["fit"]["hash"]), small)
    receipt = {
        "stage": stage,
        "git": git,
        "previous": prev,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "seconds": time.monotonic() - st,
        "result": result,
        "files": {f.name: filehash(f) for f in out.iterdir()},
    }
    write_json(out / "receipt.json", receipt)
    print(cfg.mode, round(receipt["seconds"], 2), result)


if __name__ == "__main__":
    main()
