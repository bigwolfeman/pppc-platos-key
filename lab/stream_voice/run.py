"""Separate restarts and verification for PROTOCOL.md. Only the report stage can open test grades."""

import itertools
import os
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from lab.decision_replay.run import REGISTERED, ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.farm_search.run import filehash
from lab.farm_voice import actor, offline
from lab.voice_transfer.prepare import read, require

from .memory import Memory, Reader

PHASES = ("stage", "first", "resume", "predict", "report")
ENCODER = digest([*REGISTERED, "nonthinking", "zero-index-layer15", "last-true-token", filehash(Path(actor.__file__))])


def stage(base, mode, folder):
    root = base / mode
    short = mode == "smoke"
    phase = "smoke" if short else "capture"
    job = base / "gpujob"
    src = job / "farm_voice" / phase
    manifest = read(src / "manifest.json")
    info = read(offline.HERE / "lock.json")[phase]
    require(manifest["passed"] and manifest["bank"] == info["bank"], "manifest")
    if not short:
        require(manifest == read(job / "capture-seal.json") and not (root / "rows.json").exists(), "unsealed or graded")
    forks, x = offline.features(root, info, "practice", src, manifest)
    feedback = offline.load_role(root, info, "feedback")
    groups = []
    start = 0
    for _, g in itertools.groupby(forks, key=lambda f: f["task"]):
        world = []
        for f in g:
            n = len(f["options"])
            outcomes = feedback[f["id"]]
            require(len(outcomes) == n and all(a["status"] == "completed" for a in outcomes), "not verified")
            world.append((torch.from_numpy(x["context"][start : start + n].copy()), [a["profit"] for a in outcomes]))
            start += n
        groups.append(world)
    boundary = 1 if short else 16
    require(len(groups) == (2 if short else 64) and start == len(x["context"]), "practice coverage")
    for name, block in [("first", groups[:boundary]), ("resume", groups[boundary:])]:
        torch.save(block, folder / (name + ".pt"))
    return {"events": len(forks), "worlds": len(groups), "dim": int(x["context"].shape[1])}


def observe(folder, role, short):
    sequence = torch.load(folder / "stage" / (role + ".pt"), weights_only=True, map_location="cpu")
    dim = sequence[0][0][0].shape[1]
    fresh = role == "first"
    mem = Memory(dim, ENCODER) if fresh else Memory.load(folder / "first/writer.npz", ENCODER)
    offset = 0 if fresh else (1 if short else 16)
    cut = (1, 2) if short else (4, 8, 16, 32, 48, 64)
    recent = Memory(dim, ENCODER) if not fresh else None
    counts = {}
    elapsed = 0
    times = {}
    for number, world in enumerate(sequence, offset + 1):
        for x, y in world:
            st = time.monotonic()
            mem.observe(x.numpy(), np.array(y), verified=True)
            elapsed += time.monotonic() - st
            if recent is not None and (short or number > 48):
                recent.observe(x.numpy(), np.array(y), verified=True)
        if number in cut:
            st = time.monotonic()
            payload = mem.reader()
            payload.save(folder / role / f"{number}.npz")
            times[str(number)] = time.monotonic() - st
            require(np.array_equal(payload.w, Reader.load(folder / role / f"{number}.npz", ENCODER).w), "not exact")
            counts[str(number)] = mem.count
    if recent is not None:
        recent.reader().save(folder / role / "recent.npz")
        counts["recent"] = recent.count
    mem.save(folder / role / "writer.npz")
    return {
        "counts": counts,
        "observe_seconds": elapsed,
        "publish_seconds": times,
        "writer_bytes": (folder / role / "writer.npz").stat().st_size,
        "reader_bytes": (folder / role / f"{number}.npz").stat().st_size,
    }


def readers(folder, short):
    keys = (1, 2) if short else (4, 8, 16, 32, 48, 64)
    return {
        str(n): Reader.load(
            folder / ("first" if n in keys[: (1 if short else 3)] else "resume") / (str(n) + ".npz"), ENCODER
        )
        for n in [*keys, "recent"]
    }


def predict(base, mode, folder):
    short = mode == "smoke"
    phase = "smoke" if short else "capture"
    root = base / mode
    src = base / "gpujob/farm_voice" / phase
    manifest = read(src / "manifest.json")
    require(not (root / "rows.json").exists(), "test already graded")
    forks, x = offline.features(root, read(offline.HERE / "lock.json")[phase], "audit", src, manifest)
    scores = {k: r.score(x["context"]) for k, r in readers(folder, short).items()}
    frozen = read(root / "frozen.json")
    require(digest(frozen) == read(root / "choose-receipt.json")["result"]["freeze"], "batch identity")
    j = 0
    worst = 0.0
    rows = []
    for f, b in zip(forks, frozen, strict=True):
        require(f["task"] == b["id"] and f["id"] == b["fork"], "missing fork")
        n = len(f["options"])
        v = {k: a[j : j + n].tolist() for k, a in scores.items()}
        j += n
        last = v["2" if short else "64"]
        ref = b["scores"]["context"]
        err = max(abs(a - z) for a, z in zip(last, ref, strict=True))
        worst = max(worst, err)
        require(err < 1e-5 and np.argmax(last) == np.argmax(ref), "not equivalent to batch")
        rows.append({"id": b["id"], "scores": v})
    write_json(folder / "predict/frozen.json", rows)
    return {"n": len(rows), "prediction_hash": digest(rows), "max_score_error": worst}


def contrasts(rows):
    out = {}
    for d, n in ((3, 64), (5, 128)):
        subset = sorted([r for r in rows if r["difficulty"] == d], key=lambda r: r["id"])
        require(len(subset) == n, "wrong size")
        ix = np.random.default_rng(0).integers(0, n, (10000, n))
        table = {}
        scores = {}
        for k in ["4", "8", "16", "32", "48", "64", "recent"]:
            values = [r["outcomes"][int(np.argmax(r["scores"][k]))] for r in subset]
            s = np.array([v["score"] for v in values])
            scores[k] = s
            table[k] = {
                "n": n,
                "mean": float(s.mean()),
                "profit": float(np.mean([v["profit"] for v in values])),
                "success": sum(v["success"] for v in values),
                "best": sum(
                    v["score"] == max(o["score"] for o in r["outcomes"]) for r, v in zip(subset, values, strict=True)
                ),
            }
        deltas = {}
        for k in ["16", "recent"]:
            z = scores["64"] - scores[k]
            deltas[k] = {
                "mean": float(z.mean()),
                "ci95": np.percentile(z[ix].mean(1), [2.5, 97.5]).tolist(),
                "better": int(sum(z > 0)),
                "worse": int(sum(z < 0)),
                "tied": int(sum(z == 0)),
            }
        out[str(d)] = {"table": table, "vs": deltas}
    return out


def report(base, mode, folder):
    short = mode == "smoke"
    r = read(folder / "predict/frozen.json")
    tasks = read(base / mode / "rows.json")
    require(digest(tasks) == read(base / mode / "grade-receipt.json")["result"]["outcomes"], "outcome mismatch")
    for a, b in zip(r, tasks, strict=True):
        require(a["id"] == b["id"], "row order")
        a.update(difficulty=b["difficulty"], outcomes=b["outcomes"])
    old = torch.load(folder / "stage/first.pt", weights_only=True, map_location="cpu")
    models = readers(folder, short)
    pairs = []
    for world in old:
        for x, y in world:
            pairs.append(
                [
                    y[int(np.argmax(models[k].score(x.numpy())))] == max(y)
                    for k in (("1", "2") if short else ("16", "64"))
                ]
            )
    t = np.array(pairs)
    diag = {
        "n": len(pairs),
        "initial": int(sum(t[:, 0])),
        "final": int(sum(t[:, 1])),
        "lost": int(sum(t[:, 0] & ~t[:, 1])),
        "new": int(sum(~t[:, 0] & t[:, 1])),
    }
    result = {"practice": diag, "audit": {} if short else contrasts(r)}
    write_json(folder / "report/result.json", result)
    return result


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="stream_voice")
def main(cfg):
    base = Path(cfg.root)
    out = base / cfg.mode / "stream"
    stage_id = cfg.stage
    short = cfg.mode == "smoke"
    prev = None
    start = time.monotonic()
    require(
        stage_id in PHASES and cfg.mode in ("smoke", "trial") and cfg.wandb.mode == "disabled" and cfg.seed == 0,
        "config",
    )
    for name in PHASES[: PHASES.index(stage_id)]:
        receipt = read(out / name / "receipt.json")
        require(receipt["previous"] == prev and receipt["encoder"] == ENCODER and receipt["stage"] == name, "stage")
        for rel, h in receipt["files"].items():
            if name == "stage" and rel != stage_id + ".pt":
                continue
            if name == "stage" or rel != "writer.npz" or stage_id == "resume":
                require(filehash(out / name / rel) == h, "payload drift")
        prev = digest(receipt)
    if prev:
        require(prev == os.environ["PRIOR"], "prior")
    p = out / stage_id
    p.mkdir(parents=True, exist_ok=False)
    if stage_id == "stage":
        result = stage(base, cfg.mode, p)
    elif stage_id in ("first", "resume"):
        result = observe(out, stage_id, short)
    elif stage_id == "predict":
        result = predict(base, cfg.mode, out)
    else:
        result = report(base, cfg.mode, out)
    rec = {
        "stage": stage_id,
        "encoder": ENCODER,
        "previous": prev,
        "seconds": time.monotonic() - start,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "files": {f.name: filehash(f) for f in p.iterdir()},
        "result": result,
    }
    write_json(p / "receipt.json", rec)
    print(stage_id, round(rec["seconds"], 3), digest(rec), result if stage_id != "report" else result["practice"])


if __name__ == "__main__":
    main()
