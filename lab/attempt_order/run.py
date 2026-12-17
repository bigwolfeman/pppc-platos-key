"""Prefix-masked action acquisition + independent calendar test. See PROTOCOL.md."""

import os
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.bank_dates import build, score
from lab.bank_dates import offline as base
from lab.deadline.learn import unit
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def caps(n):
    return n // 4, n // 2, n, 2 * n, 3 * n


def schedule(n, block):
    rng = np.random.default_rng(20261715 + block)
    return rng.permutation(n), np.stack([rng.permutation(4) for _ in range(n)])


def acquire(x, block, guided, ask):
    n = len(x)
    order, ties = schedule(n, block)
    events = np.full((n, 3), -1, dtype="i1")
    w = np.zeros((4, x.shape[1]))
    for j, (i, t) in enumerate(zip(order, ties, strict=True)):
        ids = t[np.argsort(-(w[t] @ x[i]), kind="stable")] if guided else t
        for z, k in enumerate(ids[:3]):
            ok = bool(ask(i, k))
            events[j, z] = k + 4 * int(ok)
            if ok:
                break
        else:
            k = ids[3]
        if guided:
            w[k] += x[i]
    return events


def decode(log, block):
    n = len(log)
    order, _ = schedule(n, block)
    targets = np.empty(n, dtype=int)
    paid = []
    for i, row in enumerate(log):
        a = row[row >= 0]
        ids = a % 4
        require(
            1 <= len(a) <= 3
            and (a < 8).all()
            and len(set(ids)) == len(a)
            and (a[:-1] < 4).all()
            and (len(a) == 3 or a[-1] >= 4)
            and (row[: len(a)] >= 0).all(),
            "feedback",
        )
        targets[i] = int(ids[-1]) if a[-1] >= 4 else 6 - int(sum(ids))
        paid.append(len(a))
    return order, targets, np.cumsum(paid)


def fit(a, logs):
    # Embed determined-prefix coefficients into the common training span; unobserved targets have coefficient zero.
    n = len(a)
    g = a @ a.T + 0.1 * np.eye(n)
    coef = np.zeros((len(logs), len(caps(n)), n + 1, 4))
    resolved = []
    seen = {}
    for i, events in enumerate(logs):
        indices, y, times = decode(events, i // 4)
        counts = np.searchsorted(times, caps(n), side="right")
        resolved.append(counts.tolist())
        for j, c in enumerate(counts):
            if not c:
                raise ValueError("no completed requests")
            order = indices[:c].argsort()
            ix = indices[:c][order]
            label = y[:c][order]
            key = (ix.tobytes(), ((label - label[0]) % 4).tobytes())
            # Identical determined subsets and cyclic label rotations permit exact reuse of independent solutions.
            if key in seen:
                other, pos, offset = seen[key]
                coef[i, j] = np.roll(coef[other, pos], int(label[0]) - offset, axis=1)
                continue
            t = np.eye(4)[label]
            mu = t.mean(0)
            coef[i, j, ix] = np.linalg.solve(g[np.ix_(ix, ix)], t - mu)
            coef[i, j, -1] = mu
            seen[key] = (i, j, int(label[0]))
    return coef, np.array(resolved)


def predict(a, z, coef):
    # Compile per group: once compiled, each test point uses only one weight matrix, no practice retrieval.
    out = np.empty((len(coef), coef.shape[1], len(z)), dtype="u1")
    for j in range(coef.shape[1]):
        block = coef[:, j]
        weight = a.T @ block[:, :-1].transpose(1, 0, 2).reshape(len(a), -1)
        raw = (z @ weight).reshape(len(z), len(coef), 4).transpose(1, 0, 2) + block[:, None, -1, :]
        require(np.isfinite(raw).all(), "scores")
        out[:, j] = raw.argmax(2)
    return out


def report(pred, logs, items, small):
    y = score.receipts(items, small).argmax(2)
    blocks = len(y) // 4
    n = logs["guided"].shape[1]
    idx = np.random.default_rng(0).integers(0, blocks, (10000, blocks))
    g = np.array([x["intent"] for x in items])
    out = {}
    hit = {}
    counts = {}
    first = {}
    for k, x in pred.items():
        require(x.shape == (len(y), 5, y.shape[1]), "shape")
        hit[k] = x == y[:, None, :]
        paid = (logs[k] >= 0).sum(2).cumsum(1)
        counts[k] = np.array([np.searchsorted(a, caps(n), side="right") for a in paid])
        first[k] = (logs[k][:, : n // 3, 0] >= 4).mean(1)
        out[k] = {
            "correct": hit[k].sum((0, 2)).tolist(),
            "resolved": counts[k].sum(0).tolist(),
            "first_ok": round(sum(first[k]) * (n // 3)),
            "first_n": len(y) * (n // 3),
            "total_calls": int(paid[:, -1].sum()),
        }

    def effect(delta):
        v = delta.reshape(blocks, -1).mean(1)
        return {
            "mean": float(v.mean()),
            "ci": np.percentile(v[idx].mean(1), [2.5, 97.5]).tolist(),
            "up": int(sum(v > 0)),
            "down": int(sum(v < 0)),
        }

    d = hit["guided"].astype(int) - hit["random"]
    out["effects"] = {}
    for j, cap in enumerate(caps(n)):
        change = d[:, j]
        out["effects"][str(cap)] = {
            **effect(change),
            "better": int(sum((change > 0).ravel())),
            "worse": int(sum((change < 0).ravel())),
            "resolved_difference": effect(counts["guided"][:, j] - counts["random"][:, j]),
        }
    dif = np.array([d[:, 2, g == i].mean() for i in np.unique(g)])
    out["first"] = effect(first["guided"] - first["random"])
    out["intent_ci"] = np.percentile(
        np.random.default_rng(0).choice(dif, (10000, len(dif))).mean(1), [2.5, 97.5]
    ).tolist()
    return out


def features(root, small, role):
    phase = "smoke" if small else "capture"
    p = root / ("smoke" if small else "trial")
    src = root / "gpujob/farm_voice" / phase
    bank = read(p / "bank.json")
    lock = read(build.HERE / "lock.json")[phase]
    gather = read(p / "gather.json")
    require(digest(bank) == lock["bank"] and digest(gather) == lock["hashes"]["gather"], "exposure")
    x = base.inputs(src, read(src / "manifest.json"), role, bank[role])
    return x[gather[role], :, 3].mean(1)


@hydra.main(version_base="1.3", config_path=str(base.ROOT / "configs"), config_name="attempt_order")
def main(cfg):
    root = Path(cfg.root)
    mode, part = cfg.mode.split("_")
    small = mode == "smoke"
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    start = time.monotonic()
    p = root / mode
    out = p / "attempt" / part
    out.mkdir(parents=True, exist_ok=False)
    prev = None
    require(cfg.seed == 0 and cfg.wandb.mode == "disabled" and mode in ("smoke", "trial"), "configuration")
    stages = ["mask", "fit", "predict", "grade"]
    if not small:
        require(read(root / "smoke/attempt/grade/receipt.json")["git"] == git, "smoke")
    if part != "grade":
        require(not (p / "grade").exists(), "unblinded")
    for k in stages[: stages.index(part)]:
        d = p / "attempt" / k
        t = read(d / "receipt.json")
        require(
            t["git"] == git and prev == t["previous"] and all(sha(d / f) == h for f, h in t["files"].items()), "seal"
        )
        prev = digest(t)
    if prev:
        require(prev == os.environ["ATTEMPT_PRIOR"], "stage")
    if part != "grade":
        a = features(root, small, "practice")
        mu = a.mean(0)
        a = unit(a - mu)
    if part == "mask":
        f = p / "fit/receipts.npz"
        require(sha(f) == read(p / "fit/receipt.json")["files"]["receipts.npz"], "labels")
        y = base.load(f)["accepted"]
        events = {}
        for key in ["guided", "random"]:
            bank = []
            for i, t in enumerate(y):
                log = acquire(a, i // 4, key == "guided", lambda j, k, t=t: t[j, k])
                ix, target, times = decode(log, i // 4)
                require(
                    np.array_equal(target, t[ix].argmax(1)) and int(times[-1]) == int((log >= 0).sum()),
                    "inconsistent logging",
                )
                bank.append(log)
            events[key] = np.stack(bank)
        base.save(out / "log.npz", events)
    elif part == "fit":
        for key, logs in base.load(p / "attempt/mask/log.npz").items():
            coef, counts = fit(a, logs)
            base.save(out / f"{key}.npz", {"coef": coef, "counts": counts})
    elif part == "predict":
        z = unit(features(root, small, "audit") - mu)
        preds = {}
        f = p / "predict" / ("4.npz" if small else "16.npz")
        require(sha(f) == read(p / "predict/receipt.json")["files"][f.name], "reference")
        ref = base.load(f)["head"]
        for key in ["guided", "random"]:
            preds[key] = predict(a, z, base.load(p / f"attempt/fit/{key}.npz")["coef"])
            require(np.array_equal(preds[key][:, -1], ref), "full policy parity")
        base.save(out / "predictions.npz", preds)
    elif part == "grade":
        items = read(p / "audit.json")
        require(
            digest(items) == read(build.HERE / "lock.json")["smoke" if small else "capture"]["hashes"]["audit"], "audit"
        )
        r = report(
            base.load(p / "attempt/predict/predictions.npz"), base.load(p / "attempt/mask/log.npz"), items, small
        )
        write_json(out / "result.json", r)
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
