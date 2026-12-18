"""Independent replay transfer. NumPy-only world, writer, predictor and paired estimands. See PROTOCOL.md."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lab.portable_rehearsal.learner import Writer
from lab.portable_rehearsal.serve import predict, states

DATA = Path(__file__).resolve().parent / "data"
ARMS = ("once", "immediate", "spaced", "prior", "fixed")
SCENES = ("balanced", "balanced_noisy", "skewed", "skewed_noisy")
NOISE = np.tile(np.repeat([0.0, 0.1], 4), 2)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(f):
    return json.loads(f.read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def steps(small):
    return (16, 32) if small else (256, 512, 1024, 1232)


def features(role, small):
    if small:
        return np.random.default_rng(811 + int(role == "audit")).normal(size=(32, 64)).astype("f")
    files = read(DATA / "manifest.json")["files"]
    slices = []
    for f in sorted(DATA.glob(role + "-*.npz")):
        require(sha(f) == files[f.name], "bank digest")
        slices.append(states(f))
    result = np.vstack(slices)
    require(result.shape == ((1232 if role == "practice" else 3080), 4096), "coverage")
    return result


def oracle(role, i, small):
    # This is an evaluator, not part of the policy. No labels passed to the learner.
    from datetime import date, timedelta

    if small:
        ids = np.tile(np.arange(8), 4)
        start = "2028-02-07"
    else:
        p = DATA / (role + ".json")
        require(sha(p) == read(DATA / "manifest.json")["files"][p.name], "metadata")
        rows = read(p)
        ids = np.array([t["intent"] for t in rows])
        start = rows[0]["start"]
        require(
            all(t["start"] == start for t in rows)
            and np.all(np.bincount(ids, minlength=77) == (16 if role == "practice" else 40)),
            "categories",
        )
    days = np.array(
        [d for k in range(1, 16) if (d := date.fromisoformat(start) + timedelta(days=k)).weekday() < 5],
        dtype="datetime64[D]",
    )[[0, 1, 3, 6]]
    require(np.array_equal(days, np.busday_offset(np.datetime64(start), [1, 2, 4, 7])), "calendar")
    perm = np.random.default_rng([20261801, i]).permutation(8 if small else 77)
    ys = []
    for counts in [[2] * 4, [5, 1, 1, 1]] if small else [[20, 19, 19, 19], [50, 9, 9, 9]]:
        y = np.repeat(np.arange(4), counts)[perm][ids]
        group = (y + np.arange(4)[:, None]) % 4
        require(np.all(np.sort(group, axis=0) == np.arange(4)[:, None]), "balance")
        ys.extend([group, group])
    return np.vstack(ys)


def schedule(i, n):
    return np.random.default_rng([20261802, i]).permutation(n), np.random.default_rng([20261803, i]).random((n, 3))


class Feedback:
    def __init__(self, labels, flip):
        self._answers = labels
        self._flip = flip
        self.n = 0

    def observe(self, t, actions):
        require(
            t == self.n
            and t < self._answers.shape[1]
            and actions.shape == (16,)
            and actions.dtype.kind in "iu"
            and ((actions >= 0) & (actions < 4)).all(),
            "receipt violation",
        )
        self.n += 1
        return (actions == self._answers[:, t]) ^ (self._flip[t] < NOISE)


def interact(x, coins, provider, arm, folder, small):
    n, d = x.shape
    checkpoints = steps(small)
    require(n == checkpoints[-1] and coins.shape == (n, 2), "exposure")
    actions = np.empty((16, n), dtype="u1")
    bits = np.empty((16, n), dtype="u1")
    freq = np.zeros((len(checkpoints), 16), dtype="u1")
    if arm in ARMS[:3]:
        writer = Writer(d, 16, chunk=(16 if small else 256) if arm == "spaced" else 1, passes=1 if arm == "once" else 8)
    elif arm == "prior":
        hits = np.ones((16, 4))
        trials = np.full((16, 4), 4)
    else:
        raise ValueError(arm)
    for t, row in enumerate(x):
        if arm == "prior":
            u, v = coins[t]
            a = np.full(16, t) if t < 4 else (np.full(16, int(4 * v)) if u < 0.1 else (hits / trials).argmax(1))
        else:
            a = writer.choose(row, coins[t])
        response = provider.observe(t, a)
        actions[:, t] = a
        bits[:, t] = response
        if arm == "prior":
            hits[np.arange(16), a] += response
            trials[np.arange(16), a] += 1
        else:
            writer.observe(response)
        if t + 1 in checkpoints:
            if arm == "prior":
                freq[checkpoints.index(t + 1)] = (hits / trials).argmax(1)
            else:
                if t + 1 == n:
                    writer.flush()
                require(not writer.buffer and writer.updates == (t + 1) * writer.passes, "charge or chunk")
                p = folder / f"{arm}-{t + 1}.npz"
                writer.export(p)
                with np.load(p, allow_pickle=False) as saved:
                    require(
                        np.array_equal(writer.weight, saved["weight"])
                        and np.array_equal(writer.total / writer.n, saved["center"]),
                        "checkpoint",
                    )
    require(provider.n == n, "receipt count")
    if arm == "prior":
        np.save(folder / "prior.npy", freq, allow_pickle=False)
    return actions, bits


def fit_block(args, *, loader=features):
    path, i, small = args
    folder = path / str(i)
    folder.mkdir(exist_ok=False)
    x = loader("practice", small)
    order, u = schedule(i, len(x))
    x = x[order]
    y = oracle("practice", i, small)[:, order]
    logs = []
    for arm in ARMS[:-1]:
        a, b = interact(x, u[:, :2], Feedback(y, u[:, 2]), arm, folder, small)
        require(np.array_equal(b, (a == y) ^ (u[None, :, 2] < NOISE[:, None])), "response")
        logs.append((a, b))
    require(
        np.array_equal(logs[0][0][:, : steps(small)[0]], logs[2][0][:, : steps(small)[0]]), "prefix action mismatch"
    )
    if small:
        temp = folder / "probe"
        temp.mkdir()
        a, b = logs[2]
        changed = np.where(y == a, y, (y + 1 + (a == ((y + 1) % 4))) % 4)
        test = interact(x, u[:, :2], Feedback(changed, u[:, 2]), "spaced", temp, True)
        require(np.array_equal(test[0], a) and np.array_equal(test[1], b), "poisoned unchosen labels")
        require(
            np.array_equal(predict(temp / "spaced-32.npz", x), predict(folder / "spaced-32.npz", x)), "poisoned score"
        )
    np.savez(folder / "ledger.npz", actions=np.stack([a for a, _ in logs]), bits=np.stack([b for _, b in logs]))
    return i


def choose_block(args, *, loader=features):
    path, i, small = args
    folder = path / "fit" / str(i)
    z = loader("audit", small)
    pred = np.zeros((len(steps(small)), 5, 16, len(z)), dtype="u1")
    for j, k in enumerate(steps(small)):
        for a, arm in enumerate(ARMS[:3]):
            f = folder / f"{arm}-{k}.npz"
            pred[j, a] = predict(f, z)
            require(np.array_equal(pred[j, a], predict(f, z)), "restored read")
    pred[:, 3] = np.load(folder / "prior.npy", allow_pickle=False)[:, :, None]
    require(np.all(pred < 4), "decisions")
    np.save(path / f"predict/{i}.npy", pred, allow_pickle=False)
    return i


def compare(a, b):
    d = a.astype(int) - b
    blocks = d.reshape(len(d), -1).mean(1)
    boot = np.random.default_rng(0).choice(blocks, (10000, len(blocks))).mean(1)
    return {
        "mean": float(blocks.mean()),
        "ci": np.percentile(boot, [2.5, 97.5]).tolist(),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
        "up": int((blocks > 0).sum()),
        "down": int((blocks < 0).sum()),
    }


def assess(path, small):
    hits = []
    practice = []
    rare = []
    served_rare = []
    for i in range(2 if small else 32):
        pred = np.load(path / f"predict/{i}.npy", allow_pickle=False)
        t = oracle("audit", i, small)
        y = oracle("practice", i, small)
        order, _ = schedule(i, y.shape[1])
        y = y[:, order]
        modal = np.tile(np.arange(4), 4)[:, None]
        actual = np.zeros((5, *y.shape), dtype="u1")
        actual[:4] = np.load(path / f"fit/{i}/ledger.npz", allow_pickle=False)["actions"]
        hits.append(pred == t)
        practice.append(actual == y)
        rare.append(t != modal)
        served_rare.append(y != modal)
    hits = np.stack(hits)
    practice = np.stack(practice)
    rare = np.stack(rare)
    served_rare = np.stack(served_rare)
    summary = {}
    for l, stratum in enumerate(SCENES):
        col = slice(l * 4, l * 4 + 4)
        group = {}
        for j, k in enumerate(steps(small)):
            h = hits[:, j, :, col]
            p = practice[:, :, col, :k]
            r = rare[:, col]
            s = served_rare[:, col, :k]
            group[str(k)] = {
                "test_n": int(r.size),
                "practice_n": int(s.size),
                "rare_n": int(r.sum()),
                "arms": {
                    arm: {
                        "test": int(h[:, a].sum()),
                        "rare": int((h[:, a] & r).sum()),
                        "practice": int(p[:, a].sum()),
                        "practice_rare": int((p[:, a] & s).sum()),
                    }
                    for a, arm in enumerate(ARMS)
                },
                "test_vs": {arm: compare(h[:, 2], h[:, a]) for a, arm in enumerate(ARMS) if a != 2},
                "practice_vs": {arm: compare(p[:, 2], p[:, a]) for a, arm in enumerate(ARMS) if a != 2},
            }
        summary[stratum] = group
    np.savez_compressed(
        path / "grade/blocks.npz",
        hits=np.packbits(hits, axis=-1),
        practice=np.packbits(practice, axis=-1),
        rare=np.packbits(rare, axis=-1),
        served_rare=np.packbits(served_rare, axis=-1),
        n=np.array([hits.shape[-1], practice.shape[-1]]),
    )
    return summary
