"""Replay randomized bandit observations on scope-specific and global clocks. See PROTOCOL.md."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import hydra
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("default", "cumulative", "global", "local", "cumulative0", "global0", "local0")
WEIGHT = np.repeat([8, 4, 2, 1], 3)
T = 1536


def step(evidence, scopes, order, action, reward):
    """The update receives one public observation per independent process, never the correct answer."""
    idx = np.arange(len(evidence))
    signal = (order == action[:, None]).argmax(1)
    evidence[:, 1] *= 2 ** (-1 / 64)
    evidence[idx, 2, scopes] *= 2 ** (-12 / 64)
    evidence[idx, :, scopes, signal] += np.where(reward, 1.0, -1.0)[:, None]


def choose(evidence):
    winner = evidence.argmax(-1)
    gain = evidence.max(-1) - evidence[..., 0]
    return np.concatenate((np.zeros_like(winner[:, :1]), np.where(gain >= 2, winner, 0), winner), axis=1)


def world(seed):
    rng = np.random.default_rng(seed)
    old = rng.integers(3, size=12)
    changed = rng.permutation(12) < 6
    new = (old + changed * rng.integers(1, 3, size=12)) % 3
    trip = rng.choice(12, size=T, p=WEIGHT / WEIGHT.sum())
    order = rng.random((T, 3)).argsort(-1)
    action = rng.integers(3, size=T)
    test_order = rng.random((T // 12, 12, 3)).argsort(-1)
    noise = np.stack((np.zeros(T, bool), rng.random(T) < 0.1, np.repeat(rng.random(T // 12) < 0.1, 12)))
    return old, new, trip, order, action, test_order, noise


def replay(seeds):
    old, new, trip, order, action, test_order, noise = (np.stack(x) for x in zip(*(world(s) for s in seeds)))
    n = len(old)
    ix = np.arange(n)
    freq = np.zeros_like(old)
    changed = old != new
    if (
        not np.all(changed.sum(1) == 6)
        or noise[:, 0].any()
        or not all((np.sort(arr, axis=-1) == np.arange(3)).all() for arr in (order, test_order))
    ):
        raise ValueError("randomization failed")
    evidence = np.zeros((n * 6, 3, 12, 3))
    out = []
    status = []

    def switches(t):
        return np.stack((changed & (t >= T // 2), changed & (freq >= 32)), axis=1)

    for t in range(T):
        scope = trip[:, t]
        o = order[:, t]
        a = action[:, t]
        current = np.where(switches(t), new[:, None], old[:, None])[ix, :, scope]
        correct = o[ix[:, None], current] == a[:, None]
        observed = (correct[:, :, None] ^ noise[:, None, :, t]).reshape(-1)
        step(evidence, scope.repeat(6), o.repeat(6, axis=0), a.repeat(6), observed)
        freq[ix, scope] += 1
        if (t + 1) % 12:
            continue
        switched = switches(t + 1)
        target = np.where(switched, new[:, None], old[:, None])
        pred = choose(evidence).reshape(n, 2, 3, 7, 12)
        view = test_order[:, t // 12, None, None, None, :, :]
        y = np.take_along_axis(view, pred[..., None], axis=-1) == np.take_along_axis(
            view, target[:, :, None, None, :, None], axis=-1
        )
        if not (y[..., 0] == (pred == target[:, :, None, None, :])).all():
            raise ValueError("permutation mismatch")
        out.append(y[..., 0])
        status.append(np.where(switched, 2, changed[:, None].astype(int)))
    return np.stack(out, axis=-2), np.stack(status, axis=-2)


def summarize(data, labels):
    # (world, schedule, corruption, policy, block, project); phase 0 stable, 1 pending, 2 switched.
    if data.shape != (256, 2, 3, 7, 128, 12) or labels.shape != (256, 2, 128, 12):
        raise ValueError("incomplete archive")
    y = data[..., 64:, :]
    phase = labels[:, :, None, 64:, :]
    if not ((phase == 0).sum(-1) == 6).all() or (phase[:, 0] == 1).any():
        raise ValueError("bad activation schedule")
    if not (data[:, 0, :, :, 0, :] == data[:, 1, :, :, 0, :]).all():
        raise ValueError("unpaired starts")
    draws = np.random.default_rng(0).integers(256, size=(10000, 256))

    def interval(v):
        assert v.shape == (256,)
        lower, upper = np.percentile(v[draws].mean(1), [2.5, 97.5])
        return [float(v.mean()), float(lower), float(upper)]

    def counts(inc):
        mask = np.broadcast_to(inc, y[:, :, :, 0].shape)
        n = int(mask.sum())
        p = y[:, :, :, 3]
        q = y[:, :, :, 2]
        return {
            "n": n,
            "wins": int((p & ~q & mask).sum()),
            "losses": int((~p & q & mask).sum()),
            "correct": dict(zip(POLICIES, (y & mask[:, :, :, None]).sum((0, 1, 2, 4, 5)).tolist())),
        }

    d = y[:, :, :, 3].astype(float) - y[:, :, :, 2]
    free = y[:, :, :, 6].astype(float) - y[:, :, :, 5]
    agg = (1, 2, 3, 4)
    stable = phase == 0
    out = {
        "overall": counts(True),
        "stable": counts(stable),
        "pending": counts(phase == 1),
        "changed": counts(phase == 2),
        "primary": interval(d.mean(agg)),
        "unpenalized": interval(free.mean(agg)),
        "stable_effect": interval((d * stable).mean(agg) * 2),
        "hurdle_interaction": interval((d - free).mean(agg)),
        "activity_weighted": interval((d * WEIGHT / WEIGHT.mean()).mean(agg)),
        "rates": {str(k): counts(WEIGHT == k) for k in [8, 4, 2, 1]},
        "cells": {},
    }
    for i, schedule in enumerate(("calendar", "local")):
        for j, noise in enumerate(("clean", "independent", "burst")):
            mask = np.zeros_like(d, bool)
            mask[:, i, j] = True
            out["cells"][schedule + "_" + noise] = {**counts(mask), "difference": interval(d[:, i, j].mean((1, 2)))}
    return out


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="scoped_retirement")
def main(cfg):
    root = Path(cfg.root).resolve()
    if cfg.worlds != 256 or cfg.seed != 0 or cfg.wandb.mode != "disabled":
        raise ValueError("not locked")
    if cfg.mode == "check":
        y, labels = replay([783123, 987654])
        assert y.shape == (2, 2, 3, 7, 128, 12) and labels.shape == (2, 2, 128, 12)
        print("two disjoint smoke worlds complete")
        return
    archive = root / "worlds.npz"
    result = root / "result.json"
    manifest = root / "manifest.json"
    if cfg.mode == "measure":

        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

        if git("status", "--porcelain"):
            raise ValueError("unclean")
        root.mkdir(parents=True, exist_ok=False)
        y, phase = replay(range(256))
        np.savez_compressed(archive, correct=y, phase=phase)
        result.write_text(json.dumps(summarize(y, phase), sort_keys=True, indent=2) + "\n")
        manifest.write_text(
            json.dumps(
                {
                    "commit": git("rev-parse", "HEAD"),
                    "numpy": np.__version__,
                    "source": digest(Path(__file__)),
                    "worlds": digest(archive),
                    "policies": POLICIES,
                    "result": digest(result),
                },
                indent=2,
            )
            + "\n"
        )
    elif cfg.mode != "verify":
        raise ValueError("unknown mode")
    m = json.loads(manifest.read_text())
    assert digest(archive) == m["worlds"] and digest(Path(__file__)) == m["source"] and digest(result) == m["result"]
    with np.load(archive, allow_pickle=False) as z:
        assert summarize(z["correct"], z["phase"]) == json.loads(result.read_text())
    print("verified 256 paired worlds")


if __name__ == "__main__":
    main()
