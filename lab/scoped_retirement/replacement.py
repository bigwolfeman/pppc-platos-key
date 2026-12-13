"""Filter for categorical rules with possibly misleading feedback. See experiment 1103a6e."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import hydra
import numpy as np

from .run import ROOT, T, digest, replay, step, world

NAMES = ("global", "local", "static", "filter", "sticky")


def update(logp, active, scope, order, action, observed):
    """Update two filters and the hysteretic selection from one logged action per history."""
    ids = np.arange(len(scope))
    prior = logp[ids, scope]
    prior[:, 1] = np.logaddexp(prior[:, 1] + np.log(63 / 64), np.log(1 / 192))
    agree = (order == action[:, None]) == observed[:, None]
    prior += np.where(agree[:, None], np.log(0.85), np.log(0.15))
    posterior = prior - np.logaddexp.reduce(prior, axis=-1, keepdims=True)
    logp[ids, scope] = posterior
    incumbent = active[ids, scope]
    scores = posterior[:, 1]
    challenger = scores.argmax(1)
    active[ids, scope] = np.where(scores.max(1) - scores[ids, incumbent] >= np.log(4), challenger, incumbent)


def simulate(seeds):
    initial, future, keys, order, action, _, noise = (np.stack(x) for x in zip(*(world(s) for s in seeds)))
    n = len(initial)
    m = n * 6
    rows = np.arange(n)
    freq = np.zeros_like(initial)
    active = np.zeros((m, 12), int)
    logp = np.full((m, 12, 2, 3), -np.log(3.0))
    evidence = np.zeros((m, 3, 12, 3))
    hits = []
    phases = []

    def target(time):
        return np.stack((future if time >= 768 else initial, np.where(freq >= 32, future, initial)), axis=1)

    for t in range(T):
        key = keys[:, t]
        a = action[:, t]
        o = order[:, t]
        signal = target(t)[rows, :, key]
        ok = signal == (o == a[:, None]).argmax(1)[:, None]
        batch = (key.repeat(6), o.repeat(6, axis=0), a.repeat(6), (ok[:, :, None] ^ noise[:, None, :, t]).reshape(-1))
        update(logp, active, *batch)
        step(evidence, *batch)
        freq[rows, key] += 1
        if (t + 1) % 12:
            continue
        if not np.allclose(np.exp(logp).sum(-1), 1.0, rtol=0, atol=1e-12):
            raise ValueError("invalid probability")
        choices = np.concatenate(
            [evidence[:, 1:].argmax(-1), logp.argmax(-1).transpose(0, 2, 1), active[:, None]], axis=1
        )
        required = target(t + 1)
        # Evaluation actions are permuted one-to-one, so signal equality is exact; verified against original replay.
        hits.append(choices.reshape(n, 2, 3, len(NAMES), 12) == required[:, :, None, None, :])
        phases.append((initial != future)[:, None, :].astype(int) + (required != initial[:, None, :]))
    return np.stack(hits, axis=-2), np.stack(phases, axis=-2)


def analyze(hits, phase):
    if hits.shape != (256, 2, 3, 5, 128, 12) or phase.shape != (256, 2, 128, 12):
        raise ValueError("incomplete")
    data = hits[..., 64:, :]
    status = phase[:, :, None, 64:, :]
    draws = np.random.default_rng(0).integers(256, size=(10000, 256))

    def compare(eligible, base=0, proposed=3):
        mask = np.broadcast_to(eligible, data[:, :, :, 0].shape)
        axes = (1, 2, 3, 4)
        n = mask.sum(axes)
        old = data[:, :, :, base]
        new = data[:, :, :, proposed]
        fixes = (new & ~old & mask).sum(axes)
        breaks = (~new & old & mask).sum(axes)
        total = (fixes - breaks).sum() / n.sum()
        delta = (fixes - breaks)[draws].sum(1) / n[draws].sum(1)
        return {
            "n": int(n.sum()),
            "correct": dict(zip(NAMES, (data & mask[:, :, :, None]).sum((0, 1, 2, 4, 5)).tolist())),
            "base": NAMES[base],
            "proposed": NAMES[proposed],
            "fixed": int(fixes.sum()),
            "broken": int(breaks.sum()),
            "effect": [float(total), *np.percentile(delta, [2.5, 97.5]).tolist()],
            "worlds": [int((fixes > breaks).sum()), int((fixes == breaks).sum()), int((fixes < breaks).sum())],
        }

    report = {
        "primary": compare(True),
        "changed_vs_static": compare(status == 2, 2),
        "stable_sticky_vs_filter": compare(status == 0, 3, 4),
        "changed": compare(status == 2),
        "stable": compare(status == 0),
        "pending": compare(status == 1),
    }
    for i, s in enumerate(("calendar", "local")):
        for j, k in enumerate(("clean", "independent", "bursts")):
            mask = np.zeros((1, 2, 3, 1, 1), bool)
            mask[:, i, j] = True
            report[s + "_" + k] = compare(mask)
    return report


def smoke():
    keys = [389201, 389202]
    a, p = simulate(keys)
    b, q = replay(keys)
    np.testing.assert_array_equal(a[:, :, :, :2], b[:, :, :, 5:])
    np.testing.assert_array_equal(p, q)
    print("matched two disjoint control worlds")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="scoped_retirement")
def main(cfg):
    if cfg.worlds != 256 or cfg.seed != 0 or cfg.wandb.mode != "disabled":
        raise ValueError("not registered")
    if cfg.mode == "check":
        return smoke()
    d = Path(cfg.root).resolve()
    archive = d / "filters.npz"
    path = d / "result.json"
    manifest = d / "manifest.json"
    source = {name: digest(Path(__file__).with_name(name)) for name in ["run.py", "replacement.py"]}
    if cfg.mode == "measure":

        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

        if git("status", "--porcelain"):
            raise ValueError("dirty")
        d.mkdir(parents=True, exist_ok=False)
        hits, phase = simulate(range(10000, 10256))
        np.savez_compressed(archive, correct=hits, phase=phase)
        path.write_text(json.dumps(analyze(hits, phase), indent=2) + "\n")
        manifest.write_text(
            json.dumps(
                {
                    "commit": git("rev-parse", "HEAD"),
                    "source": source,
                    "worlds": digest(archive),
                    "result": digest(path),
                    "policies": NAMES,
                    "numpy": np.__version__,
                },
                indent=2,
            )
            + "\n"
        )
    elif cfg.mode != "verify":
        raise ValueError("mode")
    m = json.loads(manifest.read_text())
    assert source == m["source"] and digest(path) == m["result"] and digest(archive) == m["worlds"]
    with np.load(archive, allow_pickle=False) as z:
        assert analyze(z["correct"], z["phase"]) == json.loads(path.read_text())
    print("verified filter study")


if __name__ == "__main__":
    main()
