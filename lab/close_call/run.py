"""Minimize committee use. See PROTOCOL.md for the second, separately locked cohort."""

import time
from functools import partial
from pathlib import Path

import hydra
import numpy as np

from lab.committee import data, run, stats
from lab.voice_transfer.prepare import read, require

from .policy import ARMS, Agent

HERE = Path(__file__).parent
BLOCKS = [(k, d, n + 300000, small, large) for k, d, n, small, large in data.BLOCKS]
CONTRASTS = (
    [("vote", k) for k in ARMS if k != "vote"]
    + [(k, "uniform") for k in ARMS if k not in ("uniform", "vote")]
    + [("uniform", "rate"), ("vote", "rate")]
)


def allocate():
    old = read(data.HERE / "split.json")
    excluded = {k for m in old.values() for g in m.values() for _, k in g}
    return data.allocate(BLOCKS, excluded)


def nominate(menus, anchors, s, e):
    opts = [(t, j) for t, x in enumerate(menus) for j in range(len(x)) if j != anchors[t]]
    order = np.random.default_rng(np.random.SeedSequence([s + 24, e, 0])).permutation(len(opts))
    rivals = {}
    for i in order:
        t, j = opts[i]
        rivals.setdefault(t, j)
    require(len(rivals) == 8, "missing rival")
    return [rivals[t] for t in range(8)]


def route(agents, menus, anchors, s, e):
    st = time.process_time()
    rivals = nominate(menus, anchors, s, e)
    diffs = np.stack([x[j] - x[a] for x, j, a in zip(menus, rivals, anchors, strict=True)])
    common = time.process_time() - st
    timing = {}
    selections = {}
    for k in ARMS[e % len(ARMS) :] + ARMS[: e % len(ARMS)]:
        st = time.process_time()
        i = agents[k].choose(diffs, e)
        timing[k] = time.process_time() - st
        selections[k] = {
            "task": i,
            "anchor": anchors[i],
            "rival": rivals[i],
            "menu": len(menus[i]),
            "norm": float(np.linalg.norm(diffs[i])),
        }
    # Preserve canonical log order; shared nomination time is not part of any individual selector.
    return {a: selections[a] for a in ARMS}, common, timing


def compare(rows):
    return stats.compare(
        rows, arm_names=(*ARMS, "rate"), comparisons=CONTRASTS, primary=(5, 32, "vote", "close"), factorial=False
    )


@hydra.main(version_base="1.3", config_path=str(data.cohort.ROOT / "configs"), config_name="close_call")
def main(cfg):
    run.execute(
        cfg,
        prepare=partial(data.prepare, blocks=BLOCKS, here=HERE, allocator=allocate),
        train=partial(
            run.practice, arms=ARMS, router=route, shared_key="nomination", factory=lambda k, s: Agent(k, s + 24)
        ),
        select=partial(run.choose, arms=ARMS),
        score=partial(run.grade, evaluate=compare),
    )


if __name__ == "__main__":
    main()
