import gzip
import json

import numpy as np

from lab.close_call import run
from lab.close_call.policy import ARMS, Agent
from lab.committee import data, stats


def test_first_replay_unchanged():
    p = data.cohort.ROOT / "lab/experiments/results/2026-12-16-disagreement-guided-practice"
    rows = json.loads(gzip.decompress((p / "rows.json.gz").read_bytes()))
    assert stats.compare(rows) == run.read(p / "result.json")


def test_order_and_slates():
    x = np.random.default_rng(1)
    menus = [x.normal(size=(i, 17)) for i in range(2, 10)]
    anchor = [0] * 8
    for s in range(6):
        nominations = run.nominate(menus, anchor, s, 0)
        agents = {k: Agent(k, s + 24) for k in ARMS}
        picks, _, _ = run.route(agents, menus, anchor, s, 0)
        assert all(z["rival"] == nominations[z["task"]] != 0 for z in picks.values())
        assert picks["uniform"] == picks["vote"] == picks["close"] == picks["normalized"]
        assert (
            picks["uniform"]["task"] == np.random.default_rng(np.random.SeedSequence([s + 24, 0, 3])).permutation(8)[0]
        )


def test_blocks():
    def names(p):
        return [k for mode in run.read(p / "split.json").values() for seq in mode.values() for _, k in seq]

    old = names(data.HERE)
    new = names(run.HERE)
    assert len(new) == len(set(new)) == 8488 and not set(new) & set(old)
