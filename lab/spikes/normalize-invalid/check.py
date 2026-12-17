"""Null diagnostic using reconstructed public views, closed novel streams only."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lab.normalize import learn as L
from lab.normalize import stats as S
from lab.normalize import world as W


def public(text):
    o = W.parse(text)
    v = tuple(W.apply(o.kind, a, o.fields) for a in range(W.N_ACT[o.kind]))
    return SimpleNamespace(obs=o, outs=v, expert_outs=tuple(v[W.expert_action(j, o)] for j in range(3)), cache={})


def predict(train, test, s, i):
    rng = np.random.default_rng([20261217, s, 2] + ([i] if i else []))
    events = L.log_dec(train, 1024, rng, acc=lambda r, o: bool(rng.random() < L.NULL_P))[:512]
    return L.Decomposed(train, events).decide(test), L.Decomposed(train, events, residual=False).decide(test)


def run():
    ref = S.table(
        S.load(Path(__file__).resolve().parents[2] / "experiments/results/2026-12-17-normalize-trial/per_stream.jsonl")
    )
    agg = Counter()
    bykind = {k: Counter() for k in W.KINDS}
    draws = np.zeros((32, 16, 3), int)
    for s in range(32):
        stream = W.make_stream(20261217, s, "novel")
        train = [public(r.obs.text) for r in stream["practice"]]
        test = [public(r.obs.text) for r in stream["test"]]
        pred = [predict(train, test, s, i) for i in range(16)]
        for j, (t, v) in enumerate(zip(stream["test"], test, strict=True)):
            assert (v.expert_outs, v.outs) == (t.expert_outs, t.outs)
            e0 = v.expert_outs[0]
            a = L.uniq(v.outs)
            e = L.uniq(v.expert_outs)
            other = [o for o in a if o not in e]
            right = t.accepted(e0)
            kind = v.obs.kind
            row = Counter(
                n=1,
                old=int(right),
                outside_n=int(bool(other)),
                one=int(len(other) == 1),
                uniform=sum(map(t.accepted, a)) / len(a),
                uniform_expert=sum(map(t.accepted, e)) / len(e) if e else 0,
                prefer_outside=sum(map(t.accepted, other)) / len(other) if other else int(right),
            )
            for i, (full, gate) in enumerate(pred):
                win, base = map(int, (t.accepted(full[j]), t.accepted(gate[j])))
                draws[s, i] = draws[s, i] + [win, base, int(right)]
                row.update(
                    random=win,
                    gate=base,
                    extras=int(full[j] in other),
                    wins=int(win and not base),
                    losses=int(base and not win),
                    wins_one=int(win and not base and len(other) == 1),
                    losses_one=int(base and not win and len(other) == 1),
                )
            agg.update(row)
            bykind[kind].update(row)
        assert (
            draws[s, 0, 0] == ref[("novel", "null_decomposed", 512, s)]["ok"]
            and draws[s, 0, 2] == ref[("novel", "frozen_e0", 0, s)]["ok"]
        )
    rate = draws.sum(0) / agg["n"]
    return {
        "rates": rate.tolist(),
        "mean": rate.mean(0).tolist(),
        "positive_draws": int(sum(rate[:, 0] > rate[:, 2])),
        "overall": dict(agg),
        "by_kind": {k: dict(v) for k, v in bykind.items()},
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
