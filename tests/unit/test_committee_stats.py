"""Synthetic rows only: plumbing tests for lab.committee.stats, never a measurement."""

import copy
import json
import random

import numpy as np
import pytest

from lab.committee import stats
from lab.committee.stats import ARMS, CHECKPOINTS, CONTRASTS, compare

N_ACT = 4


def make_rows(seed=1):
    rng = random.Random(seed)
    rows = []
    for s in range(24):
        for d, n in ((3, 32), (5, 64)):
            for t in range(n):
                outs = [
                    {
                        "score": rng.choice([0.0, 0.5, 1.0, 1.5, rng.random() * 3 - 1]),
                        "profit": rng.randint(-5, 9),
                        "success": rng.random() < 0.4,
                        "status": "completed",
                    }
                    for _ in range(N_ACT)
                ]
                picks = {a: [rng.randrange(N_ACT) for _ in CHECKPOINTS] for a in ARMS}
                picks["rate"] = [picks["rate"][0]] * 4
                rows.append({"id": f"s{s}d{d}t{t}", "stream": s, "d": d, "outcomes": outs, "picks": picks})
    return rows


@pytest.fixture(scope="module")
def rows():
    return make_rows()


@pytest.fixture(scope="module")
def out(rows):
    return compare(rows)


def cell(out, d, cp):
    return next(c for c in out["cells"] if c["d"] == d and c["checkpoint"] == cp)


def loop_column(rows, d, ci, col):
    """Independent plain-Python per-stream values of (score, profit, success) for one column."""
    per = {s: [] for s in range(24)}
    for r in sorted(rows, key=lambda r: (r["stream"], r["id"])):
        if r["d"] != d:
            continue
        outs = r["outcomes"]
        if col == "oracle":
            m = max(o["score"] for o in outs)
            o = next(o for o in outs if o["score"] == m)
        else:
            o = outs[r["picks"][col][ci]]
        per[r["stream"]].append((o["score"], o["profit"], float(o["success"])))
    return per


def loop_diff(rows, d, ci, fn, cols):
    per = [loop_column(rows, d, ci, c) for c in cols]
    return [sum(fn(*(p[s][i] for p in per)) for i in range(len(per[0][s]))) / len(per[0][s]) for s in range(24)]


def loop_ci(diffs):
    draws = np.random.default_rng(0).integers(0, 24, (10000, 24))
    boot = [sum(diffs[i] for i in row) / 24 for row in draws]
    return np.percentile(boot, [2.5, 97.5])


def test_matches_independent_loops(rows, out):
    for d, ci in ((5, 3), (3, 0)):
        c = cell(out, d, CHECKPOINTS[ci])
        for k, (a, b) in enumerate(CONTRASTS):
            e = c["contrasts"][k]
            assert e["name"] == f"{a}-{b}"
            for m, pos in (("score", 0), ("profit", 1), ("success", 2)):
                diffs = loop_diff(rows, d, ci, lambda x, y, pos=pos: x[pos] - y[pos], (a, b))
                assert e[m]["stream_diffs"] == pytest.approx(diffs)
                assert e[m]["mean_diff"] == pytest.approx(sum(diffs) / 24)
                assert e[m]["streams_better"] == sum(x > 0 for x in diffs)
                assert e[m]["streams_worse"] == sum(x < 0 for x in diffs)
                assert e[m]["streams_tie"] == sum(x == 0 for x in diffs)
                if k in (0, 9) and m == "score":
                    assert e[m]["ci95"] == pytest.approx(loop_ci(diffs).tolist())
            pa, pb = loop_column(rows, d, ci, a), loop_column(rows, d, ci, b)
            fa = [x for s in range(24) for x in pa[s]]
            fb = [x for s in range(24) for x in pb[s]]
            assert e["task_wins"] == sum(x[0] > y[0] for x, y in zip(fa, fb))
            assert e["task_losses"] == sum(x[0] < y[0] for x, y in zip(fa, fb))
            assert e["task_ties"] == sum(x[0] == y[0] for x, y in zip(fa, fb))
            assert e["successes_gained"] == sum(x[2] > y[2] for x, y in zip(fa, fb))
            assert e["successes_lost"] == sum(x[2] < y[2] for x, y in zip(fa, fb))
        inter = loop_diff(
            rows, d, ci, lambda j, t, r, u: j[0] - t[0] - r[0] + u[0], ("joint", "task", "rival", "uniform")
        )
        assert c["interaction"]["score"]["stream_diffs"] == pytest.approx(inter)
        assert c["interaction"]["score"]["ci95"] == pytest.approx(loop_ci(inter).tolist())


def test_arm_tables_and_oracle(rows, out):
    d, ci = 5, 2
    c = cell(out, d, 16)
    sub = [r for r in rows if r["d"] == d]
    for arm in (*ARMS, "oracle"):
        v = [x for p in loop_column(rows, d, ci, arm).values() for x in p]
        t = c["arms"][arm]
        assert t["n"] == len(sub) == 24 * 64
        assert t["reference_successes"] == sum(x[2] for x in v)
        assert t["mean_score"] == pytest.approx(sum(x[0] for x in v) / len(v))
        assert t["mean_profit"] == pytest.approx(sum(x[1] for x in v) / len(v))
    best = 0
    for r in sub:
        if r["outcomes"][r["picks"]["joint"][ci]]["score"] == max(o["score"] for o in r["outcomes"]):
            best += 1
    assert c["arms"]["joint"]["best_k"] == best
    assert c["arms"]["oracle"]["best_k"] == len(sub)
    assert c["arms"]["oracle"]["mean_score"] >= max(c["arms"][a]["mean_score"] for a in ARMS)


def test_primary_only_d5_at_32(out):
    flagged = [(c["d"], c["checkpoint"], e["name"]) for c in out["cells"] for e in c["contrasts"] if e["primary"]]
    assert flagged == [(5, 32, "joint-uniform")]
    assert len(out["cells"]) == 8


def test_actions_changed_and_json_safe(rows, out):
    c = cell(out, 3, 4)
    e = c["contrasts"][0]
    want = sum(r["picks"]["joint"][0] != r["picks"]["uniform"][0] for r in rows if r["d"] == 3)
    assert e["actions_changed"] == want
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_identical_arms_have_zero_difference(rows):
    rs = copy.deepcopy(rows)
    for r in rs:
        r["picks"]["joint"] = list(r["picks"]["uniform"])
    e = cell(compare(rs), 5, 32)["contrasts"][0]
    assert e["score"]["ci95"] == [0.0, 0.0]
    assert e["task_ties"] == 24 * 64 and e["actions_changed"] == 0 and e["score"]["streams_tie"] == 24


def test_same_draw_matrix_used(monkeypatch, rows):
    seen = []
    real = stats._percentile_interval
    monkeypatch.setattr(stats, "_percentile_interval", lambda v, dr: (seen.append(id(dr)), real(v, dr))[1])
    compare(rows)
    assert len(set(seen)) == 1 and len(seen) == 8 * (len(CONTRASTS) + 1) * 3


def bad(rows, fn):
    rs = copy.deepcopy(rows)
    fn(rs)
    with pytest.raises((ValueError, TypeError)):
        compare(rs)


def test_validation(rows):
    bad(rows, lambda rs: rs.pop())  # coverage
    bad(rows, lambda rs: rs[1].update(id=rs[0]["id"]))
    bad(rows, lambda rs: rs[0].update(extra=1))
    bad(rows, lambda rs: rs[0].update(stream=24))
    bad(rows, lambda rs: rs[0].update(d=4))
    bad(rows, lambda rs: rs[0]["outcomes"][0].update(score=float("nan")))
    bad(rows, lambda rs: rs[0]["outcomes"][0].update(score=float("inf")))
    bad(rows, lambda rs: rs[0]["outcomes"][0].update(profit=1.5))
    bad(rows, lambda rs: rs[0]["outcomes"][0].update(success=1))
    bad(rows, lambda rs: rs[0]["outcomes"][0].update(status="failed"))
    bad(rows, lambda rs: rs[0]["picks"].update(joint=[0, 0, 0, N_ACT]))
    bad(rows, lambda rs: rs[0]["picks"].update(joint=[0, 0, 0]))
    bad(rows, lambda rs: rs[0]["picks"].pop("geometry"))
    bad(rows, lambda rs: rs[0]["picks"].update(rate=[0, 1, 0, 0]))
    bad(rows, lambda rs: rs[0].update(outcomes=[]))
