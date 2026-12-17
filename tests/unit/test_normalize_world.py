"""Normalize world: parse round trips, oracle, split, experts, receipts, flips (no arm accuracy is asserted)."""

import re
from pathlib import Path

import numpy as np
import pytest

from lab.normalize import world as W

SRC = {"id": "src-0a1b2c", "hint": "ba-KE", "act": {k: 0 for k in W.KINDS}, "sep": "/", "clock12": False, "off": 3,
       "cur": "EUR"}
VALS = {
    "date": {"a": 3, "b": 4, "y": 2025, "hh": 23, "mm": 5, "off": 3},
    "week": {"y": 2025, "w": 10, "dow": 2},
    "amount": {"amt": "1.234,565"},
    "count": {"n": 13, "total": 50, "void": 3},
}


@pytest.mark.parametrize("kind", W.KINDS)
@pytest.mark.parametrize("split", ("practice", "test"))
@pytest.mark.parametrize("clock12", (False, True))
def test_every_template_and_header_round_trips(kind, split, clock12):
    src = dict(SRC, clock12=clock12, sep=".")
    for bi in range(len(W.TEMPLATES[kind][split])):
        for hi in range(len(W.HEADERS[split])):
            class R:  # fixed template choice
                calls = iter([bi, hi])

                def integers(self, n):
                    return next(self.calls)

            text = W.render(R(), kind, VALS[kind], src, split, "rejected" if kind == "count" else None)
            o = W.parse(text)
            assert o.kind == kind and o.hint == "ba-KE" and o.src == "src-0a1b2c"
            assert o.fields == VALS[kind], text


def test_action_semantics():
    f = {"amt": "0.125"}
    assert W.apply("amount", 0, f) == "13"  # US half-up
    assert W.apply("amount", 1, f) == "12"  # US half-even
    assert W.apply("amount", 2, f) == "12"  # truncate
    assert W.apply("amount", 3, f) == "12500"  # EU reads the dot as a thousands mark
    assert W.apply("amount", 0, {"amt": "1.234"}) == "123" and W.apply("amount", 3, {"amt": "1.234"}) == "123400"
    assert W.apply("amount", 0, {"amt": "1,234.56"}) == "123456" and W.apply("amount", 3, {"amt": "1,234.56"}) is None
    d = {"a": 3, "b": 4, "y": 2025, "hh": 1, "mm": 0, "off": 2}
    assert W.apply("date", 0, d) == "2025-03-03" and W.apply("date", 1, d) == "2025-04-02"
    assert W.apply("date", 2, d) == "2025-03-04" and W.apply("date", 3, d) == "2025-04-03"
    assert W.apply("date", 0, {**d, "a": 13}) is None
    c = {"n": 13, "total": 50, "void": 3}
    assert [W.apply("count", a, c) for a in range(4)] == ["13", "37", "34", "10"]
    # 2022: Jan 1 is a Saturday. Week 10, Wednesday: ISO week 1 starts Jan 3, US Dec 26, Saturday-start Jan 1
    w = {"y": 2022, "w": 10, "dow": 2}
    assert [W.apply("week", a, w) for a in range(3)] == ["2022-03-09", "2022-03-02", "2022-03-09"]
    assert W.apply("week", 0, {"y": 2025, "w": 53, "dow": 0}) is None


def test_week_label_round_trip():
    import datetime as dt
    for system in W.MENU["week"]:
        a = W.MENU["week"].index(system)
        for n in range(0, 3000, 7):
            d = dt.date(2021, 1, 1) + dt.timedelta(days=n)
            y, wk = W._wk_label(d, system)
            assert W.apply("week", a, {"y": y, "w": wk, "dow": d.weekday()}) == d.isoformat()


@pytest.mark.parametrize("regime", ("inherited", "novel"))
def test_stream_gates(regime):
    for seed in (1, 2, 3):
        s = W.make_stream(seed, 0, regime)
        recs = s["practice"] + s["test"] + [r for p in s["pairs"] for r in p]
        assert len(s["practice"]) == 672 and len(s["test"]) == 384 and len(s["pairs"]) == 48
        for r in recs:  # rule oracle accepted, receipt is digest-only
            assert r.outs[r.true_action] == r.truth and r.accepted(r.truth)
            fresh = W.parse(r.obs.text)  # experts see parsed text only
            assert tuple(r.outs[W.expert_action(j, fresh)] for j in range(3)) == r.expert_outs
        ps, ts = {r.source for r in s["practice"]}, {r.source for r in s["test"]}
        assert not ps & ts and len(ps) == 12 and len(ts) == 12
        assert not {r.obs.text for r in s["practice"]} & {r.obs.text for r in s["test"]}
        assert not {r.source for p in s["pairs"] for r in p} & (ps | ts)
        for kind in W.KINDS:  # practice and test templates and label words are disjoint
            assert not set(W.TEMPLATES[kind]["practice"]) & set(W.TEMPLATES[kind]["test"])
        assert not set(W.HEADERS["practice"]) & set(W.HEADERS["test"])
        pl = {w for v in W.LABELS["practice"].values() for w in v}
        assert not pl & {w for v in W.LABELS["test"].values() for w in v}
        hints = {r.obs.hint for r in s["practice"]}
        assert hints == {r.obs.hint for r in s["test"]} == set(s["world"]["codes"])
        acts = {k: {r.true_action for r in recs if r.obs.kind == k} for k in W.KINDS}
        if regime == "inherited":
            assert all(acts[k] <= set(W.IMAGE[k]) for k in W.KINDS)
        else:
            assert any(acts[k] - set(W.IMAGE[k]) for k in W.KINDS)


def test_pairs_change_one_token_and_flip_truth():
    s = W.make_stream(5, 0, "novel")
    for ra, rb in s["pairs"]:
        assert ra.truth != rb.truth and ra.obs.hint != rb.obs.hint and ra.obs.fields == rb.obs.fields
        ta = ra.obs.text.replace(ra.obs.src, "S").replace(ra.obs.hint, "H")
        tb = rb.obs.text.replace(rb.obs.src, "S").replace(rb.obs.hint, "H")
        assert ta == tb


def test_determinism_and_stream_independence():
    a, b, c = W.make_stream(7, 0, "novel"), W.make_stream(7, 0, "novel"), W.make_stream(7, 1, "novel")
    assert [r.obs.text for r in a["test"]] == [r.obs.text for r in b["test"]]
    assert [r.obs.text for r in a["test"]] != [r.obs.text for r in c["test"]]
    assert not {r.source for r in a["practice"]} & {r.source for r in c["practice"]}
    assert a["world"]["codes"] != c["world"]["codes"] or a["world"]["hint_action"] != c["world"]["hint_action"]


def test_hidden_convention_not_in_text_and_deviation_rate():
    s = W.make_stream(11, 0, "inherited")
    for r in s["practice"][:50]:
        assert str(r.truth) not in r.obs.text.split("src-")[0]
    dev = []
    for k in range(10):
        st = W.make_stream(100 + k, 0, "inherited")
        h = st["world"]["hint_action"]
        for src in st["sources"]["practice"] + st["sources"]["test"]:
            dev += [src["act"][kk] != h[src["hint"]][kk] for kk in W.KINDS]
    assert 0.04 < np.mean(dev) < 0.16  # about DEVIATE minus draws that land back on the hint action


def test_learners_never_touch_hidden_state():
    src = (Path(W.__file__).parent / "learn.py").read_text()
    for banned in ("hidden", "true_action", ".truth", "digest", "hint_action"):
        assert banned not in re.sub(r'"""[\s\S]*?"""', "", src), banned
