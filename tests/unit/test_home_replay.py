"""Synthetic fixtures only: tests plumbing, never a scientific result."""

import json
from dataclasses import replace

import pytest

from lab.home_followup.replay import POLICIES, rank, reads
from lab.home_followup.types import Decision, Rule, Stream


def make(n=6):
    rules, ds = [], []
    for i in range(n):
        fam = f"f{i}"
        rules.append(Rule("P", fam, 10 + i, f"note {fam}", f"evidence {fam}"))
        for j in range(6):
            g = "ordinary" if j < 4 else "exception"
            t = 100 + 10 * j + i
            ds.append(Decision(f"{fam}-p{j}", "P", fam, g, "practice", t, t + 1, "r", ("a", "b", "c"), 0))
        for g, t in (("ordinary", 500 + i), ("exception", 600 + i)):
            ds.append(Decision(f"{fam}-a-{g}", "P", fam, g, "audit", t, t + 1, "r", ("a", "b", "c"), 0))
    return Stream("P", tuple(rules), tuple(ds))


def cell(ok=0, nll=1.0, tokens=10):
    return {"ok": ok, "nll": nll, "tokens": tokens}


def make_past(s, fn=lambda d: (0, 0)):
    out = {}
    for d in s.decisions:
        if d.phase == "practice":
            n, f = fn(d)
            out[d.key] = {"none": cell(n, 1.0 + n), "forced": cell(f, 1.0, 12)}
    return out


def test_selection_rules_and_costs():
    s = make()

    def fn(d):  # f0, f1: ordinary rescue; f2, f3: exception rescue; f4: exception rescue and surprise
        i = int(d.family[1])
        if i < 2 and d.group == "ordinary":
            return 0, 1
        if i in (2, 3, 4) and d.group == "exception":
            return 0, 1
        return 0, 0

    past = make_past(s, fn)
    r = rank(s, past)
    assert set(r["banks"]) == set(POLICIES) and r["stats"]["k"] == 2
    assert r["banks"]["ordinary"] == ["f1", "f0"]  # tie on rescue, f1 is more recent
    assert r["banks"]["mixed"] == ["f4", "f3"]  # f0..f4 all tie at 0.5 (two rescues), newest first
    assert r["banks"]["recency"] == ["f5", "f4"] and r["banks"]["all"] == [f"f{i}" for i in range(6)]
    assert r["stats"]["boundary_ties"]["mixed"] == 5 and r["stats"]["boundary_ties"]["ordinary"] == 0
    assert r["stats"]["cost"]["ordinary"] == {"probes": 48, "tokens": 6 * 4 * 22, "arms": ["none", "forced"]}
    assert r["stats"]["cost"]["surprise"]["tokens"] == 6 * 4 * 10 and r["stats"]["cost"]["random"]["probes"] == 0
    assert r["stats"]["union_probe_tokens"] == 6 * 6 * 22
    json.dumps(r)
    assert rank(s, past, 1)["banks"]["random"] == rank(s, past, 1)["banks"]["random"]
    assert len({tuple(rank(s, past, i)["banks"]["random"]) for i in range(8)}) > 1


def test_surprise_uses_ordinary_no_memory_nll_only():
    s = make()
    past = make_past(s)
    for k, v in past.items():
        if k.startswith("f2-p") and int(k[-1]) < 4:
            v["none"]["nll"] = 9.0
        if k.startswith("f3-p") and int(k[-1]) >= 4:
            v["none"]["nll"] = 50.0  # exception NLL must not count
        v["forced"]["nll"] = 99.0 if k.startswith("f0") else v["forced"]["nll"]
    assert rank(s, past)["banks"]["surprise"][0] == "f2"


def test_validation():
    s = make()
    good = make_past(s)
    assert rank(s, good)

    def bad(mut, match, stream=s, **kw):
        p = json.loads(json.dumps(good))
        mut(p)
        with pytest.raises(ValueError, match=match):
            rank(stream, p, **kw)

    bad(lambda p: p.update({"f0-a-ordinary": p["f0-p0"]}), "audit")
    bad(lambda p: p.update({"zzz": p["f0-p0"]}), "unexpected")
    bad(lambda p: p.pop("f0-p5"), "missing")
    bad(lambda p: p["f0-p0"].pop("forced"), "arms")
    bad(lambda p: p["f0-p0"]["none"].pop("nll"), "needs exactly")
    bad(lambda p: p["f0-p0"]["none"].update(ok=2), "ok")
    bad(lambda p: p["f0-p0"]["none"].update(nll=-1.0), "nll")
    bad(lambda p: p["f0-p0"]["none"].update(nll=float("nan")), "nll")
    bad(lambda p: p["f0-p0"]["none"].update(tokens=0), "tokens")
    bad(lambda p: p["f0-p0"]["none"].update(ok=True), "ok")
    # stream shape and time
    for st, m in [
        (make(4), "divisible"),
        (replace(s, decisions=s.decisions + (s.decisions[0],)), "duplicate"),
        (replace(s, decisions=s.decisions[:-1]), "needs"),
        (replace(s, rules=s.rules + (s.rules[0],)), "divisible|duplicate"),
        (replace(s, rules=(replace(s.rules[0], available=105),) + s.rules[1:]), "time leakage"),
        (
            replace(s, decisions=tuple(replace(d, available=700) if d.key == "f1-p2" else d for d in s.decisions)),
            "time leakage",
        ),
    ]:
        with pytest.raises(ValueError, match=m):
            rank(st, good)


def test_reads_scope_and_retrieval():
    s = make()
    r = rank(s, make_past(s))
    item = next(d for d in s.decisions if d.key == "f5-a-exception")
    got = reads(s, r, item)
    assert set(got) == set(POLICIES)
    assert got["recency"] == "note f5" and got["all"] == "note f5"
    out = next(d for d in s.decisions if d.family not in r["banks"]["recency"] and d.phase == "audit")
    assert reads(s, r, out)["recency"] == "" and reads(s, r, out)["all"] == f"note {out.family}"
    with pytest.raises(ValueError, match="audit"):
        reads(s, r, s.decisions[0])
    with pytest.raises(ValueError, match="audit"):
        reads(s, r, replace(item, project="Other"))
    with pytest.raises(ValueError, match="belong"):
        reads(s, {**r, "project": "Other"}, item)
    with pytest.raises(ValueError, match="duplicate or unknown"):
        reads(s, {**r, "banks": {**r["banks"], "mixed": ["f0", "f0"]}}, item)
    for pol, bank in (("mixed", ["f0"]), ("random", ["f0", "f1", "f2"]), ("all", ["f0", "f1"])):
        with pytest.raises(ValueError, match="capacity"):
            reads(s, {**r, "banks": {**r["banks"], pol: bank}}, item)
