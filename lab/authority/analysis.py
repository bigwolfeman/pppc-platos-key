"""Descriptive writer metrics and paired model contrasts. See PROTOCOL.md."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

from lab.invariance.render import require
from platokey.stats import paired_diff

from .world import ARMS, VIEWS


def pairs(rows, view):
    buckets = defaultdict(dict)
    for r in rows:
        if r["view"] != view:
            continue
        k = r["family"], r["criterion"]
        require(r["switch"] not in buckets[k], "duplicate condition")
        buckets[k][r["switch"]] = r
    result = []
    for k in sorted(buckets):
        pair = buckets[k]
        require(set(pair) == {True, False}, "incomplete pair")
        s, t = pair[True], pair[False]
        require(
            s["gold"] == t["other"] and s["other"] == t["gold"] and s["source"] != t["source"],
            "inconsistent transition",
        )
        result.append((s, t))
    require(result and all(n == 2 for n in Counter(k[0] for k in buckets).values()), "policy twins missing")
    return result


def writer_audit(memory, cases):
    hist = Counter()
    by_cue = defaultdict(Counter)
    for h in memory["records"]:
        names = [t["name"] for t in h["scene"]["traits"]]
        for p, entry in enumerate(h["review"]):
            value = entry["extracted"]
            label = "abstain" if value is None else "correct" if value == names[p] else "wrong"
            hist[label] += 1
            by_cue[str(h["cue"])][label] += 1
    rows = [q.row for q in cases]
    pp = pairs(rows, "semantic")
    require(len(pp) == sum(hist.values()), "bad plan")
    return {
        "records": dict(hist),
        "by_cue": {k: dict(v) for k, v in by_cue.items()},
        "pairs": len(pp),
        "extracted_tool_both": sum(all(r["tool"] == r["gold"] for r in pair) for pair in pp),
        "verified_both": sum((s["gold"] != s["stale"] and t["gold"] == t["stale"]) for s, t in pp),
        "constant_pointer_both": sum(all(r["gold"] == r["stale"] for r in pair) for pair in pp),
    }


def choose(scores, n=3):
    require(len(scores) == n and all(map(isfinite, scores)), "invalid scores")
    return scores.index(max(scores))


def analyze(rows, view):
    pp = pairs(rows, view)
    given = [r for pair in pp for r in pair]
    methods = (*ARMS, "direct")

    def pred(a, r):
        if a == "direct":
            return r["mapping"][choose(r["logits"][a], 2)]
        return choose(r["logits"][a])

    def ok(a, r):
        return pred(a, r) == r["gold"]

    joint = {a: [all(ok(a, r) for r in pair) for pair in pp] for a in methods}

    def compare(a, b):
        aa = joint[a]
        bb = joint[b]
        diff = [int(v) - int(w) for v, w in zip(aa, bb, strict=True)]
        means = lambda v: [mean(v[i : i + 2]) for i in range(0, len(pp), 2)]
        return {
            "correct": sum(aa),
            "base": sum(bb),
            "n": len(pp),
            "fixed": diff.count(1),
            "broken": diff.count(-1),
            "ci": paired_diff(means(aa), means(bb)),
        }

    hit = {}
    for a in methods:
        hit[a] = {
            "both": sum(joint[a]),
            "pairs": len(pp),
            "switch_correct": sum(ok(a, s) for s, t in pp),
            "stay_correct": sum(ok(a, t) for s, t in pp),
            "stale_on_switch": sum(pred(a, s) == s["stale"] for s, t in pp),
            "false_switch": sum(pred(a, t) == t["other"] for s, t in pp),
            "different": sum(pred(a, s) != pred(a, t) for s, t in pp),
            "ties": sum(r["logits"][a].count(max(r["logits"][a])) > 1 for r in given),
            "tokens": sum(r["tokens"][a] for r in given),
            "both_twins": sum(x and y for x, y in zip(joint[a][::2], joint[a][1::2], strict=True)),
        }
    if len(pp) > 8:
        require(
            len({pred("criterion", r) for r in given}) > 1 and len({pred("oracle", r) for r in given}) > 1,
            "constant actor",
        )
    require(hit["detail"]["both_twins"] == 0 and hit["pointer"]["both_twins"] == 0, "blind twins differ")
    return {
        "arms": hit,
        "primary": compare("criterion", "detail"),
        "secondary": {
            "extracted_vs_incident": compare("writer", "incident"),
            "criterion_vs_opposite": compare("criterion", "opposite"),
        },
        "diagnostics": {
            a + "_vs_" + b: compare(a, b)
            for a, b in [
                ("criterion", "full"),
                ("criterion", "compact"),
                ("criterion", "pointer"),
                ("criterion", "writer"),
                ("conflict", "criterion"),
                ("direct", "compact"),
                ("oracle", "criterion"),
            ]
        },
    }


def summarize(rows):
    require(
        len(rows) in (32, 512) and all(set(r["logits"]) == set(r["tokens"]) == set(ARMS) | {"direct"} for r in rows),
        "incomplete inventory",
    )
    result = {v: analyze(rows, v) for v in VIEWS}
    for r in result.values():
        require(r["primary"]["n"] == len(rows) // 4, "missing conditions")
    return result
