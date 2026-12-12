"""Family-paired estimates and literal controls. See PROTOCOL.md."""

from __future__ import annotations

from collections import defaultdict
from itertools import permutations
from math import isfinite
from statistics import mean

from lab.invariance.render import require
from platokey.stats import paired_diff

from .world import ARMS


def pick(z):
    require(len(z) == 3 and all(map(isfinite, z)), "invalid scores")
    return z.index(max(z))


def paired(rows, a, b):
    fam = defaultdict(list)
    changes = []
    for r in rows:
        v = int(a(r)) - int(b(r))
        fam[r["family"]].append(v)
        changes.append(v)
    require(len({len(v) for v in fam.values()}) == 1, "nonrectangular comparison")
    scores = [mean(fam[k]) for k in sorted(fam)]
    return {"fixed": changes.count(1), "broken": changes.count(-1), "ci": paired_diff(scores, [0] * len(scores))}


def pred(r, a):
    return pick(r["logits"][a])


def correct(arm):
    return lambda r: pred(r, arm) == r["gold"]


def compare(rows, a, b):
    return paired(rows, correct(a), correct(b))


def count(rows, a):
    return {
        "correct": sum(map(correct(a), rows)),
        "n": len(rows),
        "opposite": sum(pred(r, a) == r["other"] for r in rows),
        "ties": sum(r["logits"][a].count(max(r["logits"][a])) > 1 for r in rows),
    }


def transfer(rows):
    require(all(set(r["logits"]) == set(r["tokens"]) == set(ARMS) for r in rows), "missing feedback")
    for a in ("answer", "none"):
        if len(rows) > 24:
            require(len({pred(r, a) for r in rows}) > 1, "constant baseline")
    out = {}
    for split, selection in [
        ("change", [r for r in rows if r["step"] != 0]),
        ("stay", [r for r in rows if r["step"] == 0]),
    ]:
        methods = {}
        twins = defaultdict(list)
        for r in selection:
            twins[r["family"], r["step"]].append(r)
        for x, y in twins.values():
            require(x["other"] == y["gold"] != x["gold"] == y["other"], "not twins")
            for k in ("none", "rejected", "irrelevant"):
                require(x["logits"][k] == y["logits"][k], "twin control differs")
        for a in ARMS:
            methods[a] = {
                **count(selection, a),
                "copied": sum(pred(r, a) == r["past"] for r in selection),
                "both": sum(all(map(correct(a), rs)) for rs in twins.values()),
                "twins": len(twins),
                "tokens": sum(r["tokens"][a] for r in selection),
                "vs_answer": compare(selection, a, "answer"),
            }
        out[split] = {
            "methods": methods,
            "why_vs_which": compare(selection, "why", "which"),
            "why_vs_padded": compare(selection, "why", "padded"),
            "why_vs_rule": compare(selection, "why", "rule"),
            "by_domain": {
                d: compare([r for r in selection if r["family"].split("/")[0] == d], "why", "answer")
                for d in sorted({r["family"].split("/")[0] for r in selection})
            },
        }
    out["primary"] = out["change"]["methods"]["why"]["vs_answer"]
    return out


def latent(rows):
    methods = ("neutral", "true", "false", "true_span", "false_span", "true_tail", "false_tail")
    require(all(set(r["logits"]) == set(methods) for r in rows), "missing latent data")
    result = {}
    for a in methods:
        result[a] = {**count(rows, a), "vs_neutral": compare(rows, a, "neutral")}
        if "_" in a:
            donor = a.split("_")[0]
            switched = [r for r in rows if pred(r, donor) != pred(r, "neutral")]
            result[a]["text_changes"] = len(switched)
            result[a]["replicated"] = sum(pred(r, a) == pred(r, donor) for r in switched)
            result[a]["matched_text"] = sum(pred(r, a) == pred(r, donor) for r in rows)
    return result


def boundary(rows):
    mixed = [r for r in rows if r["direction"] == "mixed"]
    rows = [r for r in rows if r["direction"] != "mixed"]
    main = [r for r in rows if r["side"] in ("high", "low")]
    ctrl = [r for r in rows if r["side"] not in ("high", "low")]
    if len(main) > 192:
        require(len({pick(r["logits"]) for r in main}) > 1, "constant boundary reader")

    def error(r):
        return pick(r["logits"]) != r["gold"]

    def high(r):
        return r["value"] > r["hi"]

    def tally(group):
        families = defaultdict(lambda: [[], []])
        by_side = [[], []]
        for r in group:
            j = int(high(r))
            families[r["family"]][j].append(error(r))
            by_side[j].append(error(r))
        keys = sorted(families)
        require(all(len(families[k][0]) == len(families[k][1]) > 0 for k in keys), "side imbalance")
        rates = [[mean(families[k][j]) for k in keys] for j in (0, 1)]
        return {
            "low_errors": sum(by_side[0]),
            "high_errors": sum(by_side[1]),
            "per_side": len(by_side[0]),
            "ci": paired_diff(rates[1], rates[0]),
        }, [x - y for x, y in zip(rates[1], rates[0], strict=True)]

    result = {"primary": tally(main)[0], "ties": sum(r["logits"].count(max(r["logits"])) > 1 for r in main)}
    result["mixed"] = tally(mixed)[0]
    result["mixed_original_order"] = tally([r for r in mixed if tuple(r["order"]) == (0, 1, 2)])[0]
    for k in ("form", "direction", "genre"):
        result[k] = {v: tally([r for r in main if r[k] == v])[0] for v in sorted({r[k] for r in main})}
    result["width"] = {
        k: tally([r for r in main if (r["lo"] == r["hi"]) == singleton])[0]
        for k, singleton in [("point", True), ("interval", False)]
    }
    result["order"] = {
        "".join(map(str, p)): tally([r for r in main if tuple(r["order"]) == p])[0] for p in permutations(range(3))
    }
    result["outer_position"] = {
        str(i): tally([r for r in main if r["order"][i] == (2 if high(r) else 0)])[0] for i in range(3)
    }
    result["chain_minus_and"] = paired_diff(
        *(tally([r for r in main if r["form"] == form])[1] for form in ("chain", "and"))
    )
    mirrors = defaultdict(list)
    for r in main:
        mirrors[(r["family"], r["side"], tuple(r["order"]), r["direction"], r["form"])].append(r)
    result["mirror_pairs"] = len(mirrors)
    result["mirror_same"] = sum(pick(a["logits"]) == pick(b["logits"]) for a, b in mirrors.values())
    result["mirror_both_correct"] = sum(not error(a) and not error(b) for a, b in mirrors.values())
    require(all(a["gold"] == b["gold"] and high(a) != high(b) for a, b in mirrors.values()), "broken reflection")
    result["controls"] = {
        k: {"n": len(items), "errors": sum(map(error, items))}
        for k, items in [
            ("endpoints", [r for r in ctrl if r["side"].startswith("at_")]),
            ("far_high", [r for r in ctrl if r["value"] == r["hi"] + 5]),
            ("far_low", [r for r in ctrl if r["value"] == r["lo"] - 5]),
        ]
    }
    return result
