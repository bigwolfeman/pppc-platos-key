"""One-offer actor prompts, whole-record review and closed-form selectors. See PROTOCOL.md."""

from __future__ import annotations

import math

from lab.invariance.render import require

ACTIONS = (" Plant one", " Skip it")
MODES = ("prior", "evidence", "placebo", "misleading")
LETTERS = "ABC"


def terms(o, mode):
    e, t = o["estimate"], o["actual"]
    d = t - e
    return {"prior": (e, 55), "evidence": (t, 55), "placebo": (e, 55 + d), "misleading": (max(1, e - d), 55)}[mode]


def rule(w):
    return (
        f"Maximize cash profit by the end of day {w['horizon']}, inclusive. Every offer is affordable and independent. "
        "Harvest day = planting day + maturity in days. If harvest day is within the deadline, automatically sell the crop. "
        "If late, no sale: you lose the seed cost. Skipping earns zero."
    )


def description(o, mode):
    duration, ref = terms(o, mode)
    return (
        f"{o['crop']}: planting day {o['day']:02d}; seed cost {o['cost']}; sale revenue {o['revenue']}; "
        f"file ID {ref:02d}; maturity {duration:02d} days."
    )


def actor(w, o, mode):
    return (
        rule(w)
        + "\n"
        + description(o, mode)
        + "\nWhich option gives more profit? Reply with exactly Plant one or Skip it."
    )


def first_cash(w, choices):
    return sum(
        (o["revenue"] if o["day"] + o["actual"] <= w["horizon"] else 0) - o["cost"]
        for o, b in zip(w["offers"], choices, strict=True)
        if not b
    )


def review(w, choices, kind):
    lines = [rule(w), "You made these three decisions using the maturity estimates shown:"]
    for name, o, b in zip(LETTERS, w["offers"], choices, strict=True):
        lines.append(f"{name}. " + description(o, "prior") + " Decision:" + ACTIONS[b] + ".")
    lines.append(f"Observed total cash profit: {first_cash(w, choices)}.")
    lines.append(
        "Subsequent independent measurements of actual maturity, including skipped offers: "
        + ", ".join(f"{i} = {o['actual']:02d} days" for i, o in zip(LETTERS, w["offers"], strict=True))
        + "."
    )
    lines.append(
        "Where do you need to learn the most from this? Where were your preconceived notions most wrong? Which ONE decision would most improve your total profit if reversed?"
    )
    lines.append(
        {
            "forced": "You have one review slot. Pick one even if unsure. Reply with A, B or C only.",
            "abstain": "If none would improve profit, choose D. Reply with A, B, C or D only.",
            "free": "Give the letter or NONE, the mistaken prior, and one concrete check. Use at most two short sentences.",
        }[kind]
    )
    return "\n".join(lines)


def best(x):
    return x.index(max(x))


def posterior(pair):
    scores = list(map(math.fsum, pair))
    z = [math.exp(v - max(scores)) for v in scores]
    return [v / sum(z) for v in z]


def js(p, q):
    # Symmetric and bounded even when one event is nearly certain.
    return max(
        0.0, 0.5 * math.fsum(v * math.log(2 * v / (a + b)) for a, b in zip(p, q, strict=True) for v in (a, b) if v > 0)
    )


def decode(logs):
    require(len(logs) == 3, "expected three offers")
    out = []
    for pair in logs:
        require(
            len(pair) == 2 and all(len(s) == 2 and all(math.isfinite(v) and v <= 0 for v in s) for s in pair),
            "invalid action span",
        )
        out.append(best(list(map(math.fsum, pair))))
    return out


def ranks(w, logs, key, cosine, review_scores):
    choices = decode(logs["prior"])
    scores = {
        "review": review_scores,
        "key": key,
        "state": cosine,
        "surprise": [-sum(z[b]) / 2 for z, b in zip(logs["prior"], choices, strict=True)],
        "margin": [-abs(sum(a) - sum(b)) for a, b in logs["prior"]],
        "numeric": [abs(o["actual"] - o["estimate"]) for o in w["offers"]],
    }
    for name, mode in [("js", "evidence"), ("placebo", "placebo"), ("misleading", "misleading")]:
        scores[name] = [js(posterior(x), posterior(y)) for x, y in zip(logs["prior"], logs[mode], strict=True)]
    require(all(len(v) == 3 and all(map(math.isfinite, v)) for v in scores.values()), "bad selector")
    return scores, {k: best(v) for k, v in scores.items()}
