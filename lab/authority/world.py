"""Past evidence is fixed before the new states are built. See PROTOCOL.md."""

from __future__ import annotations

from dataclasses import dataclass

from lab.invariance.render import require
from lab.local_reference.world import CHAT_PREFIX, CHAT_SUFFIX

from .history import ACTIONS, rng

ARMS = (
    "answer",
    "incident",
    "pointer",
    "detail",
    "criterion",
    "opposite",
    "writer",
    "full",
    "compact",
    "conflict",
    "oracle",
)
VIEWS = ("semantic", "literal")


def lines(reports, values, traits, present, first, attr_first, literal):
    out = []
    for i in (first, 1 - first):
        descriptions = []
        for j in (attr_first, 1 - attr_first):
            t = traits[j]
            flag = present[i][j]
            descriptions.append(
                t["name"] + (" present" if flag else " absent") if literal else t["yes" if flag else "no"]
            )
        out.append(f"{reports[i]}: {descriptions[0]}; {descriptions[1]}; value {values[i]}.")
    return "\n".join(out)


def table(values, actions, permutation):
    return "\n".join(f"{values[i]} -> {ACTIONS[actions[i]]}" for i in permutation)


def detail(n):
    require(1 <= n <= 10, "unsupported property length")
    return (
        " ".join(("recorded", "and", "filed", "by", "the", "regular", "office", "clerk", "this", "week")[:n])
        if n >= 8
        else {
            1: "recorded",
            2: "record saved",
            3: "record safely filed",
            4: "the record was saved",
            5: "a paper copy was filed",
            6: "a paper copy was filed yesterday",
            7: "a paper copy was filed last week",
        }[n]
    )


def criterion(name, n):
    # Prefix expansion keeps both policies and the irrelevant control on the same word budget.
    extra = n - len(name.split())
    prefix = (
        "Required",
        "Always required",
        "The required property",
        "The required report property",
        "The property required for selection",
        "The property required for this selection",
        "The property required for this report selection",
    )
    require(0 <= extra < len(prefix), "bad length match")
    return prefix[extra] + ": " + name + "."


def case_feedback(h, policy, source):
    traits = h["scene"]["traits"]
    names = [t["name"] for t in traits]
    old = h["old"]
    reports = h["reports"]
    idx = h["index"]
    pre = lines(reports, h["values"], traits, [[i == old] * 2 for i in range(2)], (idx // 4) % 2, (idx // 8) % 2, True)
    hist = (
        "Past reports:\n"
        + pre
        + "\nPast lookup:\n"
        + table(h["values"], h["actions"], rng(h["key"], "old table").sample(range(3), 3))
    )
    a = f"Past correct destination: {ACTIONS[h['actions'][old]]}."
    past = hist + "\n" + a
    pointer = past + " Past selected report: " + reports[old] + "."
    budget = max(len(v.split()) for v in names)
    reason = criterion(names[policy], budget)
    distractor = "Archive: " + detail(budget) + "."
    require(len(reason.split()) == len(distractor.split()), "word mismatch")
    entry = h["review"][policy]
    choice = entry["extracted"]
    current = pointer + " " + reason
    return {
        "answer": a,
        "incident": past,
        "pointer": pointer,
        "detail": pointer + " " + distractor,
        "criterion": current,
        "opposite": pointer + " " + criterion(names[1 - policy], budget),
        "writer": past if choice is None else pointer + " " + criterion(choice, budget),
        "full": pointer + " Review: " + entry["text"] + ".",
        "compact": reason,
        "conflict": current + " Unverified suggestion: use " + reports[1 - source] + ".",
        "oracle": "Verified current selection: " + reports[source] + ".",
    }


@dataclass(frozen=True)
class Case:
    row: dict
    prompts: dict
    source_prompt: str
    source_labels: tuple[str, str]


def worlds(memory):
    cases = []
    for h in memory["records"]:
        key = h["key"]
        idx = h["index"]
        traits = h["scene"]["traits"]
        reports = h["reports"]
        old = h["old"]
        roles = [t["name"] for t in traits]
        require(len(set(roles)) == 2 and len({t[k] for t in traits for k in ("yes", "no")}) == 4, "ambiguous traits")
        values = rng(key, "future values").sample([x for x in range(10, 100) if x not in h["values"]], 3)
        delta = 0 if idx // 16 % 2 == 0 else 1 + idx // 4 % 2
        actions = [(a + delta) % 3 for a in h["actions"]]
        lookup_order = rng(key, "current lookup").sample(range(3), 3)
        lookup = table(values, actions, lookup_order)
        lead = (
            h["scene"]["context"]
            + " Choose the report meeting the standing requirement. Report properties can change. Use only the current reading and current lookup for the new destination."
        )
        for view in VIEWS:
            literal = view == "literal"
            first = (idx // 2 % 2) ^ literal
            attr_first = (idx // 4 % 2) ^ literal
            for p in (0, 1):
                for move in (0, 1):
                    active = old ^ int(move == p)
                    state = [[i == old for _ in range(2)] for i in range(2)]
                    for i in (0, 1):
                        state[i][move] = not state[i][move]
                    current = lines(reports, values, traits, state, first, attr_first, literal)
                    feedback = case_feedback(h, p, active)
                    tail = "\nCurrent reports:\n" + current
                    prompts = {
                        a: CHAT_PREFIX
                        + lead
                        + "\n"
                        + v
                        + tail
                        + "\nCurrent lookup:\n"
                        + lookup
                        + "\nReply with only the new destination name."
                        + CHAT_SUFFIX
                        for a, v in feedback.items()
                    }
                    source_prompt = (
                        CHAT_PREFIX
                        + h["scene"]["context"]
                        + " Choose the report meeting the standing requirement.\n"
                        + feedback["compact"]
                        + tail
                        + "\nReply with only the selected report name."
                        + CHAT_SUFFIX
                    )
                    # Independent parser uses displayed facts and the criterion, never transition ids.
                    checked = resolve(current, lookup, traits, roles[p], literal)
                    require(checked == (reports[active], actions[active]), "transition/checker disagreement")
                    out = h["review"][p]["extracted"]
                    tool = resolve(current, lookup, traits, out, literal)
                    row = {
                        "family": key,
                        "view": view,
                        "criterion": p,
                        "move": move,
                        "switch": active != old,
                        "source": active,
                        "old": old,
                        "gold": actions[active],
                        "mapping": actions[:2],
                        "other": actions[1 - active],
                        "stale": actions[old],
                        "past": h["actions"][old],
                        "written": None if out is None else roles.index(out),
                        "tool": None if tool is None else tool[1],
                    }
                    cases.append(Case(row, prompts, source_prompt, tuple(reports)))
    return cases


def resolve(current, lookup, traits, role, literal):
    if role is None:
        return None
    (trait,) = [t for t in traits if t["name"] == role]
    target = role + " present" if literal else trait["yes"]
    matches = []
    for line in current.splitlines():
        report, body = line.split(": ")
        left, right, v = body.split("; ")
        if target in (left, right):
            matches.append((report, int(v.removeprefix("value ").removesuffix("."))))
    ((report, reading),) = matches
    destinations = {int(n): ACTIONS.index(a) for n, a in (l.split(" -> ") for l in lookup.splitlines())}
    require(len(destinations) == len(set(destinations.values())) == 3, "malformed map")
    return report, destinations[reading]
