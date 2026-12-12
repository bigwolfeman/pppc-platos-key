"""Synthetic DEVELOPMENT-ONLY fixtures: one toy 'Workshop' stream for engineering tests.

Not data, not independent of anything, no provenance. Never score or report a result from these.
Gold answers come from in-memory toy operations below; nothing here executes generated code.
"""

import random
from fractions import Fraction

from .types import Decision, Rule, Stream

PROJECT = "Workshop"
_T0 = 1_760_000_000  # first rule; everything else is later
_DAY, _HOUR = 86_400, 3_600

# Toy operations. An item is (group, data); each family maps action index -> operation.


def _div(v):  # tenths -> (whole, tenths remainder)
    return divmod(v, 10)


def _half_even(v):
    q, r = _div(v)
    return q + (r > 5 or (r == 5 and q % 2 == 1))


def _half_up(v):
    q, r = _div(v)
    return q + (r >= 5)


def _floor(v):
    return _div(v)[0]


def _round_all(fn):
    return lambda xs: tuple(fn(v) for v in xs)


def _count(lo_in, hi_in):
    def run(item):
        lo, hi, xs = item
        return sum((lo < x or (lo_in and x == lo)) and (x < hi or (hi_in and x == hi)) for x in xs)

    return run


def _mean(xs):
    return Fraction(sum(xs), len(xs))


def _observed_mean(xs):
    return _mean([x for x in xs if x is not None])


def _held_mean(xs):
    out, last = [], None
    for x in xs:
        last = last if x is None else x
        out.append(last)
    return _mean(out)


def _zero_mean(xs):
    return _mean([0 if x is None else x for x in xs])


# family -> (ordinary action, exception action, decoy action) texts and operations, in that order.
_FAMILIES = {
    "mm-rounding": (
        (
            "Round each tenth-of-a-millimetre value to the nearest whole millimetre, ties to the even millimetre",
            "Round each value down to the whole millimetre below it",
            "Round each value to the nearest whole millimetre, ties upward",
        ),
        (_round_all(_half_even), _round_all(_floor), _round_all(_half_up)),
    ),
    "window-edges": (
        (
            "Count entries at or after the start and strictly before the end",
            "Count entries from the start through the end, both edges included",
            "Count entries strictly after the start and up to the end",
        ),
        (_count(True, False), _count(True, True), _count(False, True)),
    ),
    "blank-readings": (
        (
            "Average only the entries that were recorded",
            "Carry each blank forward from the entry before it, then average everything",
            "Score every blank as zero, then average everything",
        ),
        (_observed_mean, _held_mean, _zero_mean),
    ),
}

# Hand-written, terse, and deliberately not copies of any request. Tuple: note, evidence.
_RULES = {
    "mm-rounding": (
        "Cut sheet lengths: nearest mm, ties to even mm. Stated maximum or do-not-exceed limits: round down.",
        (
            "Spring 2025 bench log. A cabinet maker rounded 24.5 and 31.5 on a cut sheet half upward and the rails ran "
            "long in aggregate; the shop lead corrected the sheet to ties-to-even and the re-cut run assembled. "
            "Exception: for the hinge cup bore limit of 35.5 the same habit would have produced a 36 mm limit and a "
            "loose cup, so the lead truncated it to 35 and the test fit passed."
        ),
    ),
    "window-edges": (
        "Stage counts: start inclusive, end exclusive. Cure holds and lockouts: both edges count.",
        (
            "Summer 2025 kiln and glue-up log. A ramp-stage tally counted the entry at minute 90 in two adjacent "
            "stages; the log owner switched to start-inclusive end-exclusive and the stage totals matched the "
            "run sheet. Exception: a clamp lockout from minute 20 to 80 was run with that half-open count, the "
            "minute 80 release was missed and a panel was unclamped early; closed edges fixed the check."
        ),
    ),
    "blank-readings": (
        "Logged measurements: average recorded values only. Dial or setpoint logs: a blank means unchanged.",
        (
            "Autumn 2025 shop sheets. A bin-weight average counted blank days as zero and understated the weekly "
            "mean; the clerk dropped blanks and the figure matched the scale totals. Exception: the planer feed dial "
            "sheet leaves a blank when the operator keeps the setting, so dropping blanks overweighted changes; "
            "carrying the previous setting forward reproduced the machine counter."
        ),
    ),
}


# Item generators: (rng) -> (data, request text). Gold is computed by checker, never stored in text.
def _rounding(rng, exception):
    for _ in range(100):
        xs = [rng.randrange(40, 600) * 10 + 5, rng.randrange(40, 600) * 10 + 5, rng.randrange(40, 6000)]
        if len({x // 10 % 2 for x in xs[:2]}) == 2 and xs[2] % 10 != 5:
            break
    xs = tuple(xs)
    text = ", ".join(f"{x / 10:.1f}" for x in xs)
    nouns = (
        (
            ("hinge cups", "maximum bore diameters allowed"),
            ("drawer slots", "upper slot-width limits"),
            ("dowel holes", "do-not-exceed drill sizes"),
            ("pocket screws", "largest permitted pilot widths"),
            ("shelf pins", "maximum socket diameters"),
            ("cam locks", "ceiling diameters for the jig"),
        )
        if exception
        else (
            ("cabinet rails", "cut lengths"),
            ("shelf boards", "board lengths"),
            ("frame stiles", "stile lengths"),
            ("drawer fronts", "front widths"),
            ("toe kicks", "kick lengths"),
            ("face frames", "frame member lengths"),
        )
    )
    thing, what = rng.choice(nouns)
    form = rng.choice(
        (
            "Put the {what} for the {thing} (mm, one decimal: {text}) on the sheet as whole millimetres.",
            "Whole-mm entries are needed for the {thing}; the {what} read {text} mm.",
            "For the {thing} job, convert these {what} to whole mm: {text}.",
        )
    )
    return xs, form.format(what=what, thing=thing, text=text)


def _windows(rng, exception):
    for _ in range(100):
        lo = rng.randrange(10, 60, 5)
        hi = lo + rng.randrange(30, 90, 5)
        inner = [rng.randrange(lo + 1, hi) for _ in range(rng.randrange(2, 6))]
        edges = [lo] * rng.choice((1, 2)) + [hi] * rng.choice((1, 2))
        xs = inner + edges
        if edges.count(lo) != edges.count(hi):
            break
    rng.shuffle(xs)
    log = ", ".join(map(str, xs))
    thing = rng.choice(
        ("clamp lockout", "cure hold", "vent lockout", "glaze soak hold", "press dwell hold")
        if exception
        else ("ramp stage", "drying stage", "preheat stage", "cool-down stage", "sanding stage")
    )
    form = rng.choice(
        (
            "Entries at minutes [{log}] were logged for the {thing} running from minute {lo} to minute {hi}. How many apply?",
            "How many of these minute stamps ({log}) belong to the {thing} between {lo} and {hi}?",
            "The {thing} was minute {lo} through {hi} by the schedule; tally the stamps {log} for it.",
        )
    )
    return (lo, hi, tuple(xs)), form.format(log=log, thing=thing, lo=lo, hi=hi)


def _blanks(rng, exception):
    for _ in range(100):
        n = rng.randrange(5, 9)
        xs = [rng.randrange(20, 90)] + [None if rng.random() < 0.4 else rng.randrange(20, 90) for _ in range(n - 1)]
        if 2 <= xs.count(None) <= n - 3:
            break
    shown = ", ".join("-" if x is None else str(x) for x in xs)
    thing = rng.choice(
        ("planer feed dial", "router speed dial", "bandsaw tension setting", "lathe rpm dial", "sander grit setting")
        if exception
        else ("offcut bin weight in kg", "daily glue use in grams", "shavings sacks emptied", "sandpaper sheets used")
    )
    form = rng.choice(
        (
            "The {thing} sheet for this period reads: {shown}. Give the period average.",
            "Average the {thing} entries ({shown}); a dash is an empty cell.",
            "Report the mean of the {thing} log: {shown}.",
        )
    )
    return tuple(xs), form.format(thing=thing, shown=shown)


_GENERATORS = {"mm-rounding": _rounding, "window-edges": _windows, "blank-readings": _blanks}


def _gold(family, group, data):
    """Index of the unique action (in canonical order) whose toy-operation result matches the policy."""
    ops = _FAMILIES[family][1]
    want = ops[1 if group == "exception" else 0](data)
    passing = [i for i, op in enumerate(ops) if op(data) == want]
    if passing != [1 if group == "exception" else 0]:
        raise ValueError(f"checker is ambiguous for {family} {group} {data}")
    return passing[0]


def _items(family, seed):
    """Eight distinct work items: 4 ordinary practice, 2 exception practice, ordinary audit, exception audit."""
    rng = random.Random(f"workshop-items-{family}-{seed}")
    plan = ["ordinary"] * 4 + ["exception"] * 2 + ["ordinary", "exception"]
    out, seen = [], set()
    for group in plan:
        for _ in range(200):
            data, request = _GENERATORS[family](rng, group == "exception")
            if request not in seen and (family, data) not in seen:
                try:
                    _gold(family, group, data)
                except ValueError:
                    continue
                seen.update((request, (family, data)))
                out.append((group, data, request))
                break
        else:
            raise RuntimeError("could not generate item")
    return out


def fixtures(seed: int = 0) -> tuple[Stream, ...]:
    """Return one deterministic synthetic stream. Same seed, same bytes."""
    names = tuple(_FAMILIES)
    rules = tuple(Rule(PROJECT, f, _T0 + (i + 1) * _DAY, _RULES[f][0], _RULES[f][1]) for i, f in enumerate(names))
    items = {f: _items(f, seed) for f in names}
    order = [(f, k) for k in range(6) for f in names] + [(f, k) for k in (6, 7) for f in names]
    decisions, clock = [], _T0 + 10 * _DAY
    for n, (f, k) in enumerate(order):
        group, data, request = items[f][k]
        if k == 6 and not any(d.phase == "audit" for d in decisions):
            clock = max(d.available for d in decisions) + _HOUR  # audit waits for every practice outcome
        key = f"ws-{seed}-{n:02d}"
        texts = list(_FAMILIES[f][0])  # canonical order: ordinary, exception, decoy
        perm = list(range(3))
        random.Random(f"workshop-actions-{key}").shuffle(perm)  # perm[j] = canonical index shown at slot j
        actions = tuple(texts[p] for p in perm)
        gold = perm.index(_gold(f, group, data))
        decided = clock + n * 2 * _HOUR
        decisions.append(
            Decision(
                key,
                PROJECT,
                f,
                group,
                "practice" if k < 6 else "audit",
                decided,
                decided + _HOUR // 2,
                request,
                actions,
                gold,
            )
        )
    return (Stream(PROJECT, rules, tuple(decisions)),)
