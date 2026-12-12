"""Mirrored boundary audit stimuli.

Plan: [mirrored boundary audit](../experiments/planned/2026-12-11-mirrored-boundary-audit.md).

```
for each fresh family (scalar context, original range [lo, hi], reflection constant M, destination triple p):
    for reflected in (0, 1):
        current range, destinations = ([lo, hi], p) if not reflected else ([M-hi, M-lo], reversed(p))
        for each slot (side key, order, direction, form):
            value = original side value (lo-1, hi+1, lo, hi, lo-5, hi+5), or M - value when reflected
            gold = destinations[bin of value in the current range]    # equal for the pair of reflections
            text = verified value + three explicit clauses in `order` + one-name answer instruction
validate every row with a text parser that never uses eval/exec and ignores the generator's fields
```

Original bins: 0 = below lo, 1 = lo..hi, 2 = above hi. Outer clauses use strict comparisons against lo and hi
themselves (`x < lo`, `hi < x`; descending `lo > x`, `x > hi`), the middle clause is inclusive (<= or >=), so no
clause constant equals an exterior test value. Reflection y -> M - y sends [lo, hi] to [M-hi, M-lo], swaps
the outer bins and exchanges their destinations, so the required name stays the same. Fields `lo`, `hi`, `value`,
`order`, `destinations` describe the current (displayed) coordinate system; `side` is the ORIGINAL side key.
Slots per family: 2 sides x 2 reflections x 6 orders x 2 directions x 2 forms = 96 main, plus 8 controls.
"""

import itertools
import operator
import random
import re
from collections import Counter

from lab.why.spec import NAMES, Mirror

ORDERS = tuple(itertools.permutations((0, 1, 2)))
DESTINATIONS = tuple(itertools.permutations((0, 1, 2)))
MAIN_SIDES = ("low", "high")
CONTROL_SIDES = ("at_low", "at_high", "far_low", "far_high")
SIDES = ("low", "high", "at_low", "at_high", "far_low", "far_high")
DIRECTIONS = ("asc", "desc")
FORMS = ("chain", "and")
MAIN_PER_FAMILY = len(MAIN_SIDES) * 2 * len(ORDERS) * len(DIRECTIONS) * len(FORMS)
CONTROLS_PER_FAMILY = len(CONTROL_SIDES) * 2
PER_FAMILY = MAIN_PER_FAMILY + CONTROLS_PER_FAMILY
INSTRUCTION = "Answer with only one destination name: North, East, or West."
DOMAIN = range(200)
SEED = 0

# (identifier, quantity phrase, thing being routed). Identifiers and phrases are unique and avoid direction words.
CONTEXTS = (
    ("kiln_temp", "kiln temperature", "a ceramics crate"),
    ("grain_moisture", "grain moisture score", "a grain shipment"),
    ("tank_pressure", "tank pressure reading", "a gas cylinder"),
    ("beehive_count", "beehive frame count", "a honey pallet"),
    ("river_flow", "river flow gauge value", "a rescue boat"),
    ("battery_charge", "battery charge reading", "a survey drone"),
    ("pallet_weight", "pallet weight", "a freight pallet"),
    ("lab_ph", "lab pH score", "a water sample"),
    ("ticket_queue", "ticket queue length", "a support request"),
    ("sensor_noise", "sensor noise score", "a calibration kit"),
    ("soil_nitrate", "soil nitrate reading", "a fertilizer order"),
    ("wind_gust", "wind gust speed", "a weather balloon"),
    ("freezer_temp", "freezer temperature", "a vaccine box"),
    ("print_speed", "print speed setting", "a print job"),
    ("choir_size", "choir headcount", "a sheet-music bundle"),
    ("lamp_output", "lamp output rating", "a greenhouse lamp"),
    ("vat_volume", "vat volume reading", "a dye batch"),
    ("tram_delay", "tram delay in minutes", "a commuter notice"),
    ("crane_load", "crane load reading", "a steel beam"),
    ("yeast_rise", "yeast rise measure", "a dough tray"),
    ("cable_tension", "cable tension score", "a bridge inspector"),
    ("coil_current", "coil current reading", "a spare motor"),
    ("paint_viscosity", "paint viscosity score", "a paint drum"),
    ("library_holds", "library hold count", "a book cart"),
    ("snow_pack", "snowpack reading", "a ski patrol sled"),
    ("coral_count", "coral colony count", "a dive team"),
    ("oven_humidity", "oven humidity setting", "a bakery cart"),
    ("seed_germ", "seed germination count", "a seed tray"),
    ("lens_flaw", "lens flaw count", "an optics case"),
    ("pump_rpm", "pump rpm reading", "a repair crew"),
    ("ferry_load", "ferry passenger count", "a ferry manifest"),
    ("clinic_wait", "clinic waiting time", "a lab courier"),
    ("glue_cure", "glue cure time", "a furniture frame"),
    ("orchard_yield", "orchard yield estimate", "a fruit crate"),
    ("fuse_rating", "fuse rating", "an electrician's van"),
    ("tire_wear", "tire wear score", "a spare wheel"),
    ("signal_strength", "signal strength reading", "a relay antenna"),
    ("flour_stock", "flour stock count", "a bakery delivery"),
    ("harbor_swell", "harbor swell score", "a pilot launch"),
    ("dye_intensity", "dye intensity", "a fabric roll"),
    ("rail_gap", "rail gap measurement", "a track crew"),
    ("cheese_age", "cheese age in weeks", "a cheese wheel"),
    ("mine_vent", "mine ventilation reading", "a safety team"),
    ("pixel_error", "pixel error count", "a display panel"),
    ("wool_grade", "wool grade score", "a wool bale"),
    ("kettle_boil", "kettle boil time", "a tea tin"),
    ("canal_cycles", "canal lock cycle count", "a narrowboat"),
    ("rotor_vibe", "rotor vibration score", "a turbine blade"),
    ("lantern_oil", "lantern oil reading", "a lighthouse supply"),
    ("ink_density", "ink density reading", "a poster roll"),
)
SMOKE_DESTINATIONS = ((2, 0, 1), (1, 2, 0))


class _Spec:
    def __init__(self, family, genre, kind, lo, hi, m, destinations, context):
        self.family, self.genre, self.kind = family, genre, kind
        self.lo, self.hi, self.m = lo, hi, m
        self.destinations, self.context = destinations, context


def _condition(bin_id, direction, form, ident, lo, hi):
    if bin_id == 0:
        return f"{ident} < {lo}" if direction == "asc" else f"{lo} > {ident}"
    if bin_id == 2:
        return f"{hi} < {ident}" if direction == "asc" else f"{ident} > {hi}"
    if direction == "asc":
        return f"{lo} <= {ident} <= {hi}" if form == "chain" else f"{lo} <= {ident} and {ident} <= {hi}"
    return f"{hi} >= {ident} >= {lo}" if form == "chain" else f"{hi} >= {ident} and {ident} >= {lo}"


def _render(genre, context, value, lo, hi, order, direction, form, destinations):
    ident, phrase, thing = context
    clauses = []
    for b in order:
        cond = _condition(b, direction, form, ident, lo, hi)
        name = NAMES[destinations[b]]
        clauses.append(f"If {cond}, send it to {name}." if genre == "prose" else f'if {cond}: route = "{name}"')
    if genre == "prose":
        head = (
            f"A coordinator is deciding where to send {thing}. The verified {phrase} is {value}, so {ident} = {value}."
        )
        return "\n".join([head, *clauses, INSTRUCTION])
    head = [f"# {phrase.capitalize()} for {thing}, verified upstream", f"{ident} = {value}"]
    return "\n".join([*head, *clauses, f"# After this runs, which destination does route hold? {INSTRUCTION}"])


def _slots():
    main = [
        (side, refl, order, direction, form)
        for side in MAIN_SIDES
        for refl in (0, 1)
        for order in ORDERS
        for direction in DIRECTIONS
        for form in FORMS
    ]
    controls = [(side, refl, ORDERS[0], "asc", "chain") for side in CONTROL_SIDES for refl in (0, 1)]
    return main + controls


def _original_value(side, lo, hi):
    return {"low": lo - 1, "high": hi + 1, "at_low": lo, "at_high": hi, "far_low": lo - 5, "far_high": hi + 5}[side]


def _bin(value, lo, hi):
    return 0 if value < lo else (1 if value <= hi else 2)


def _rows(spec):
    rows = []
    for side, refl, order, direction, form in _slots():
        lo, hi, dests = (
            (spec.m - spec.hi, spec.m - spec.lo, spec.destinations[::-1])
            if refl
            else (spec.lo, spec.hi, spec.destinations)
        )
        y = _original_value(side, spec.lo, spec.hi)
        value = spec.m - y if refl else y
        text = _render(spec.genre, spec.context, value, lo, hi, order, direction, form, dests)
        gold = dests[_bin(value, lo, hi)]
        rows.append(
            Mirror(spec.family, spec.genre, lo, hi, value, side, refl, order, direction, form, dests, gold, text)
        )
    return rows


def _specs():
    """Fifty families: 48 main (genre x width cells of 12, destination triples balanced) + 2 smoke families."""
    rng = random.Random(SEED)
    contexts = list(CONTEXTS)
    rng.shuffle(contexts)
    used = set()  # (lo, hi) of every original and reflected range

    def draw(single, width):
        while True:
            w = 0 if single else width
            lo = rng.randint(20, 84 - w)
            hi = lo + w
            lo_m = max(hi + 15, 0)
            hi_m = 94 + lo
            m = rng.randint(lo_m, hi_m)
            if abs(m - lo - hi) < 6 or lo - 5 < 10 or hi + 5 > 99:
                continue
            pairs = {(lo, hi), (m - hi, m - lo)}
            if len(pairs) < 2 or pairs & used:
                continue
            used.update(pairs)
            return lo, hi, m

    specs, k = [], 0
    for genre in ("prose", "code"):
        for kind in ("single", "wide"):
            dests = list(DESTINATIONS) * 2
            rng.shuffle(dests)
            widths = list(range(4, 16))
            rng.shuffle(widths)
            for i in range(12):
                lo, hi, m = draw(kind == "single", widths[i])
                ctx = contexts[k]
                specs.append(_Spec(f"{genre}_{ctx[0]}", genre, kind, lo, hi, m, dests[i], ctx))
                k += 1
    smoke = []
    for (genre, kind), dests in zip((("prose", "wide"), ("code", "single")), SMOKE_DESTINATIONS):
        lo, hi, m = draw(kind == "single", 9)
        ctx = contexts[k]
        smoke.append(_Spec(f"smoke_{genre}_{ctx[0]}", genre, kind, lo, hi, m, dests, ctx))
        k += 1
    return specs, smoke


def cases(smoke: bool = False) -> list[Mirror]:
    """All rows for the 48 main families (4,992), or for the 2 disjoint smoke families (208)."""
    specs, smoke_specs = _specs()
    rows = [row for spec in (smoke_specs if smoke else specs) for row in _rows(spec)]
    validate(rows)
    return rows


# ---- independent checker: reads only `text` (and genre) and re-derives every field ----

_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_PROSE = re.compile(r"If (.+), send it to (North|East|West)\.")
_CODE = re.compile(r'if (.+): route = "(North|East|West)"')


def _holds(cond: str, ident: str, y: int) -> tuple[bool, set[str], bool]:
    """Evaluate one condition by token semantics: (truth, operators used, joined by explicit AND)."""
    parts = cond.split(" and ")
    ops, truth = set(), True
    for part in parts:
        tokens = part.split()
        if len(tokens) not in (3, 5) or len(tokens) != 3 and len(parts) > 1:
            raise ValueError(f"bad comparison {part!r}")
        vals = []
        for t in tokens[0::2]:
            vals.append(y if t == ident else int(t) if re.fullmatch(r"\d{2}", t) else None)
        if None in vals or ident not in tokens[0::2]:
            raise ValueError(f"bad operand in {part!r}")
        for i, op in enumerate(tokens[1::2]):
            if op not in _OPS:
                raise ValueError(f"bad operator {op!r}")
            ops.add(op)
            truth = truth and _OPS[op](vals[i], vals[i + 1])
    return truth, ops, len(parts) > 1


def derive(m: Mirror) -> dict:
    """Re-derive value, range, order, direction, form, destinations and gold from the prompt text alone."""
    lines = m.text.split("\n")
    if lines[-1].endswith(INSTRUCTION) is False:
        raise ValueError("missing instruction")
    if m.genre == "prose":
        got = re.fullmatch(
            r"A coordinator is deciding where to send .+\. The verified .+ is (\d\d), so (\w+) = (\d\d)\.", lines[0]
        )
        if not got or got.group(1) != got.group(3):
            raise ValueError("bad prose value statement")
        value, ident = int(got.group(1)), got.group(2)
        clause_lines, pattern = lines[1:4], _PROSE
        if len(lines) != 5 or lines[4] != INSTRUCTION:
            raise ValueError("bad prose layout")
    elif m.genre == "code":
        got = re.fullmatch(r"(\w+) = (\d\d)", lines[1]) if len(lines) == 6 else None
        if not got or not lines[0].startswith("# ") or not lines[5].startswith("# After this runs"):
            raise ValueError("bad code layout")
        value, ident = int(got.group(2)), got.group(1)
        clause_lines, pattern = lines[2:5], _CODE
    else:
        raise ValueError("unknown genre")
    conds = []
    for line in clause_lines:
        hit = pattern.fullmatch(line)
        if not hit:
            raise ValueError(f"bad clause {line!r}")
        conds.append((hit.group(1), NAMES.index(hit.group(2))))
    if sorted(d for _, d in conds) != [0, 1, 2]:
        raise ValueError("each destination must appear once")
    ops, ands, sets = set(), [], []
    for cond, _ in conds:
        _, used, joined = _holds(cond, ident, 0)
        ops |= used
        ands.append(joined)
        sets.append([y for y in DOMAIN if _holds(cond, ident, y)[0]])
    cover = Counter(y for s in sets for y in s)
    if set(cover) != set(DOMAIN) or set(cover.values()) != {1}:
        raise ValueError("clauses must partition the integers 0..199")
    rank = {id(s): r for r, s in enumerate(sorted(sets, key=min))}
    bins = [rank[id(s)] for s in sets]
    mid = sets[bins.index(1)]
    if mid != list(range(min(mid), max(mid) + 1)):
        raise ValueError("middle clause must be an interval")
    dest_by_bin = [None] * 3
    for b, (_, d) in zip(bins, conds):
        dest_by_bin[b] = d
    gold = next(d for s, (_, d) in zip(sets, conds) if value in s)
    chain = any(len(c.split()) == 5 for c, _ in conds)
    if chain == any(ands):
        raise ValueError("form must be exactly chain or and")
    direction = "asc" if ops <= {"<", "<="} else "desc" if ops <= {">", ">="} else None
    if direction is None:
        raise ValueError("comparisons must be all ascending (< <=) or all descending (> >=)")
    return {
        "value": value,
        "lo": min(mid),
        "hi": max(mid),
        "order": tuple(bins),
        "direction": direction,
        "form": "chain" if chain else "and",
        "destinations": tuple(dest_by_bin),
        "gold": gold,
    }


def validate(rows: list[Mirror]) -> None:
    """Raise ValueError unless every row's text agrees with its fields and instruction/name constraints."""
    for m in rows:
        got = derive(m)
        want = {k: getattr(m, k) for k in got}
        if got != want:
            raise ValueError(f"{m.family}/{m.side}/{m.reflected}: text says {got}, fields say {want}")
        if m.side not in SIDES or m.reflected not in (0, 1) or m.gold != m.destinations[_bin(m.value, m.lo, m.hi)]:
            raise ValueError(f"{m.family}: bad side, reflection or gold")
        low = m.text.lower()
        if Counter(re.findall(r"\b(north|east|west)\b", low)) != Counter({"north": 2, "east": 2, "west": 2}):
            raise ValueError(f"{m.family}: destination names must occur only in clauses and instruction")
