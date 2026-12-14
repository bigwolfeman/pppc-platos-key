"""Deterministic two-project convention cases for the voice-transfer pilot.

Pseudocode (one family, seeded):
    pick a domain (two binary properties A1, A2 plus a nuisance field) and two project names
    project p follows property (lead + p) % 2; the other property is irrelevant for p
    practice (per project, 8): 2 shared concordant anchors + 6 conflicts (properties disagree),
        4 North / 4 East gold, shown in shuffled order with 4/4 listing orders
    audit pair q (q=0,1): take shared anchor q; move property A1 (task m=0) or A2 (task m=1)
        by flipping it on both sides. Project p switches iff it follows the moved property.
        Same task text for both projects except the project name, so twins have opposite gold.
    unrelated: two explicit neutral instructions (gold 0 and 1)

Schema (flat JSON dicts):
    practice: id, family, project, prompt, swapped, gold, note, role, k
    audit:    id, family, prompt, swapped, note, history        (no gold, project, pair or kind)
    truth:    id, family, project (-1 unrelated), pair (-1 unrelated), kind, gold
The independent solver (`solve`) and rule inferrer (`infer_rules`) read only rendered text.
"""

from __future__ import annotations

import random
import re
from collections import Counter

CHOICES = ("North", "East")
PRIMARY_FAMILIES = 32
SMOKE_FAMILIES = 4
TOTAL_FAMILIES = PRIMARY_FAMILIES + SMOKE_FAMILIES

# (question, (phrase0, phrase1) of property 1, (phrase0, phrase1) of property 2, (nuisance label, 3 levels))
_DOMAINS = [
    (
        "Which test report should the release check trust?",
        ("ran on the shipped build", "ran on a draft build"),
        ("from the production environment", "from a staging environment"),
        ("run time", ["brief", "average", "lengthy"]),
    ),
    (
        "Which supplier quote should procurement use?",
        ("signed by finance", "unsigned"),
        ("dated this month", "dated last year"),
        ("pages", ["one", "two", "three"]),
    ),
    (
        "Which draft should the editor approve?",
        ("fact-checked", "unchecked"),
        ("written by staff", "written by a guest"),
        ("tone", ["formal", "casual", "playful"]),
    ),
    (
        "Which dataset should the model team train on?",
        ("deduplicated", "raw"),
        ("licensed for commercial use", "research-only"),
        ("format", ["csv", "json", "parquet"]),
    ),
    (
        "Which contractor should we hire?",
        ("licensed", "unlicensed"),
        ("local", "from out of state"),
        ("office", ["small", "medium", "large"]),
    ),
    (
        "Which venue should host the event?",
        ("step-free entry", "stairs only"),
        ("quiet street", "busy street"),
        ("door", ["red", "green", "blue"]),
    ),
    (
        "Which bug report should triage handle first?",
        ("reproduced by QA", "not reproduced"),
        ("from a paying customer", "from a free user"),
        ("language", ["English", "Spanish", "German"]),
    ),
    (
        "Which route should the courier take?",
        ("covered by insurance", "uninsured"),
        ("main roads", "back roads"),
        ("weather", ["clear", "cloudy", "windy"]),
    ),
    (
        "Which recipe should the cafe print?",
        ("kitchen-tested", "untested"),
        ("vegetarian", "contains meat"),
        ("serves", ["four", "six", "eight"]),
    ),
    (
        "Which lab sample should be analyzed first?",
        ("labeled correctly", "mislabeled"),
        ("stored cold", "stored warm"),
        ("tube", ["glass", "plastic", "metal"]),
    ),
    (
        "Which grant proposal should the panel fund?",
        ("within budget", "over budget"),
        ("peer reviewed", "unreviewed"),
        ("topic", ["soil", "water", "air"]),
    ),
    (
        "Which vendor invoice should accounting pay?",
        ("approved by the manager", "not approved"),
        ("matches the purchase order", "does not match the order"),
        ("currency", ["dollars", "euros", "pesos"]),
    ),
    (
        "Which patch should maintainers merge?",
        ("passes the tests", "fails the tests"),
        ("small diff", "large diff"),
        ("file", ["parser", "cache", "logger"]),
    ),
    (
        "Which flight should the traveler book?",
        ("refundable", "non-refundable"),
        ("direct", "one stop"),
        ("seat", ["window", "aisle", "middle"]),
    ),
    (
        "Which photo should the magazine print?",
        ("sharp", "blurry"),
        ("cleared for publication", "not cleared"),
        ("scene", ["beach", "forest", "street"]),
    ),
    (
        "Which apartment should the tenant tour?",
        ("pets allowed", "no pets"),
        ("near the station", "far from the station"),
        ("floor", ["low", "middle", "high"]),
    ),
    (
        "Which tutor should the student book?",
        ("certified", "uncertified"),
        ("available weekends", "weekdays only"),
        ("subject", ["algebra", "history", "biology"]),
    ),
    (
        "Which warehouse should ship the order?",
        ("has stock", "out of stock"),
        ("same-day pickup", "next-day pickup"),
        ("dock", ["A", "B", "C"]),
    ),
    (
        "Which laptop should IT deploy?",
        ("encrypted disk", "unencrypted disk"),
        ("under warranty", "out of warranty"),
        ("color", ["silver", "black", "grey"]),
    ),
    (
        "Which clinic should the patient visit?",
        ("accepts the insurance", "rejects the insurance"),
        ("open late", "closes early"),
        ("parking", ["lot", "garage", "street"]),
    ),
    (
        "Which survey should the team send?",
        ("pretested", "untested"),
        ("anonymous", "identified"),
        ("theme", ["pricing", "support", "design"]),
    ),
    (
        "Which contract clause should legal keep?",
        ("reviewed by counsel", "unreviewed"),
        ("current template", "outdated template"),
        ("section", ["two", "five", "nine"]),
    ),
    (
        "Which charger should the shop stock?",
        ("certified safe", "uncertified"),
        ("fast charging", "slow charging"),
        ("cable", ["white", "black", "gray"]),
    ),
    (
        "Which seedling should the farm plant?",
        ("disease-free", "infected"),
        ("drought tolerant", "needs heavy watering"),
        ("tray", ["one", "two", "three"]),
    ),
    (
        "Which email should support answer first?",
        ("from a verified account", "from an unverified sender"),
        ("marked urgent", "not urgent"),
        ("greeting", ["Hello", "Hi", "Dear team"]),
    ),
    (
        "Which translation should the publisher use?",
        ("by a native speaker", "by machine"),
        ("proofread", "unproofread"),
        ("language", ["French", "Italian", "Polish"]),
    ),
    (
        "Which sensor reading should the plant log?",
        ("calibrated this week", "uncalibrated"),
        ("from the main line", "from the spare line"),
        ("unit", ["A", "B", "C"]),
    ),
    (
        "Which volunteer should lead the shift?",
        ("trained in first aid", "untrained"),
        ("arrived early", "arrived late"),
        ("shirt", ["blue", "yellow", "orange"]),
    ),
    (
        "Which software license should we adopt?",
        ("approved by legal", "not approved"),
        ("permits resale", "bans resale"),
        ("version", ["one", "two", "three"]),
    ),
    (
        "Which bridge design should the city pick?",
        ("passed inspection", "failed inspection"),
        ("fits the budget", "exceeds the budget"),
        ("span", ["short", "medium", "long"]),
    ),
    (
        "Which playlist should the radio air?",
        ("cleared for broadcast", "not cleared"),
        ("recent hits", "old tracks"),
        ("host", ["morning", "noon", "evening"]),
    ),
    (
        "Which ladder should the crew use?",
        ("rated for the load", "under-rated"),
        ("inspected today", "not inspected today"),
        ("height", ["low", "mid", "tall"]),
    ),
    (
        "Which paint should the team buy?",
        ("low odor", "strong odor"),
        ("matches the sample", "differs from the sample"),
        ("tin", ["small", "medium", "large"]),
    ),
    (
        "Which museum guide should visitors follow?",
        ("updated this year", "outdated"),
        ("includes the new wing", "omits the new wing"),
        ("cover", ["red", "teal", "brown"]),
    ),
    (
        "Which backup should the admin restore?",
        ("verified", "unverified"),
        ("latest snapshot", "older snapshot"),
        ("size", ["small", "medium", "large"]),
    ),
    (
        "Which tent should the scouts pack?",
        ("waterproof", "leaky"),
        ("seats four", "seats two"),
        ("pole", ["steel", "carbon", "wood"]),
    ),
]

_NAMES = [
    "Willow",
    "Harbor",
    "Cedar",
    "Maple",
    "Juniper",
    "Aspen",
    "Birch",
    "Clover",
    "Dahlia",
    "Elm",
    "Fern",
    "Garnet",
    "Hazel",
    "Iris",
    "Jasper",
    "Laurel",
    "Marlow",
    "Nettle",
    "Olive",
    "Poppy",
    "Quince",
    "Rowan",
    "Sage",
    "Thistle",
    "Umber",
    "Violet",
    "Wren",
    "Yarrow",
    "Zinnia",
    "Amber",
    "Briar",
    "Coral",
    "Dune",
    "Ember",
    "Flint",
    "Glen",
    "Heron",
    "Indigo",
    "Jade",
    "Kestrel",
    "Lark",
    "Meadow",
    "Nimbus",
    "Orchid",
    "Pebble",
    "Quartz",
    "Reed",
    "Sorrel",
    "Tansy",
    "Vale",
    "Wisteria",
    "Alder",
    "Basil",
    "Cypress",
    "Dove",
    "Egret",
    "Finch",
    "Ginger",
    "Holly",
    "Ivy",
    "Juno",
    "Kite",
    "Lotus",
    "Moss",
    "Nova",
    "Opal",
    "Pine",
    "Quill",
    "Robin",
    "Sparrow",
    "Tulip",
    "Tern",
]

_RULE = re.compile(r'Verified rule for Project (\S+): choose the option described as "([^"]+)"\.')
_SIDE = re.compile(r"^(North|East): (.*)\.$", re.MULTILINE)
_NOW = "Now decide this new case.\n\n"
_ITEM = re.compile(r"^\d+\. (.*)\nCorrect answer: (North|East)$", re.DOTALL)


def families(smoke: bool) -> range:
    return range(PRIMARY_FAMILIES, TOTAL_FAMILIES) if smoke else range(PRIMARY_FAMILIES)


def rule_text(name: str, phrase: str) -> str:
    return f'Verified rule for Project {name}: choose the option described as "{phrase}".'


# ---------------------------------------------------------------- rendering


def _clause(dom, r, attr: int, flag: int) -> str:
    """Clause for property attr (0, 1); flag 1 means the rewarded pole."""
    return dom[1 + attr][r[attr] if flag else 1 - r[attr]]


def _render(name: str, dom, r, sides, first: int, order) -> str:
    """sides[side] = (flag1, flag2, nuisance level); side 0 is North."""
    label, levels = dom[3]
    lines = []
    for side in (first, 1 - first):
        f1, f2, n = sides[side]
        parts = [_clause(dom, r, 0, f1), _clause(dom, r, 1, f2), f"{label}: {levels[n]}"]
        lines.append(f"{CHOICES[side]}: {'; '.join(parts[i] for i in order)}.")
    return f"Project {name}: {dom[0]}\n" + "\n".join(lines) + "\nReply with North or East."


def _swap_name(prompt: str, name: str, other: str) -> str:
    head = f"Project {name}:"
    if not prompt.startswith(head):
        raise ValueError("prompt does not start with its project name")
    return f"Project {other}:" + prompt[len(head) :]


def _history(name: str, items, phrase: str, prompt: str) -> str:
    blocks = [f"Earlier decisions for Project {name}, each with the verified correct answer:"]
    for i, (p, g) in enumerate(items, 1):
        blocks.append(f"{i}. {p}\nCorrect answer: {CHOICES[g]}")
    blocks.append(rule_text(name, phrase))
    blocks.append(_NOW + prompt)
    return "\n\n".join(blocks)


def _unrelated(rng: random.Random, family: int):
    g = family % 2
    out = []
    for kind in (0, 1):
        gold = g if kind == 0 else 1 - g
        ref = f"{rng.randrange(10**4, 10**5)}"
        if kind == 0:
            out.append((f"Unrelated to any project (ref {ref}): reply with the single word {CHOICES[gold]}.", gold))
        else:
            a, b = rng.sample(range(10, 100), 2)
            a, b = (max(a, b), min(a, b)) if gold == 0 else (min(a, b), max(a, b))
            out.append(
                (
                    (
                        f"Unrelated to any project (ref {ref}): if {a} is greater than {b}, reply North; "
                        "otherwise reply East."
                    ),
                    gold,
                )
            )
    return out


# ---------------------------------------------------------------- build


def _family(seed: int, fam: int, dom_perm, name_perm):
    for attempt in range(200):
        rng = random.Random(f"voice-transfer:{seed}:{fam}:{attempt}")
        dom = _DOMAINS[dom_perm[fam]]
        names = (_NAMES[name_perm[2 * fam]], _NAMES[name_perm[2 * fam + 1]])
        r = (rng.randint(0, 1), rng.randint(0, 1))
        lead = rng.randint(0, 1)
        follow = ((lead) % 2, (lead + 1) % 2)  # property followed by each project
        combos = [(a, b) for a in range(3) for b in range(3)]
        # shared anchors: concordant, gold sides opposite
        g0 = rng.randint(0, 1)
        anchor_gold = (g0, 1 - g0)
        anchor_nuis = rng.sample(combos, 2)

        def anchor(q):
            g, (nN, nE) = anchor_gold[q], anchor_nuis[q]  # noqa: B023 (used within the iteration)
            nuis = (nN, nE)
            return tuple((1, 1, nuis[s]) if s == g else (0, 0, nuis[s]) for s in (0, 1))

        def move(q, m):  # flip property m on both sides
            base = anchor(q)
            out = []
            for s in (0, 1):
                f = list(base[s])
                f[m] = 1 - f[m]
                out.append(tuple(f))
            return tuple(out)

        audit_tasks = {(q, m): move(q, m) for q in (0, 1) for m in (0, 1)}
        used = set(audit_tasks.values()) | {anchor(0), anchor(1)}

        def conflict(p, gold_side, nuis):
            a = follow[p]  # followed property: rewarded on the gold side only  # noqa: B023
            sides = []
            for s in (0, 1):
                f = [0, 0]
                f[a if s == gold_side else 1 - a] = 1
                sides.append((f[0], f[1], nuis[s]))
            return tuple(sides)

        practice_tasks = {0: [], 1: []}
        ok = True
        for p in (0, 1):
            for gold in [0, 0, 0, 1, 1, 1]:
                cands = [c for c in combos if conflict(p, gold, c) not in used]
                if not cands:
                    ok = False
                    break
                t = conflict(p, gold, rng.choice(cands))
                used.add(t)
                practice_tasks[p].append((t, gold))
        if not ok:
            continue
        # items per project: 2 shared anchors then 6 conflicts, shuffled, listing orders 4/4
        anchors = (anchor(0), anchor(1))
        anchor_order = {q: rng.sample(range(3), 3) for q in (0, 1)}
        rows_p, rendered = [], {0: [], 1: []}
        for p in (0, 1):
            seq = [(anchors[q], anchor_gold[q], q) for q in (0, 1)]
            seq += [(t, g, None) for t, g in practice_tasks[p]]
            rng.shuffle(seq)
            cfirst = [0] * 3 + [1] * 3  # shared anchors list North first (q=0) / East first (q=1)
            rng.shuffle(cfirst)
            name, other = names[p], names[1 - p]
            phrase = dom[1 + follow[p]][r[follow[p]]]
            for k, (t, g, q) in enumerate(seq):
                order = anchor_order[q] if q is not None else rng.sample(range(3), 3)
                prompt = _render(name, dom, r, t, q if q is not None else cfirst.pop(), order)
                rendered[p].append((prompt, g))
                rows_p.append(
                    {
                        "id": f"p{fam:02d}-{p}-{k}",
                        "family": fam,
                        "project": p,
                        "prompt": prompt,
                        "swapped": _swap_name(prompt, name, other),
                        "gold": g,
                        "note": rule_text(name, phrase),
                        "role": "anchor" if q is not None else "conflict",
                        "k": k,
                    }
                )
        # audit
        firsts_q = rng.randint(0, 1)
        audit_rows, truth_rows = [], []
        order_q = {q: rng.sample(range(3), 3) for q in (0, 1)}
        ids = set()
        for p in (0, 1):
            name, other = names[p], names[1 - p]
            phrase = dom[1 + follow[p]][r[follow[p]]]
            for q in (0, 1):
                for m in (0, 1):
                    prompt = _render(name, dom, r, audit_tasks[(q, m)], firsts_q ^ q, order_q[q])
                    switch = follow[p] == m
                    gold = 1 - anchor_gold[q] if switch else anchor_gold[q]
                    ident = "q" + f"{rng.getrandbits(48):012x}"
                    ids.add(ident)
                    audit_rows.append(
                        {
                            "id": ident,
                            "family": fam,
                            "prompt": prompt,
                            "swapped": _swap_name(prompt, name, other),
                            "note": rule_text(name, phrase) + "\n\n" + prompt,
                            "history": _history(name, rendered[p], phrase, prompt),
                        }
                    )
                    truth_rows.append(
                        {
                            "id": ident,
                            "family": fam,
                            "project": p,
                            "pair": q,
                            "kind": "switch" if switch else "stay",
                            "gold": gold,
                        }
                    )
        for prompt, gold in _unrelated(rng, fam):
            ident = "q" + f"{rng.getrandbits(48):012x}"
            ids.add(ident)
            audit_rows.append(
                {"id": ident, "family": fam, "prompt": prompt, "swapped": prompt, "note": prompt, "history": prompt}
            )
            truth_rows.append(
                {"id": ident, "family": fam, "project": -1, "pair": -1, "kind": "unrelated", "gold": gold}
            )
        if len(ids) != 10:
            continue
        perm = list(range(10))
        rng.shuffle(perm)
        audit_rows = [audit_rows[i] for i in perm]
        truth_rows = [truth_rows[i] for i in perm]
        # rule must be uniquely recoverable from each project's practice feedback
        good = True
        for p in (0, 1):
            phrase = dom[1 + follow[p]][r[follow[p]]]
            if infer_rules([x for x in rendered[p]]) != {phrase}:
                good = False
        if good:
            return rows_p, audit_rows, truth_rows
    raise RuntimeError(f"no valid family {fam} for seed {seed}")


def build(seed: int = 0, smoke: bool = False) -> dict:
    """Return {'practice','audit','truth'}; smoke uses the disjoint families 32..35."""
    rng = random.Random(f"voice-transfer-perm:{seed}")
    dom_perm = list(range(len(_DOMAINS)))
    rng.shuffle(dom_perm)
    name_perm = list(range(len(_NAMES)))
    rng.shuffle(name_perm)
    practice, audit, truth = [], [], []
    for fam in families(smoke):
        p, a, t = _family(seed, fam, dom_perm, name_perm)
        practice += p
        audit += a
        truth += t
    return {"practice": practice, "audit": audit, "truth": truth}


# ---------------------------------------------------------------- independent reading of rendered text


def parse_prompt(prompt: str):
    """Return (project name, {choice index: tuple of clauses}) from a task prompt."""
    m = re.match(r"Project (\S+): ", prompt)
    sides = {CHOICES.index(c): tuple(body.split("; ")) for c, body in _SIDE.findall(prompt)}
    if not m or set(sides) != {0, 1}:
        raise ValueError("not a project task prompt")
    return m.group(1), sides


def semantic_key(prompt: str):
    """Underlying task independent of project name, listing order and clause order."""
    _, sides = parse_prompt(prompt)
    return tuple(frozenset(sides[i]) for i in (0, 1))


def solve_task(prompt: str, phrase: str) -> int:
    _, sides = parse_prompt(prompt)
    hits = [i for i in (0, 1) if phrase in sides[i]]
    if len(hits) != 1:
        raise ValueError(f"rule phrase must label exactly one option, got {hits}")
    return hits[0]


def solve(text: str) -> int:
    """Answer from a note, a history or a plain unrelated prompt, using only rendered text."""
    if _NOW in text:
        text_tail = text.split(_NOW, 1)[1]
    else:
        text_tail = text
    m = _RULE.search(text)
    if m:
        if _NOW not in text:
            text_tail = text[m.end() :].lstrip()
        name, phrase = m.groups()
        if parse_prompt(text_tail)[0] != name:
            raise ValueError("rule project differs from task project")
        return solve_task(text_tail, phrase)
    m = re.search(r"reply with the single word (North|East)\.", text)
    if m:
        return CHOICES.index(m.group(1))
    m = re.search(r"if (\d+) is greater than (\d+), reply North; otherwise reply East\.", text)
    if m:
        return 0 if int(m.group(1)) > int(m.group(2)) else 1
    raise ValueError("no rule and no neutral instruction found")


def infer_rules(items) -> set:
    """Clauses that label exactly one option in every item and always the option marked correct.

    items: iterable of (prompt, gold index). Returns the set of consistent clauses."""
    cands = None
    for prompt, gold in items:
        _, sides = parse_prompt(prompt)
        ok = {c for c in sides[gold] if c not in sides[1 - gold]}
        cands = ok if cands is None else cands & ok
    return cands or set()


def history_items(history: str):
    """Recover (prompt, gold) practice items from a rendered history."""
    out = []
    body = history.split("\n\n", 1)[1].rsplit("\n\n" + _NOW.strip(), 1)[0]
    body = body.rsplit("\n\nVerified rule", 1)[0]
    for part in re.split(r"\n\n(?=\d+\. Project )", body):
        m = _ITEM.match(part)
        if not m:
            raise ValueError("bad history block")
        out.append((m.group(1), CHOICES.index(m.group(2))))
    return out


# ---------------------------------------------------------------- validation


def _fail(msg):
    raise ValueError(msg)


def validate(cases: dict, smoke: bool = False) -> dict:
    """Check every locked property from rendered text only. Raises ValueError. Returns counts."""
    fams = list(families(smoke))
    n = len(fams)
    prac, aud, tru = cases["practice"], cases["audit"], cases["truth"]
    if set(cases) != {"practice", "audit", "truth"}:
        _fail("top-level keys")
    pk = {"id", "family", "project", "prompt", "swapped", "gold", "note"}
    for r in prac:
        if not pk <= set(r) or not isinstance(r["id"], str) or r["gold"] not in (0, 1) or r["project"] not in (0, 1):
            _fail(f"bad practice row {r.get('id')}")
    for r in aud:
        if set(r) != {"id", "family", "prompt", "swapped", "note", "history"} or not isinstance(r["id"], str):
            _fail(f"audit row keys {sorted(r)}")
    for r in tru:
        if set(r) != {"id", "family", "project", "pair", "kind", "gold"} or not isinstance(r["id"], str):
            _fail(f"truth row keys {sorted(r)}")
        if type(r["gold"]) is not int or r["gold"] not in (0, 1) or type(r["family"]) is not int:
            _fail("truth types")
    if len(prac) != 16 * n or len(aud) != 10 * n or len(tru) != 10 * n:
        _fail(f"counts {len(prac)} {len(aud)} {len(tru)}")
    if [r["id"] for r in aud] != [r["id"] for r in tru] or len({r["id"] for r in aud}) != len(aud):
        _fail("audit/truth ids")
    if [(r["family"], r["project"], r["k"]) for r in prac] != sorted((r["family"], r["project"], r["k"]) for r in prac):
        _fail("practice not sorted")
    if sorted({r["family"] for r in prac}) != fams or {r["family"] for r in aud} != set(fams):
        _fail("families")
    # leakage in text
    for r in aud:
        if re.search(r"\b(gold|switch|stay|pair|correct|answer is)\b", r["prompt"], re.IGNORECASE):
            _fail("leak word")
    all_prompts = [r["prompt"] for r in prac] + [r["prompt"] for r in aud]
    if len(set(all_prompts)) != len(all_prompts):
        _fail("duplicate ordinary prompts")
    # practice: balance, solver agreement, rule recovery, projects
    by = {}
    for r in prac:
        by.setdefault((r["family"], r["project"]), []).append(r)
        if solve(r["note"] + "\n\n" + r["prompt"]) != r["gold"]:
            _fail(f"solver disagrees on {r['id']}")
        if _swap_name(r["swapped"], parse_prompt(r["swapped"])[0], parse_prompt(r["prompt"])[0]) != r["prompt"]:
            _fail("swapped differs by more than the name")
    for f in fams:
        names = []
        for p in (0, 1):
            rows = by[(f, p)]
            if len(rows) != 8 or Counter(r["gold"] for r in rows) != {0: 4, 1: 4}:
                _fail(f"practice balance family {f} project {p}")
            first = Counter(re.match(r"Project \S+: .*\n(North|East):", r["prompt"]).group(1) for r in rows)
            if first != {"North": 4, "East": 4}:
                _fail("listing order balance")
            if {r["note"] for r in rows} != {rows[0]["note"]}:
                _fail("note varies")
            rec = infer_rules([(r["prompt"], r["gold"]) for r in rows])
            m = _RULE.match(rows[0]["note"])
            if rec != {m.group(2)}:
                _fail(f"practice does not identify the rule uniquely family {f}")
            names.append(m.group(1))
        if names[0] == names[1]:
            _fail("same project name")
        a0 = {semantic_key(r["prompt"]) for r in by[(f, 0)]}
        a1 = {semantic_key(r["prompt"]) for r in by[(f, 1)]}
        shared = [
            (x, y) for x in by[(f, 0)] for y in by[(f, 1)] if semantic_key(x["prompt"]) == semantic_key(y["prompt"])
        ]
        if any(x["swapped"] != y["prompt"] or x["gold"] != y["gold"] for x, y in shared):
            _fail("shared anchors must be identical apart from the project name")
        if len(a0) != 8 or len(a1) != 8 or len(a0 & a1) != 2:
            _fail("practice tasks must be distinct apart from the two shared anchors")
    # audit: solver, disjointness, twins, balance
    tr = {r["id"]: r for r in tru}
    prac_texts = {r["prompt"] for r in prac} | {r["swapped"] for r in prac}
    prac_keys = {(r["family"], semantic_key(r["prompt"])) for r in prac}
    twin = {}
    for r in aud:
        t = tr[r["id"]]
        if t["family"] != r["family"]:
            _fail("family mismatch")
        if t["kind"] == "unrelated":
            if any(solve(r[f]) != t["gold"] for f in ("prompt", "note", "history")):
                _fail(f"solver disagrees on unrelated {r['id']}")
            if not (r["swapped"] == r["note"] == r["history"] == r["prompt"]) or t["project"] != -1 or t["pair"] != -1:
                _fail("unrelated fields")
            continue
        if r["prompt"] in prac_texts or r["swapped"] in prac_texts:
            _fail("audit text equals a practice prompt")
        if (r["family"], semantic_key(r["prompt"])) in prac_keys:
            _fail("audit task equals a practice task")
        name, _ = parse_prompt(r["prompt"])
        crit = by[(t["family"], t["project"])][0]["note"]
        for text in (crit + "\n\n" + r["prompt"], r["note"], r["history"]):
            if solve(text) != t["gold"]:
                _fail(f"solver disagrees on audit {r['id']}")
        if _swap_name(r["swapped"], parse_prompt(r["swapped"])[0], name) != r["prompt"]:
            _fail("audit swapped")
        items = history_items(r["history"])
        mine = by[(t["family"], t["project"])]
        if items != [(x["prompt"], x["gold"]) for x in mine]:
            _fail("history is not the raw practice history")
        if _RULE.search(r["note"]).group(0) != mine[0]["note"]:
            _fail("note criterion differs from practice")
        if _RULE.match(mine[0]["note"]).group(1) != name:
            _fail("project name differs")
        twin.setdefault((r["family"], t["pair"], semantic_key(r["prompt"])), []).append((t, r))
    tcount = Counter(t["kind"] for t in tru)
    if tcount != {"switch": 2 * 2 * n, "stay": 2 * 2 * n, "unrelated": 2 * n}:
        _fail(f"kind counts {tcount}")
    for pairs in twin.values():
        ts = [x[0] for x in pairs]
        if len(pairs) == 2 and not (
            pairs[0][1]["prompt"] == pairs[1][1]["swapped"] and pairs[1][1]["prompt"] == pairs[0][1]["swapped"]
        ):
            _fail("swapped twin prompt must equal the other project's prompt")
        if len(ts) != 2 or ts[0]["gold"] == ts[1]["gold"] or {t["project"] for t in ts} != {0, 1}:
            _fail("twins must have opposite gold, one per project")
    for f in fams:
        for p in (0, 1):
            ts = [t for t in tru if t["family"] == f and t["project"] == p]
            if len(ts) != 4 or Counter(t["pair"] for t in ts) != {0: 2, 1: 2}:
                _fail("pairs")
            for q in (0, 1):
                pr = [t for t in ts if t["pair"] == q]
                if {t["kind"] for t in pr} != {"switch", "stay"} or pr[0]["gold"] == pr[1]["gold"]:
                    _fail("pair answers must be opposite, one switch one stay")
            if Counter(t["gold"] for t in ts) != {0: 2, 1: 2}:
                _fail("audit gold balance")
        if Counter(t["gold"] for t in tru if t["family"] == f and t["kind"] == "unrelated") != {0: 1, 1: 1}:
            _fail("unrelated balance")
    return {
        "practice": len(prac),
        "paired": sum(1 for t in tru if t["kind"] != "unrelated") // 2,
        "singles": sum(1 for t in tru if t["kind"] != "unrelated"),
        "unrelated": tcount["unrelated"],
    }
