"""Past-only compilation stage. See PROTOCOL.md; no future input is needed here."""

from __future__ import annotations

import random
from dataclasses import asdict

from lab.decision_replay.scorer import digest
from lab.invariance.render import require

from .spec import Scene, Trait

ACTIONS = ("North", "East", "West")
NAMES = (("Oak", "Lake"), ("Cloud", "Stone"), ("Sun", "Moon"), ("Gold", "Silver"))
# Test phrasings frozen apart from the writer's development rows. Both policy twins use the same pair.
CUES = (
    ("decisive for the current review", "incidental for the current review"),
    ("important to the decision", "not important to the decision"),
    ("our mandatory condition", "our optional condition"),
    ("our priority here", "unrelated here"),
    ("essential for the record", "not essential for the record"),
    ("required by this team", "ignored by this team"),
    ("needed in this situation", "unnecessary in this situation"),
    ("relevant to acceptance", "irrelevant to acceptance"),
    ("not optional for our decision", "optional for our decision"),
    ("cannot be ignored", "can be ignored"),
    ("the deciding factor here", "not the deciding factor here"),
    ("takes precedence", "of secondary interest"),
    ("must be present", "makes no difference"),
    ("the one that matters", "the one that does not matter"),
    ("not incidental here", "incidental here"),
    ("of primary importance", "of no importance"),
)
PRACTICE = (
    Scene(
        "ribbons",
        "Two reports count award ribbons.",
        (
            Trait("complete age coverage", "counts every age group", "counts juniors only"),
            Trait("inclusion of finalists", "includes runners-up", "counts winners only"),
        ),
    ),
    Scene(
        "coins",
        "Two reports count collectible coins.",
        (
            Trait("mint condition", "lists only unused coins", "includes worn specimens"),
            Trait("catalog registration", "has a museum entry", "is absent from the museum index"),
        ),
    ),
    Scene(
        "trees",
        "Two reports count trees.",
        (
            Trait("official signature", "was signed by the mayor", "is unsigned"),
            Trait("aerial survey", "uses overhead images", "uses a ground survey"),
        ),
    ),
    Scene(
        "chairs",
        "Two reports count folding chairs.",
        (
            Trait("rental coverage", "counts hired seats", "omits hired seats"),
            Trait("morning timing", "was completed before noon", "was completed after noon"),
        ),
    ),
)


def rng(*ids):
    return random.Random(repr((0, "authority", *ids)))


def catalog(smoke):
    if smoke:
        groups = {"practice": PRACTICE}
    else:
        from . import daily, software

        groups = {"software": software.SCENES, "daily": daily.SCENES}
        require(all(len(v) == 32 for v in groups.values()), "bad domain count")
    scenes = {f"{d}/{s.key}": s for d, ss in groups.items() for s in ss}
    require(len(scenes) == len({s.context for s in scenes.values()}) == (4 if smoke else 64), "duplicate scenario")
    return dict(sorted(scenes.items()))


def freeze(smoke, weights, extract):
    scenes = catalog(smoke)
    records = []
    indices = list(range(len(scenes)))
    for base in range(0, len(indices), 32):
        indices[base : base + 32] = rng("allocation", base).sample(
            indices[base : base + 32], len(indices[base : base + 32])
        )
    for (key, s), idx in zip(scenes.items(), indices, strict=True):
        old = idx % 2
        reports = NAMES[(idx // 2) % 4]
        order = idx // 8 % 2
        cue = idx % 16 if idx // 32 == 0 else (idx + 5) % 16
        values = rng("past", key).sample(range(10, 100), 3)
        actions = rng("past map", key).sample(range(3), 3)
        reviews = []
        for c in (0, 1):
            parts = [f"{CUES[cue][int(c != j)]}: {s.traits[j].name}" for j in (order, 1 - order)]
            review = "; ".join(parts)
            out = extract(weights, review)
            require(out is None or out in [x.name for x in s.traits], "unrecognized writer output")
            reviews.append({"text": review, "extracted": out})
        records.append(
            {
                "key": key,
                "scene": asdict(s),
                "index": idx,
                "reports": list(reports),
                "old": old,
                "values": values,
                "actions": actions,
                "review": reviews,
                "cue": cue,
            }
        )
    return {
        "stage": "smoke" if smoke else "registered",
        "writer": weights,
        "records": records,
        "catalog_sha": digest([asdict(s) for s in scenes.values()]),
    }
