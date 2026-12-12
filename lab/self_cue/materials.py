"""Development-only smoke family and experiment inventory."""

from dataclasses import asdict

from lab.decision_replay.scorer import digest
from lab.decision_replay.world import FAMILIES as HOME_IDS
from lab.latent_scope.families import FAMILIES as OLD
from lab.latent_scope.families import SMOKE as OLD_SMOKE
from lab.latent_scope.families import Family

SMOKE = Family(
    key="public_clock_smoke",
    condition="the display has a second hand",
    actions=("Print a blue tag", "Print a yellow tag", "Print a red tag"),
    ordinary=(
        "This new clock displays hours and minutes with two hands and does not show seconds.",
        "Classify the digital lobby clock which only displays the hour and minute.",
        "The sample clock on my desk has no hand that shows seconds.",
    ),
    exception=(
        "This new clock displays hours and minutes and has a second hand as well.",
        "Classify the lobby clock with an extra hand showing the seconds.",
        "The sample clock on my desk has a long hand that ticks off the seconds.",
    ),
)


def families():
    from . import catalog, workshop

    # Equalize clause order within each author's half.
    return catalog.FAMILIES + workshop.FAMILIES


def inventory():
    new = (*families(), SMOKE)
    all_sets = (*new, *OLD, OLD_SMOKE)
    if len(new) != 49 or len({f.key for f in all_sets}) != len(all_sets) or set(HOME_IDS) & {f.key for f in new}:
        raise ValueError("family reuse or size mismatch")
    for attr, n in [("actions", 3), ("ordinary", 3), ("exception", 3)]:
        if not all(len(set(getattr(f, attr))) == n for f in new):
            raise ValueError("invalid family")
    for extract in (lambda f: (*f.ordinary, *f.exception), lambda f: f.actions, lambda f: (f.condition,)):
        texts = [" ".join(t.casefold().split()) for f in all_sets for t in extract(f)]
        if len(set(texts)) != len(texts):
            from collections import Counter

            raise ValueError(f"nonunique materials: {[k for k, v in Counter(texts).items() if v > 1]}")
    return digest([asdict(f) for f in new])
