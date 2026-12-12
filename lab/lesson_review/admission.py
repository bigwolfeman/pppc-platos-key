"""Diagnostic for the verified-lesson-admission plan. Does not enable model writes.

Keep each candidate in quarantine unless prior independent checks include both
situations, at least one rescue, and no regression. Never learn from the audit.
"""

from dataclasses import dataclass

from lab.decision_replay.scorer import digest
from lab.home_followup.replay import check_structure
from lab.home_followup.types import Stream


@dataclass(frozen=True)
class Probe:
    decision: str
    note_digest: str
    unaided: int  # canonical action index, NOT shuffled option position
    with_note: int


def review(stream: Stream, family: str, note: str, probes: list[Probe]) -> dict:
    """Check previously verified choices. Eligible means ready for review, never trusted automatically."""
    _, ordinary, exceptions, _ = check_structure(stream)[family]
    expected = {d.key: d for d in ordinary + exceptions}
    if not note.strip() or len(probes) != len(expected) or {p.decision for p in probes} != set(expected):
        raise ValueError("require one candidate and its complete practice pairs only")
    fingerprint = digest([stream.project, family, note])
    broken, fixed = [], []
    for p in probes:
        if p.note_digest != fingerprint or any(
            type(x) is not int or x not in range(3) for x in (p.unaided, p.with_note)
        ):
            raise ValueError("invalid action or unmatched note")
        target = expected[p.decision].gold
        if p.unaided == target != p.with_note:
            broken.append(p.decision)
        if p.with_note == target != p.unaided:
            fixed.append(p.decision)
    status = "quarantine" if broken else "eligible" if fixed else "no_benefit"
    return {"status": status, "fixed": sorted(fixed), "broken": sorted(broken), "note_digest": fingerprint}


def replay_candidate(stream: Stream, family: str, note: str, scorer) -> dict:
    """Collect fresh paired practice scores for the exact note, never its curated proxy."""
    from lab.home_followup.engine import prompt, score_batch

    if not note.strip():
        raise ValueError("abstentions are not candidate rules")
    _, ordinary, exceptions, _ = check_structure(stream)[family]
    cases = {d.key: d for d in ordinary + exceptions}
    rows = score_batch(((d, {"none": "", "candidate": note}) for d in cases.values()), scorer)
    choices = {}
    for row in rows:
        key = row["id"]
        _, order = prompt(cases[key], "")
        choices[key, row["arm"]] = order[row["pred"]]
    fingerprint = digest([stream.project, family, note])
    probes = [Probe(k, fingerprint, choices[k, "none"], choices[k, "candidate"]) for k in cases]
    return {**review(stream, family, note, probes), "practice": rows}
