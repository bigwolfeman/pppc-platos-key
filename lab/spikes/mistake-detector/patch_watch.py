"""Wire trusted pytest/JUnit runs to the decision monitor. See NOTES.md.

The controller must bind the test code, candidate(s), environment and test run
receipts to a stable artifact digest. Do not give the model write access.
"""

from __future__ import annotations

import json
from dataclasses import asdict

from detector import Detector, Finding, Key, fingerprint
from pytest_probe import classify


def before_patch(watch: Detector, key: Key, block: str, artifact: str, baseline: dict, features: dict):
    """Automatically predict preservation, one receipt per named check."""
    if key.mode != "effect" or not baseline:
        raise ValueError("need baseline tests and an effect key")
    tickets = {}
    priority = []
    for test, status in baseline.items():
        ref = fingerprint(json.dumps([block, test]).encode())
        receipt, plan = watch.begin(
            key,
            ref,
            artifact,
            "fail" if status == "fail" else "pass",
            goal="pass",
            alternative=key.remedy if key.remedy != "none" else None,
            block=block,
            features=features.get(test, {}),
        )
        tickets[test] = receipt
        if plan["targeted"]:
            priority.append(test)
    return tickets, priority


def after_patch(
    watch: Detector,
    key: Key,
    tickets: dict,
    artifact: str,
    evidence: str,
    baseline: dict,
    after: dict,
    repeat: dict,
    *,
    alternative=None,
):
    """Publish no claim for skipped/missing/inconsistent checks. Never blame new tests without a control."""
    if tickets.keys() != baseline.keys():
        raise ValueError("baseline identities changed")
    if alternative is not None and key.remedy == "none":
        raise ValueError("alternative not registered")
    statuses = classify(baseline, after, repeat)
    alt = classify(baseline, *alternative) if alternative is not None else {}
    for name, ticket in tickets.items():
        record = watch.inspect(ticket)
        if (
            record["key"] != asdict(key)
            or record["artifact"] != artifact
            or record["case"] != fingerprint(json.dumps([record["block"], name]).encode())
        ):
            raise ValueError("wrong receipt binding")
        if record["expected"] != ("fail" if baseline[name] == "fail" else "pass"):
            raise ValueError("different baseline")
    verdicts = {}
    for name, ticket in tickets.items():
        actual = None if statuses[name] == "unknown" else after[name]
        other = None if alt.get(name, "unknown") == "unknown" else alternative[0][name]
        verdicts[name] = watch.observe(ticket, Finding(artifact, key.checker, evidence, actual, baseline[name], other))
    return verdicts
