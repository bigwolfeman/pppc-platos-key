"""Structural checks before any generation. Passing these is NOT evidence of rights or independence."""

import json
import re
from pathlib import Path

from lab.decision_replay.scorer import digest
from lab.decision_replay.world import FAMILIES

from .replay import check_structure
from .types import Decision, Rule, Stream


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")
    return " ".join(value.casefold().split())


def _time(value):
    if type(value) is not int or value <= 0:
        raise ValueError("timestamps must be positive integer UTC seconds")
    return value


def validate(streams, *, development=False):
    if not streams:
        raise ValueError("empty cohort")
    projects, ids, requests, sources = set(), set(), set(), set()
    for stream in streams:
        project = _text(stream.project)
        if project in projects or project in {"cedar", "slate"} or (project == "workshop" and not development):
            raise ValueError("duplicate or reserved project")
        projects.add(project)
        families = {_text(r.family): r for r in stream.rules}
        if not families or len(families) != len(stream.rules) or len(families) % 3 or set(families) & set(FAMILIES):
            raise ValueError("need distinct, nonpilot families in multiples of three")
        for r in stream.rules:
            if r.project != stream.project:
                raise ValueError("wrong rule scope")
            _time(r.available)
            _text(r.note)
            if _text(r.evidence) in sources:
                raise ValueError("reused incident")
            sources.add(_text(r.evidence))
        check_structure(stream)  # same scope, case counts and strict time boundaries used by rank()
        for d in stream.decisions:
            rule = families.get(_text(d.family))
            if not rule or d.family != rule.family or d.project != stream.project:
                raise ValueError("unrecognized scope")
            if _text(d.key) in ids or _text(d.request) in requests:
                raise ValueError("duplicate key or decision request")
            ids.add(_text(d.key))
            requests.add(_text(d.request))
            if (
                len(d.actions) != 3
                or len({_text(action) for action in d.actions}) != 3
                or type(d.gold) is not int
                or d.gold not in range(3)
            ):
                raise ValueError("need three distinct actions and a verified index")
            if not rule.available < _time(d.decided) <= _time(d.available):
                raise ValueError("invalid outcome or rule chronology")
        future = [d for d in stream.decisions if d.phase == "audit"]
        for d in future:
            if any(_text(d.request) in _text(r.evidence + " " + r.note) for r in stream.rules):
                raise ValueError("audit request appears in prior guidance")
    if requests & sources:
        raise ValueError("reused source as decision")
    return {"projects": len(projects), "rules": len(sources), "decisions": len(ids)}


def qualify(path: Path):
    """Inspect only JSON and hashes. No importing downloaded code or following URLs."""
    raw = json.loads(path.read_text())
    if type(raw.get("schema")) is not int or raw["schema"] != 1 or not isinstance(raw["streams"], list):
        raise ValueError("unsupported stream manifest")
    streams = []
    work, origins = set(), set()
    for obj in raw["streams"]:
        origin = _text(obj["repository"])
        if not re.fullmatch(r"https://github.com/[\w.-]+/[\w.-]+", origin) or origin.removesuffix(".git") in origins:
            raise ValueError("missing or duplicate public project origin")
        origins.add(origin.removesuffix(".git"))
        for key in ("source", "incidents", "fixtures"):
            review = obj["rights"][key]
            if review["cleared"] is not True or not _text(review["basis"]):
                raise ValueError("rights not cleared")
        for key in ("checker_sha256", "source_sha256"):
            if not re.fullmatch("[a-f0-9]{64}", obj[key]):
                raise ValueError("missing source/checker digest")
        _text(obj["test_command"])
        _text(obj["independence_review"])
        for entry in [*obj["rules"], *obj["decisions"]]:
            item = _text(entry["work_id"])
            if (origin, item) in work or not re.fullmatch("[a-f0-9]{40}", entry["base_commit"]):
                raise ValueError("reused work or missing base revision")
            work.add((origin, item))
        rules = tuple(Rule(**r["record"]) for r in obj["rules"])
        decisions = []
        for entry in obj["decisions"]:
            row = entry["record"]
            if not isinstance(row["actions"], list):
                raise TypeError("actions must be a list")
            d = Decision(**{**row, "actions": tuple(row["actions"])})
            checks = entry["passes"]
            if (
                not isinstance(checks, list)
                or len(checks) != 3
                or any(type(c) is not bool for c in checks)
                or sum(checks) != 1
                or checks.index(True) != d.gold
            ):
                raise ValueError("inconsistent checker outcomes")
            decisions.append(d)
        streams.append(Stream(obj["project"], rules, tuple(decisions)))
    return tuple(streams), {**validate(streams), "manifest_sha256": digest(raw)}
