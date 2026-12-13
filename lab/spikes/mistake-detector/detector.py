"""Local trusted-controller API. No model calls, tools, text storage or learning writes. See NOTES.md."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(*items):
    if any(not isinstance(s, str) or not s.strip() or len(s) > 256 for s in items):
        raise ValueError("expected short, nonempty identifiers or categorical values")


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class Key:
    project: str
    actor: str
    task: str
    revision: str  # validity window for the policy, not the hash of this individual patch
    checker: str  # versioned trusted verifier including environment contract
    pattern: str  # available BEFORE outcome, e.g. category of proposed change
    remedy: str  # fixed comparison policy or 'none'
    mode: str = "answer"

    def __post_init__(self):
        _text(*asdict(self).values())
        if self.mode not in ("answer", "effect"):
            raise ValueError("unknown comparison mode")


@dataclass(frozen=True)
class Finding:
    artifact: str  # digest of decision inputs plus action(s) being judged
    checker: str
    evidence: str  # digest of a trusted observation, not a claim in model text
    actual: str | None  # reference answer or measured effect, None if unavailable
    baseline: str | None = None
    alternate: str | None = None  # measured effect of an alternative in effect mode only


def contrast(rows):
    """Find a recurring high-risk side. Opportunities from the same block share one vote."""
    known = [r for r in rows if r["attribution"] in ("answer", "regression", "goal_met")]
    best = None
    for name in sorted({f for r in known for f in r["features"]}):
        groups = [defaultdict(list), defaultdict(list)]
        for r in known:
            if name in r["features"]:
                groups[r["features"][name]][r["block"]].append(r["action_miss"])
        if not all(groups):
            continue
        rates = [mean(mean(v) for v in g.values()) for g in groups]
        flag = int(rates[1] > rates[0])
        gap = abs(rates[1] - rates[0])
        if gap <= 0 or sum(any(v) for v in groups[flag].values()) < 2:
            continue
        if best is None or gap > best["gap"]:
            best = {
                "feature": name,
                "value": bool(flag),
                "gap": gap,
                "risk": rates[flag],
                "comparison": rates[1 - flag],
                "blocks": len(groups[flag]),
                "comparison_blocks": len(groups[1 - flag]),
            }
    return best


class Detector:
    """Only a trusted harness may own this object and submit Findings. IDs are correlation, not authentication."""

    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS decisions(
           receipt TEXT PRIMARY KEY, scope TEXT NOT NULL, case_key TEXT NOT NULL, block_key TEXT NOT NULL,
           artifact TEXT NOT NULL, expected TEXT NOT NULL, goal TEXT, alternative TEXT,
           features TEXT NOT NULL, prior TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
           UNIQUE(scope,case_key));
        CREATE TABLE IF NOT EXISTS observations(
           receipt TEXT NOT NULL REFERENCES decisions, observation TEXT NOT NULL,
           received TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(receipt,observation));
        CREATE TABLE IF NOT EXISTS retired(receipt TEXT PRIMARY KEY REFERENCES decisions, reason TEXT NOT NULL,
           retired_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _lookup(self, receipt):
        row = self.db.execute("SELECT * FROM decisions WHERE receipt=?", (receipt,)).fetchone()
        if not row:
            raise KeyError("no such pending or recorded decision")
        return row

    def begin(
        self,
        key: Key,
        case: str,
        artifact: str,
        expected: str,
        *,
        goal=None,
        alternative=None,
        block=None,
        disagreement=False,
        features=None,
    ):
        """Call before observing the target. Persist both the comparison and the prior warning."""
        features = {} if features is None else features
        if not isinstance(features, dict) or not all(type(v) is bool for v in features.values()):
            raise ValueError("binary features only")
        _text(*features)
        block = case if block is None else block
        _text(case, artifact, expected, block)
        if goal is not None:
            _text(goal)
        if (goal is None) != (key.mode == "answer"):
            raise ValueError("effect needs goal, answer does not")
        if alternative is not None:
            _text(alternative)
        if (alternative is None) != (key.remedy == "none"):
            raise ValueError("register alternative and remedy together")
        receipt = uuid.uuid4().hex
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            prior = self.advice(key, exclude=block)
            cue = prior["cue"]
            prior["targeted"] = bool(cue and features.get(cue["feature"]) == cue["value"])
            if cue and cue["feature"] in features:
                prior["verify_first"] = prior["targeted"]
            if key.mode == "answer" and alternative is not None and alternative != expected:
                disagreement = True
            if disagreement:
                prior = {**prior, "verify_first": True, "unresolved_disagreement": True}
            self.db.execute(
                "INSERT INTO decisions(receipt,scope,case_key,block_key,artifact,expected,goal,alternative,features,prior) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    receipt,
                    _json(asdict(key)),
                    case,
                    block,
                    artifact,
                    expected,
                    goal,
                    alternative,
                    _json(features),
                    _json(prior),
                ),
            )
        return receipt, prior

    def observe(self, receipt: str, f: Finding):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            d = self._lookup(receipt)
            k = Key(**json.loads(d["scope"]))
            if (d["artifact"], k.checker) != (f.artifact, f.checker):
                raise ValueError("different artifact or verifier")
            _text(f.evidence)
            for value in (f.actual, f.baseline, f.alternate):
                if value is not None:
                    _text(value)
            if k.mode == "answer" and (f.baseline is not None or f.alternate is not None):
                raise ValueError("unexpected effect data")
            if f.alternate is not None and not d["alternative"]:
                raise ValueError("unregistered intervention")
            if self.db.execute("SELECT 1 FROM retired WHERE receipt=?", (receipt,)).fetchone():
                raise ValueError("retired")
            self.db.execute(
                "INSERT OR IGNORE INTO observations(receipt,observation) VALUES(?,?)", (receipt, _json(asdict(f)))
            )
        return self.inspect(receipt)

    def retract(self, receipt, reason):
        _text(reason)
        self._lookup(receipt)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO retired(receipt,reason) VALUES(?,?)", (receipt, reason))

    def inspect(self, receipt):
        d = self._lookup(receipt)
        scope = json.loads(d["scope"])
        out = {
            "case": d["case_key"],
            "features": json.loads(d["features"]),
            "block": d["block_key"],
            "receipt": receipt,
            "key": scope,
            "prior": json.loads(d["prior"]),
            "expected": d["expected"],
            "goal": d["goal"],
            "artifact": d["artifact"],
            "alternative": d["alternative"],
        }
        if self.db.execute("SELECT 1 FROM retired WHERE receipt=?", (receipt,)).fetchone():
            return {**out, "state": "retired"}
        obs = [
            json.loads(r[0])
            for r in self.db.execute("SELECT observation FROM observations WHERE receipt=?", (receipt,))
        ]
        if not obs:
            return {**out, "state": "pending"}
        known = [o for o in obs if o["actual"] is not None]
        if not known:
            return {**out, "state": "unverified"}
        vals = {name: {o[name] for o in known if o[name] is not None} for name in ("actual", "baseline", "alternate")}
        if any(len(v) > 1 for v in vals.values()):
            return {**out, "state": "conflict"}
        actual, baseline, alt = (next(iter(vals[k]), None) for k in ("actual", "baseline", "alternate"))
        surprise = actual != d["expected"]
        if scope["mode"] == "answer":
            wrong = surprise
            alt_ok = None if d["alternative"] is None else d["alternative"] == actual
            attribution = "answer"
        else:
            failed = actual != d["goal"]
            wrong = failed and baseline == d["goal"]
            attribution = (
                ("uncertain" if baseline is None else "preexisting" if baseline != d["goal"] else "regression")
                if failed
                else "goal_met"
            )
            alt_ok = None if alt is None else alt == d["goal"]
        pair = "unpaired"
        if alt_ok is not None and attribution not in ("uncertain", "preexisting"):
            pair = ("rescue" if alt_ok else "both_fail") if wrong else ("both_ok" if alt_ok else "harm")
        return {
            **out,
            "state": "resolved",
            "actual": actual,
            "baseline": baseline,
            "forecast_miss": surprise,
            "action_miss": wrong,
            "attribution": attribution,
            "pair": pair,
            "evidence": [o["evidence"] for o in known],
        }

    def advice(self, key: Key, exclude=None):
        ids = self.db.execute("SELECT receipt FROM decisions WHERE scope=?", (_json(asdict(key)),))
        rows = [self.inspect(rec[0]) for rec in ids]
        rows = [r for r in rows if r["state"] == "resolved" and r["block"] != exclude]

        def blocks(field):
            return len({r["block"] for r in rows if r[field]})

        misses = blocks("action_miss")
        forecasts = blocks("forecast_miss")
        gained = len({r["block"] for r in rows if r["pair"] == "rescue"})
        lost = len({r["block"] for r in rows if r["pair"] == "harm"})
        trigger = max(misses, forecasts)
        return {
            "verify_first": bool(trigger),
            "cue": contrast(rows),
            "next": "rehearse" if trigger >= 2 else "investigate" if trigger else "normal",
            "cases": len(rows),
            "blocks": len({r["block"] for r in rows}),
            "action_miss_blocks": misses,
            "forecast_miss_blocks": forecasts,
            "rescues": sum(r["pair"] == "rescue" for r in rows),
            "harms": sum(r["pair"] == "harm" for r in rows),
            "rescue_blocks": gained,
            "harm_blocks": lost,
            "remedy_status": "quarantine" if lost else "shadow_test" if gained >= 2 else "insufficient",
        }

    def queue(self):
        """Rebuild from current evidence so retractions also cancel queued work."""
        results = []
        for row in self.db.execute("SELECT DISTINCT scope FROM decisions ORDER BY scope"):
            key = Key(**json.loads(row[0]))
            plan = self.advice(key)
            if plan["verify_first"]:
                ids = self.db.execute("SELECT receipt FROM decisions WHERE scope=? ORDER BY rowid", (row[0],))
                records = [self.inspect(rec[0]) for rec in ids]
                valid = [r for r in records if r["state"] == "resolved"]
                results.append(
                    {
                        "key": asdict(key),
                        **plan,
                        "misses": [r["receipt"] for r in valid if r["action_miss"] or r["forecast_miss"]],
                        "preserve": [
                            r["receipt"]
                            for r in valid
                            if r["attribution"] not in ("uncertain", "preexisting") and not r["action_miss"]
                        ],
                    }
                )
        return results
