"""Signed receipts and their verification.

pseudocode
    receipt = {v, seq, role, sqlite, job, costs: [scan, index]} + hmac(key, canonical body)
    executor (`make`): runs BOTH plans, checks each answer against pure Python, signs
    verifier (`verify`): reject unless
        exact field set and types, HMAC matches, job passes the schema, role == hash rule of the job,
        job id not seen before, SQLite version equals this build, numbers finite/positive,
        and (replay) re-running both plans reproduces the same ticks, build ticks and answer digests
    CPU nanoseconds are advisory: only a loose sanity bound is checked (they cannot be replayed exactly)

The key is a random local file; the HMAC detects edits and forged claims, it is not a remote identity.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import sqlite3

from .worlds import JobError, both, job_id, measure, validate

GATE_MOD = 8  # a job is a gate job (never used for fitting) iff int(job_id,16) % GATE_MOD == 0
MAX_LINE = 4096
COST_KEYS = {"ticks", "build", "cpu_ns", "answer"}
BODY_KEYS = {"v", "seq", "role", "sqlite", "job", "costs"}
CPU_FACTOR = 8.0  # replayed cpu must be within this factor of the claim (advisory sanity only)


class ReceiptError(ValueError):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def role_of(job) -> str:
    return "gate" if int(job_id(job), 16) % GATE_MOD == 0 else "fit"


def _canon(body) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sign(key: bytes, body: dict) -> str:
    return hmac.new(key, _canon(body), hashlib.sha256).hexdigest()


def make(key: bytes, job, seq: int, *, reps: int = 1, costs=None) -> dict:
    """Execute both plans (or take already executed `costs`) and sign. Raises JobError on a wrong answer."""
    job = validate(job)
    body = {
        "v": 1,
        "seq": seq,
        "role": role_of(job),
        "sqlite": sqlite3.sqlite_version,
        "job": job,
        "costs": costs if costs is not None else both(job, reps=reps),
    }
    return {"body": body, "sig": sign(key, body)}


def _num(x, name, *, positive=True):
    if type(x) is not int or x <= 0 and positive or x < 0:
        raise ReceiptError("values", name)
    if x > 10**15:
        raise ReceiptError("values", name + " too large")


def verify(rec, key: bytes, seen: set, *, replay: bool = True) -> dict:
    """Returns the clean body or raises ReceiptError(reason)."""
    if not isinstance(rec, dict) or set(rec) != {"body", "sig"} or not isinstance(rec["sig"], str):
        raise ReceiptError("format")
    body = rec["body"]
    if not isinstance(body, dict) or set(body) != BODY_KEYS or body["v"] != 1 or type(body["seq"]) is not int:
        raise ReceiptError("format")
    try:
        want = sign(key, body)
    except (TypeError, ValueError):
        raise ReceiptError("format") from None
    if not hmac.compare_digest(want, rec["sig"]):
        raise ReceiptError("signature")
    try:
        job = validate(body["job"])
    except JobError as e:
        raise ReceiptError("job", str(e)) from None
    if body["role"] != role_of(job):
        raise ReceiptError("role")
    jid = job_id(job)
    if jid in seen:
        raise ReceiptError("duplicate")
    if body["sqlite"] != sqlite3.sqlite_version:
        raise ReceiptError("sqlite_version")
    costs = body["costs"]
    if not isinstance(costs, list) or len(costs) != 2:
        raise ReceiptError("values", "costs")
    for c in costs:
        if not isinstance(c, dict) or set(c) != COST_KEYS:
            raise ReceiptError("values", "cost keys")
        _num(c["ticks"], "ticks")
        _num(c["build"], "build", positive=False)
        _num(c["cpu_ns"], "cpu_ns")
        if not isinstance(c["answer"], str) or len(c["answer"]) != 64:
            raise ReceiptError("values", "answer")
    if costs[0]["build"] != 0 or costs[1]["build"] <= 0 or costs[1]["build"] > costs[1]["ticks"]:
        raise ReceiptError("values", "build ticks")
    if replay:
        for plan in (0, 1):
            try:
                got = measure(job, plan)
            except JobError as e:
                raise ReceiptError("replay", str(e)) from None
            if (got["ticks"], got["build"]) != (costs[plan]["ticks"], costs[plan]["build"]):
                raise ReceiptError("replay_ticks", f"plan {plan}")
            if got["answer"] != costs[plan]["answer"]:
                raise ReceiptError("replay_answer", f"plan {plan}")
            ratio = got["cpu_ns"] / costs[plan]["cpu_ns"]
            if not (math.isfinite(ratio) and 1 / CPU_FACTOR <= ratio <= CPU_FACTOR):
                raise ReceiptError("cpu_sanity", f"plan {plan}")
    return {**body, "job": job}
