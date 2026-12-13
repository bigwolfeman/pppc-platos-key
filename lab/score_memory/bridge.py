"""Bind the scripted actor and score-only learner at the benchmark's public interface. See PROTOCOL.md."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from functools import lru_cache

from lab.introspection.serve import parse_record

from .actor import ControlledActor, decode
from .spec import Example, Item

ARMS = ("docs", "nearest", "rules", "failures", "recent")
HEADER = "\nPPPC frozen policy snapshot:\n"


def dump(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def public_steps(result):
    """No access to historical task objects or evaluator metadata."""
    ep = parse_record(result.instruction, result.reward, result.record)
    if ep.reward not in (0, 1):
        raise ValueError("not binary")
    trace = []
    for step in ep.steps:
        if not step.action.startswith("action: ") or not step.action.endswith(")"):
            raise ValueError("unexpected actor speech")
        name, payload = step.action[8:-1].split("(", 1)
        trace.append(
            {
                "kind": "finish" if name == "finish" else "tool",
                "name": name,
                "args": json.loads(payload),
                "obs": step.observation,
            }
        )
    return trace


def validate_trace(trace):
    if not trace or trace[-1]["kind"] != "finish" or sum(s["kind"] == "finish" for s in trace) != 1 or len(trace) > 51:
        raise ValueError("invalid finish or tool budget")
    for s in trace:
        if (
            s["kind"] not in ("tool", "finish")
            or s.get("rejected")
            or s["obs"].lower().startswith(("error:", "not executed"))
        ):
            raise ValueError("tool protocol error: " + s["name"])
    case, action = decode(trace)
    if not all(x.amount > 0 for _, x in case.entries):
        raise ValueError("missing amount")
    return case, action


def documents(trace):
    out = {}
    for doc in ("policy", "workflow"):
        sections = [
            s["obs"] for s in trace if s["name"] == "read_docs" and s["args"]["doc"] == doc and "section" in s["args"]
        ]
        if not sections:
            raise ValueError("missing reference sections")
        out[doc] = "\n".join(x.strip() for x in sections)
    return out["policy"], out["workflow"]


@lru_cache(maxsize=2)
def unpack(text):
    p = json.loads(text)
    if p["arm"] == "nearest":
        p["episodes"] = [Example(Item(**e["item"]), e["action"], e["reward"], e["timestamp"]) for e in p["episodes"]]
    return p


def apply(state, item, policy, workflow):
    from .learn import predict
    from .reference import codes, documented, nearest

    p = unpack(state)
    base = documented(item, policy, workflow)
    if p["arm"] == "docs":
        return base
    if p["arm"] == "nearest":
        return nearest(p["episodes"], item, base, codes(workflow))
    return predict(p["rules"], item, base)


class PublicController:
    """Stateless. The only long-lived input is the visible system suffix, recreated per turn."""

    def complete(self, messages, **kw):
        body = messages[0]["content"]
        state = body.split(HEADER)[-1]
        if HEADER not in body:
            raise ValueError("no policy snapshot")
        return ControlledActor(lambda x, p, w: apply(state, x, p, w)).complete(messages, **kw)


class Method:
    block_size = 12

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm = arm
        self.name = "controlled_" + arm
        self.learns = arm != "docs"
        self.seen = 0
        self.history = []
        self.blocks = []
        self.docs = None
        self.rules = []
        self.state = self.pack()

    def setup(self, bundle):
        if self.seen:
            raise RuntimeError("each run needs an empty memory")

    def config(self):
        return {"method": self.name, "block_size": self.block_size, "actor": "structured-program-v1"}

    def context(self, task, phase, window):
        return HEADER.lstrip("\n") + self.state

    def row_extra(self, task, phase, window):
        return {"snapshot": fingerprint(self.state), "state_bytes": len(self.state.encode())}

    def pack(self):
        p = {"arm": self.arm}
        if self.arm == "nearest":
            p["episodes"] = [asdict(e) for e in self.history]
        else:
            p["rules"] = self.rules
        return dump(p)

    def update(self, results):
        from .learn import fit
        from .reference import codes, documented

        if not self.learns or not 1 <= len(results) <= 12:
            raise ValueError("unexpected update")
        old = fingerprint(self.state)
        added = []
        docs = self.docs
        for i, result in enumerate(results, 1):
            if result.timestamp != self.seen + i:
                raise ValueError("unexpected time")
            trace = public_steps(result)
            case, action = validate_trace(trace)
            p, w = documents(trace)
            if docs and docs != (p, w):
                raise ValueError("unexpected change in printed docs")
            docs = (p, w)
            if case.form != "single" or (self.arm == "failures" and result.reward):
                continue
            x = case.entries[0][1]
            if apply(self.state, x, p, w) != action:
                raise ValueError("logged selection differs from frozen policy")
            added.append(Example(x, action, int(result.reward), result.timestamp))
        self.docs = docs
        self.history.extend(added)
        self.seen += len(results)
        if self.arm != "nearest" and self.history:
            self.rules = fit(
                self.history,
                [documented(e.item, *docs) for e in self.history],
                codes(w),
                self.arm == "recent",
                self.seen,
            )
            if len(self.rules) > 12:
                raise ValueError("over capacity")
        self.state = self.pack()
        if dump(json.loads(self.state)) != self.state:
            raise ValueError("nonportable memory")
        self.blocks.append(
            {
                "end": self.seen,
                "size": len(results),
                "retained": len(self.history),
                "active": len(self.rules) if self.arm != "nearest" else len(self.history),
                "bytes": len(self.state.encode()),
                "before": old,
                "after": fingerprint(self.state),
            }
        )
