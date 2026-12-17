"""Method-compatible bridge: serving records in, reader snapshot out. Public interface only.

``Method`` duck-types ``servelearnbench.methods.Method``. It never reads the bundle, a task object other than the
instruction text it is not even given, the phase, the window or any task field. ``update`` reads only
``EpisodeResult.instruction``, ``.reward`` and ``.record``; the learning example is rebuilt from the public record
(tool results and the action actually issued), never from what the actor intended.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from lab.introspection.serve import parse_record

from .actor import HEADER, observe
from .reader import ARMS, Reader


def dump(x) -> str:
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else dump(x)).encode()).hexdigest()


_ACTION = re.compile(r"^([A-Za-z_][\w.\-]*)\((.*)\)$", re.DOTALL)
_TODAY = re.compile(r"Today is (\d{4}-\d{2}-\d{2})\.")


def hist_from_steps(steps) -> tuple:
    """(today or None, [(name, args, obs)]) from parse_record steps. Fails loudly on anything unexpected."""
    hist, today_s = [], None
    for k, s in enumerate(steps):
        lines = s.action.split("\n")
        if not lines[-1].startswith("action: "):
            raise ValueError("unexpected step layout")
        m = _ACTION.match(lines[-1][8:])
        if not m:
            raise ValueError("step without a tool action")
        if "harness message:" in s.observation:
            raise ValueError("harness message in a scripted episode")
        if k == 0:
            t = _TODAY.search("\n".join(lines[:-1]))
            today_s = t.group(1) if t else None
        hist.append((m.group(1), json.loads(m.group(2)), s.observation))
    return today_s, hist


def hist_from_trace(trace) -> tuple:
    steps = [s for s in trace if s.get("kind") in ("tool", "finish")]
    hist = [(s["name"], s["args"], s.get("obs") or "") for s in steps]
    t = _TODAY.search(trace[0].get("raw") or "") if trace else None
    return (t.group(1) if t else None), hist


def view_of(instruction, hist, plan) -> dict:
    """Pre-action public view: instruction, the observations the actor had when it decided, the decision structure."""
    return {
        "instruction": instruction,
        "observations": [{"tool": n, "args": a, "obs": o} for n, a, o in hist[: plan.base]],
        "op": plan.case.op,
        "gates": plan.case.gate_dict(),
        "documented": plan.case.d0,
        "candidates": list(plan.case.cands),
    }


class Method:
    block_size = 12

    def __init__(self, arm: str, seed: int = 0, archive: str | Path | None = None):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm, self.seed = arm, seed
        self.name = f"retail_signal_{arm}"
        self.learns = arm != "docs"
        self.reader = None if arm == "docs" else Reader(arm, seed)
        self.seen = 0
        self.untrained = 0
        self.preq = []  # (op, documented_agrees, p_chosen, reward) before each block's update
        self.blocks = []
        self.archive = Path(archive) if archive else None
        self.state = self.pack()

    def pack(self) -> str:
        return dump({"arm": "docs"}) if self.reader is None else self.reader.dump()

    def setup(self, bundle) -> None:
        if self.seen:
            raise RuntimeError("each run needs an empty memory")

    def config(self) -> dict:
        return {"method": self.name, "block_size": self.block_size, "arm": self.arm, "seed": self.seed, "actor": "retail-signal-v1"}

    def context(self, task, phase, window) -> str:
        return HEADER.lstrip("\n") + self.state

    def row_extra(self, task, phase, window) -> dict:
        return {"snapshot": fingerprint(self.state)}

    def update(self, results) -> None:
        results = list(results)
        if not self.learns or not 1 <= len(results) <= self.block_size:
            raise ValueError("bad update")
        before = fingerprint(self.state)
        frozen = self.reader
        batch, rows = [], []
        for r in results:
            ep = parse_record(r.instruction, r.reward, r.record)
            if ep.reward not in (0, 1):
                raise ValueError("not binary")
            today_s, hist = hist_from_steps(ep.steps)
            p, chosen = observe(r.instruction, today_s, hist)
            self.seen += 1
            if p.status != "ready" or chosen is None or chosen not in p.case.cands:
                self.untrained += 1
                continue
            prob = frozen.prob(p.case, chosen, p.key)
            self.preq.append((p.case.op, int(chosen == p.case.d0), prob, int(ep.reward)))
            batch.append((p.case, chosen, int(ep.reward), p.key))
            if self.archive:
                v = view_of(r.instruction, hist, p)
                v.update(chosen=chosen, p_chosen=round(prob, 6), reward=int(ep.reward), snapshot=before)
                rows.append(v)
        rd = Reader(self.reader.arm, self.reader.seed, self.reader.w, self.reader.n)
        for case, chosen, rew, key in batch:
            rd.update(case, chosen, rew, key)
        self.reader = Reader.load(rd.dump())  # the portable form is the state, bit for bit
        self.state = self.pack()
        if rows:
            with self.archive.open("a") as f:
                f.write("".join(dump(v) + "\n" for v in rows))
        self.blocks.append({"end": self.seen, "size": len(results), "trained": len(batch), "before": before, "after": fingerprint(self.state), "bytes": len(self.state)})


def auc(pairs) -> float | None:
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if not pos or not neg:
        return None
    gt = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return gt / (len(pos) * len(neg))


def logloss(pairs) -> float:
    eps = 1e-9
    return -sum(math.log(max(p, eps) if y else max(1 - p, eps)) for p, y in pairs) / max(1, len(pairs))
