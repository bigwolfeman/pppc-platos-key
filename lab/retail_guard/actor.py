"""Scripted actor for Retail L2: the L1 actor behind a thin L2 wrapper.

Same fixed competent tool order as the L1 actor. The wrapper adds only what the public L2 documents require and the L1
gates cannot see (no hidden information is read):

* exchange/modify shape: exactly one requested item in the order and one outside it, else the request is unsupported
  (finish refuse not_found for every arm, never trained on);
* documented decision for an exchange paid by gift card with a price increase: the public L2 policy says gift cards
  cannot fund exchange upcharges, refuse ``service_not_offered``. It applies after the earlier documented checks.
* the reader snapshot also carries kappa; arms are read with ``GuardReader``.

Pseudocode::

    plan2(msg, hist)  = L1 plan(msg, hist)
                        if status == ready and op in (exchange, modify) and not one-old-one-new: status = unparsed
                        if status == ready and op == exchange and pay == gift and price up and d0 in (act, insufficient_balance):
                            d0 = refuse:service_not_offered
    decide            = d0 for docs, GuardReader.choose(case) for a learner arm
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

from lab.retail_signal import actor as base
from lab.retail_signal.actor import FALLBACK, HEADER, history, next_action, snapshot_of
from lab.retail_signal.parse import today

from .reader import GuardReader

DECISIONS: dict = {}  # instruction -> set of decisions the actor issued (replay gate inside one process)
_READERS: dict = {}


def reader_of(text: str):
    r = _READERS.get(text)
    if r is None:
        state = json.loads(text)
        if state["arm"] == "docs":
            return None
        if len(_READERS) > 3:
            _READERS.clear()
        r = _READERS[text] = GuardReader(state["arm"], state["seed"], state["w"], state["n"], state["kappa"])
    return r


def plan2(instruction: str, today_s, hist: list):
    p = base.plan(instruction, today_s, hist)
    if p.status != "ready":
        return p
    case, req = p.case, p.request
    if case.op in ("exchange", "modify"):
        order = base._json(hist[2][2]) or {}
        ids = {i["item_id"] for i in order.get("items", [])}
        old = [i for i in req.items if i in ids]
        if len(old) != 1 or len(req.items) - len(old) != 1:
            return replace(p, status="unparsed", case=None)
    if case.op == "exchange":
        g = case.gate_dict()
        if g.get("pay") == "gift" and g.get("diff", "").startswith("up") and case.d0 in ("act", "refuse:insufficient_balance"):
            return replace(p, case=replace(case, d0="refuse:service_not_offered"))
    return p


class GuardActor:
    """Same shape as the benchmark's model client: content, reasoning, tool_calls, finish_reason."""

    def complete(self, messages: list, tools=None, **kw):
        system = messages[0]["content"]
        instruction = next(m["content"] for m in messages if m["role"] == "user")
        hist = history(messages)
        today_s = today(system)
        content = f"Today is {today_s}." if (not hist and today_s) else ""
        p = plan2(instruction, today_s, hist)
        if p.status in ("unparsed", "auth"):
            nxt = FALLBACK
        elif p.call is not None:
            nxt = p.call
        else:
            rd = reader_of(snapshot_of(system))
            choice = p.case.d0 if rd is None else rd.choose(p.case, p.key)
            DECISIONS.setdefault(instruction, set()).add(choice)
            nxt = next_action(p.case, choice, hist[p.base :])
        if nxt is None:
            raise RuntimeError("actor has nothing left to do")
        name, args = nxt
        call = {"id": f"call_{len(hist) + 1}", "name": name, "arguments": json.dumps(args)}
        return SimpleNamespace(content=content, reasoning=None, finish_reason="tool_calls", tool_calls=[call])


def observe(instruction: str, today_s, hist: list):
    """(Plan, chosen action) from a finished public record; (Plan, None) when unsupported. Never asks a reader."""
    p = plan2(instruction, today_s, hist)
    if p.status != "ready" or not hist or hist[-1][0] != "finish":
        return p, None
    rest = hist[p.base :]
    fin = hist[-1][1]
    if fin.get("decision") == "refuse":
        return p, f"refuse:{fin.get('reason')}"
    if p.case.act is not None and rest and rest[0][0] == p.case.act[0]:
        return p, "act"
    return p, None
