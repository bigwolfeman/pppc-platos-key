"""Scripted acting agent for ServeLearnBench Retail: a stateless function of the public message history.

It issues one public tool call per turn in a fixed competent order, like a careful human agent following the public
workflow, then either performs the requested write or refuses with a code, then ``finish``. Every decision is a pure
function of (system prompt, instruction, earlier tool results). The only learned input is the reader snapshot that the
method appends to the system prompt, so any decision can be replayed from a logged record.

Pseudocode::

    1 find_user_id_by_name_zip -> 2 get_user_details -> 3 get_order_details -> 4 get_product_details (item products)
    -> 5 read_docs(policy, section of the operation) -> 6 read_docs(workflow, refusals)
    -> 7 case = build_case(...); choice = d0 (docs) or Reader.choose (typed/local/shuffled)
         act -> the write tool;  refuse:code -> finish(refuse, code)        -> 8 finish()
    unparsed request or failed authentication -> finish(refuse, not_found), never trained on (reported as coverage)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

from .gates import Case, build_case
from .parse import Request, parse_request, strip_timestamp, tier_limits, today, windows
from .reader import Reader

HEADER = "\n[retail-signal reader snapshot]\n"
SECTION = {"cancel": "cancellation", "return": "returns", "exchange": "exchanges", "modify": "modifications"}
FALLBACK = ("finish", {"decision": "refuse", "reason": "not_found"})


def snapshot_of(system_text: str) -> str:
    if HEADER not in system_text:
        raise ValueError("no reader snapshot in system prompt")
    return system_text.rsplit(HEADER, 1)[1].strip()


_READERS: dict = {}


def reader_of(text: str):
    r = _READERS.get(text)
    if r is None:
        state = json.loads(text)
        if state["arm"] == "docs":
            return None
        if len(_READERS) > 3:
            _READERS.clear()
        r = _READERS[text] = Reader(state["arm"], state["seed"], state["w"], state["n"])
    return r


def history(messages: list) -> list:
    """[(name, args, observation or None)] of the tool calls already made, in order."""
    out, slot = [], {}
    for m in messages:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                slot[c["id"]] = len(out)
                out.append([c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"), None])
        elif m.get("role") == "tool" and m.get("tool_call_id") in slot:
            out[slot[m["tool_call_id"]]][2] = m["content"]
    return [tuple(x) for x in out]


def _json(obs):
    try:
        v = json.loads(obs)
        return v if isinstance(v, dict) else None
    except (TypeError, ValueError):
        return None


@dataclass
class Plan:
    call: tuple | None = None  # next information-gathering call
    status: str = "gathering"  # gathering | unparsed | auth | ready
    case: Case | None = None
    request: Request | None = None
    key: str = ""
    base: int = 0  # number of history entries before the write/finish phase


def plan(instruction: str, today_s: str | None, hist: list) -> Plan:
    key = strip_timestamp(instruction)
    req = parse_request(instruction)
    if req is None:
        return Plan(status="unparsed", key=key)
    if not hist:
        return Plan(call=("find_user_id_by_name_zip", {"first_name": req.first, "last_name": req.last, "zip": req.zip}), request=req, key=key)
    uid = hist[0][2]
    if uid is None or uid.startswith("Error") or not uid.strip():
        return Plan(status="auth", request=req, key=key)
    if len(hist) == 1:
        return Plan(call=("get_user_details", {"user_id": uid.strip().strip('"')}), request=req, key=key)
    if len(hist) == 2:
        return Plan(call=("get_order_details", {"order_id": req.order_id}), request=req, key=key)
    user, order = _json(hist[1][2]), _json(hist[2][2])
    by_item = {i["item_id"]: i["product_id"] for i in (order or {}).get("items", [])}
    prods = list(dict.fromkeys(by_item[i] for i in req.items if i in by_item))
    base = 3 + len(prods)
    if len(hist) < base:
        return Plan(call=("get_product_details", {"product_id": prods[len(hist) - 3]}), request=req, key=key)
    status = (order or {}).get("status")
    op = req.op if req.op != "swap" else ("modify" if status == "pending" else "exchange")
    if len(hist) == base:
        return Plan(call=("read_docs", {"doc": "policy", "section": SECTION[op]}), request=req, key=key)
    if len(hist) == base + 1:
        return Plan(call=("read_docs", {"doc": "workflow", "section": "refusals"}), request=req, key=key)
    products = {p: o for p, h in zip(prods, hist[3:base]) if (o := _json(h[2]))}
    ptext = hist[base][2] or ""
    case = build_case(req, user, order, products, windows(ptext), tier_limits(ptext), today_s)
    return Plan(status="ready", case=case, request=req, key=key, base=base + 2)


def next_action(case: Case, choice: str, rest: list):
    """The write/finish call following the decision, given the calls already made after the decision point."""
    if choice == "act" and case.act is not None:
        if not rest:
            return case.act
        obs = rest[0][2] or ""
        if obs.startswith("Error"):
            code = case.d0.split(":", 1)[1] if case.d0 != "act" else "invalid_status"
            return ("finish", {"decision": "refuse", "reason": code}) if len(rest) == 1 else None
        return ("finish", {}) if len(rest) == 1 else None
    if choice == "act":
        choice = case.d0 if case.d0 != "act" else "refuse:not_found"
    code = choice.split(":", 1)[1]
    return ("finish", {"decision": "refuse", "reason": code}) if not rest else None


class Actor:
    """``complete`` has the shape of the benchmark's model client: content, reasoning, tool_calls, finish_reason."""

    def complete(self, messages: list, tools=None, **kw):
        system = messages[0]["content"]
        instruction = next(m["content"] for m in messages if m["role"] == "user")
        hist = history(messages)
        content = ""
        today_s = today(system)
        if not hist:
            content = f"Today is {today_s}." if today_s else ""
        p = plan(instruction, today_s, hist)
        if p.status in ("unparsed", "auth"):
            nxt = FALLBACK
        elif p.call is not None:
            nxt = p.call
        else:
            rd = reader_of(snapshot_of(system))
            choice = p.case.d0 if rd is None else rd.choose(p.case, p.key)
            nxt = next_action(p.case, choice, hist[p.base :])
        if nxt is None:
            raise RuntimeError("actor has nothing left to do")
        name, args = nxt
        call = {"id": f"call_{len(hist) + 1}", "name": name, "arguments": json.dumps(args)}
        return SimpleNamespace(content=content, reasoning=None, finish_reason="tool_calls", tool_calls=[call])


def observe(instruction: str, today_s: str | None, hist: list):
    """What a finished episode shows, from public data only: (Plan, chosen action) or (Plan, None) when unsupported.

    The learner uses this on logged records. It never asks a reader what to do; it reads the calls that were made.
    """
    p = plan(instruction, today_s, hist)
    if p.status != "ready" or not hist or hist[-1][0] != "finish":
        return p, None
    rest = hist[p.base :]
    fin = hist[-1][1]
    if fin.get("decision") == "refuse":
        return p, f"refuse:{fin.get('reason')}"
    if p.case.act is not None and rest and rest[0][0] == p.case.act[0]:
        return p, "act"
    return p, None
