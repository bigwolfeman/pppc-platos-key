"""Deterministic, stateless acting scaffold for simulated Banking. See PROTOCOL.md.

``ControlledActor.complete`` is a drop-in for the upstream model wrapper: each call re-derives the next
single tool call from the public message history alone (no hidden state, no feedback, no memory parsing).
Order: read policy, read workflow, get the case, get the account, every merchant/payee lookup the case
needs, exactly one decision for the case's form, ``finish``. Only the injected ``decide`` callback chooses
actions; it sees a normalized ``Item`` plus the policy and workflow text that ``read_docs`` returned.

``decode`` is the inverse: it rebuilds the ``Case`` from a completed public trace (upstream
``run_turns`` steps, using only ``kind``, ``name``, ``args`` and ``obs``).

Assumptions about observations (all JSON objects; unknown keys are ignored, missing ones default):
amounts are dollars (int, float or "$1,234.50" string) unless the key is ``*_cents``; they are
normalized to integer cents. Account: ``verification`` or ``verification_level``, ``standing``,
``today_total``. Merchant: ``category``, ``region``. Payee: ``jurisdiction``, ``added_days_ago``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from types import SimpleNamespace
from typing import Any

from .spec import Case, Item

Decide = Callable[[Item, str, str], str]

CASE_ID = re.compile(r"\b(?:TXN|LIM|TRF)-\d+\b")
_KINDS = {"card_transaction": "txn", "limit_increase": "lim", "outbound_transfer": "trf"}
_PREFIX_KIND = {"TXN": "txn", "LIM": "lim", "TRF": "trf"}
_DECISIONS = {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}
_LOOKUPS = {"get_account_details": "account_id", "get_merchant_details": "merchant_id", "get_payee_details": "payee_id"}
_WRAPPERS = ("case", "account", "merchant", "payee", "result", "data")
_DOC_TEXT_KEYS = ("content", "text", "body", "section_text")
_DOCS = ("policy", "workflow")
_FALLBACK_SECTIONS = {
    "policy": ("decisions", "case_forms", "transactions", "limits", "transfers", "accounts"),
    "workflow": ("review_steps", "reasons"),
}


# ---------------------------------------------------------------- parsing helpers
def _obj(obs: Any) -> dict | None:
    """Observation -> JSON object, or None (not JSON, not an object, or an error payload)."""
    if isinstance(obs, dict):
        data = obs
    else:
        try:
            data = json.loads(obs)
        except (TypeError, ValueError):
            return None
    if not isinstance(data, dict):
        return None
    for key in _WRAPPERS:
        if len(data) == 1 and isinstance(data.get(key), dict):
            data = data[key]
            break
    return None if "error" in data and len(data) <= 2 else data


def _cents(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        text = value.replace("$", "").replace(",", "").strip() if isinstance(value, str) else str(value)
        return int((Decimal(text) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return None


def _amount(*sources: dict, keys: tuple[str, ...]) -> int:
    """Cents from the first present key, searching sources in priority order (leg before top level)."""
    for src in sources:
        for key in keys:
            if key in src:
                out = _cents(src[key])
                if out is not None:
                    return out
            if f"{key}_cents" in src and isinstance(src[f"{key}_cents"], (int, float)):
                return int(src[f"{key}_cents"])
    return 0


def _first(*sources: dict, keys: tuple[str, ...]) -> Any:
    for src in sources:
        for key in keys:
            if src.get(key) is not None:
                return src[key]
    return None


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip().lower()


def _int(value: Any) -> int | None:
    try:
        return None if value is None or isinstance(value, bool) else int(float(value))
    except (TypeError, ValueError):
        return None


def _doc_text(obs: Any) -> str:
    if not isinstance(obs, str):
        obs = json.dumps(obs)
    try:
        data = json.loads(obs)
    except ValueError:
        return obs.strip()
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, dict):
        for key in _DOC_TEXT_KEYS:
            if isinstance(data.get(key), str):
                return data[key].strip()
    return obs.strip()


def _section_list(obs: Any) -> list[str] | None:
    """The section names when read_docs(doc) answered with a JSON list of names instead of the text."""
    try:
        data = json.loads(obs)
    except (TypeError, ValueError):
        return None
    if isinstance(data, list) and data and all(isinstance(x, str) and x.strip() for x in data):
        return [x.strip() for x in data]
    return None


def _doc_ok(obs: Any) -> bool:
    if not isinstance(obs, str) or not obs.strip() or obs.lstrip().lower().startswith(("not executed", "error")):
        return False
    try:
        data = json.loads(obs)
    except ValueError:
        return True
    return not (isinstance(data, dict) and "error" in data)


def _kind(case: dict, cid: str) -> str:
    return _KINDS.get(_text(case.get("kind")), _PREFIX_KIND.get(cid.split("-")[0], "txn"))


def _parts(case: dict) -> tuple[str, list[tuple[int, dict]]]:
    """(form, [(number, part dict)]) with ranked legs / payment lines in listed order."""
    for key, form in (("lines", "lines"), ("legs", "legs")):
        raw = case.get(key)
        if isinstance(raw, list) and raw and all(isinstance(p, dict) for p in raw):
            parts = []
            for n, p in enumerate(raw, 1):
                num = _int(p.get("line" if form == "lines" else "leg"))
                parts.append((n if num is None else num, p))
            return form, sorted(parts, key=lambda t: t[0]) if form == "legs" else parts
    return "single", [(0, {})]


def needed_lookups(case: dict, cid: str) -> list[tuple[str, str]]:
    """Public lookups the case calls for, in a fixed order: accounts, then merchants or payees."""
    kind = _kind(case, cid)
    _, parts = _parts(case)
    wanted = [("get_account_details", "account_id")]
    if kind != "lim":
        wanted.append(("get_merchant_details", "merchant_id") if kind == "txn" else ("get_payee_details", "payee_id"))
    out: list[tuple[str, str]] = []
    for tool, key in wanted:
        for _, part in parts:
            ident = _first(part, case, keys=(key,))
            if isinstance(ident, str) and ident and (tool, ident) not in out:
                out.append((tool, ident))
    return out


def build_case(cid: str, case: dict, looked: dict[tuple[str, str], dict | None]) -> Case:
    """Normalize a case observation plus looked-up records into the spec's Case. IDs never leave here,
    except the payee id of a transfer."""
    kind = _kind(case, cid)
    form, parts = _parts(case)
    amount_keys = ("requested_limit", "requested", "amount") if kind == "lim" else ("amount",)
    entries = []
    for num, part in parts:
        acct = looked.get(("get_account_details", str(_first(part, case, keys=("account_id",)))), None) or {}
        item = {
            "kind": kind,
            "amount": _amount(part, case, keys=amount_keys),
            "verification": _text(_first(acct, keys=("verification", "verification_level"))),
            "standing": _text(acct.get("standing")),
        }
        if kind == "txn":
            mer = looked.get(("get_merchant_details", str(_first(part, case, keys=("merchant_id",)))), None) or {}
            today = _amount(part, case, keys=("same_day_approved_total",))
            if not any("same_day_approved_total" in s for s in (part, case)):
                today = _amount(acct, keys=("today_total",))
            item.update(category=_text(mer.get("category")), region=_text(mer.get("region")), today=today)
        elif kind == "trf":
            pid = _first(part, case, keys=("payee_id",))
            pay = looked.get(("get_payee_details", str(pid)), None) or {}
            days = _int(_first(part, pay, keys=("payee_added_days_ago", "added_days_ago")))
            item.update(
                payee="" if pid is None else str(pid),
                jurisdiction=_text(pay.get("jurisdiction")),
                days=-1 if days is None else days,
            )
        entries.append((num, Item(**item)))
    return Case(cid, form, tuple(entries))


# ---------------------------------------------------------------- history -> calls
def _calls(messages: list[dict]) -> list[tuple[str, dict, str | None]]:
    """(name, args, observation) per tool call in the history. Observation is None when unanswered."""
    answers = {m.get("tool_call_id"): m.get("content") for m in messages if m.get("role") == "tool"}
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or c
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            out.append((fn.get("name"), args if isinstance(args, dict) else {}, answers.get(c.get("id"))))
    return out


def _sections(messages: list[dict], doc: str) -> tuple[str, ...]:
    for m in messages:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            hit = re.search(rf"^\s*{doc}:\s*([a-z_, ]+)$", m["content"], re.MULTILINE)
            if hit:
                return tuple(s.strip() for s in hit.group(1).split(",") if s.strip())
    return _FALLBACK_SECTIONS[doc]


def _read_docs(messages: list[dict], calls: list) -> tuple[dict[str, str], tuple[str, dict] | None]:
    """Document texts gathered so far, and the next read_docs call if one is still needed."""
    docs: dict[str, str] = {}
    for doc in _DOCS:
        mine = [(a, o) for n, a, o in calls if n == "read_docs" and a.get("doc") == doc]
        whole = [o for a, o in mine if "section" not in a]
        if not whole:
            return docs, ("read_docs", {"doc": doc})
        names = _section_list(whole[0])
        if names is None and _doc_ok(whole[0]):
            docs[doc] = _doc_text(whole[0])
            continue
        done = {a["section"]: o for a, o in mine if "section" in a}
        for sec in names if names is not None else _sections(messages, doc):
            if sec not in done:
                return docs, ("read_docs", {"doc": doc, "section": sec})
        docs[doc] = "\n".join(_doc_text(done[sec]) for sec in done if _doc_ok(done[sec]))
    return docs, None


def _action(text: str) -> tuple[str, str]:
    verb, _, reason = str(text).strip().partition(":")
    verb, reason = verb.strip().lower(), reason.strip()
    if verb == "approve" and not reason:
        return "approve", ""
    if verb in ("deny", "escalate") and reason:
        return verb, reason
    raise ValueError(f"decide() must return approve, deny:<reason> or escalate:<reason>, got {text!r}")


def _decision_call(cid: str, case: Case, decide: Decide, docs: dict[str, str]) -> tuple[str, dict]:
    policy, workflow = docs.get("policy", ""), docs.get("workflow", "")
    if case.form == "single":
        verb, reason = _action(decide(case.entries[0][1], policy, workflow))
        return (verb + "_case", {"case_id": cid} if verb == "approve" else {"case_id": cid, "reason": reason})
    if case.form == "lines":
        rows = []
        for num, item in case.entries:
            verb, reason = _action(decide(item, policy, workflow))
            rows.append({"line": num, "action": verb, **({"reason": reason} if reason else {})})
        return "decide_batch", {"case_id": cid, "decisions": rows}
    first = None
    for num, item in case.entries:  # ranked: first automatically approvable alternative wins
        verb, reason = _action(decide(item, policy, workflow))
        if verb == "approve":
            return "execute_leg", {"case_id": cid, "leg": num}
        first = first or (verb, reason)
    assert first is not None
    return first[0] + "_case", {"case_id": cid, "reason": first[1]}  # no leg approved: leg 1's disposition


class ControlledActor:
    """Stateless scripted model: ``complete(messages, tools=None, **kw)`` like the upstream wrapper."""

    def __init__(self, decide: Decide):
        self.decide = decide

    def next_call(self, messages: list[dict]) -> tuple[str, dict]:
        calls = _calls(messages)
        docs, pending = _read_docs(messages, calls)
        if pending:
            return pending
        cid = next(
            (
                m
                for msg in messages
                if msg.get("role") == "user" and isinstance(msg.get("content"), str)
                for m in CASE_ID.findall(msg["content"])
            ),
            None,
        )
        if cid is None:
            raise ValueError("no TXN-/LIM-/TRF- case id in the user message")
        if not any(n == "get_case_details" for n, _, _ in calls):
            return "get_case_details", {"case_id": cid}
        if any(n in _DECISIONS for n, _, _ in calls):
            return "finish", {}
        obs = next(o for n, _, o in calls if n == "get_case_details")
        case_obj = _obj(obs)
        if case_obj is None:
            raise ValueError(f"unusable get_case_details observation: {str(obs)[:120]!r}")
        looked = {(n, a.get(_LOOKUPS[n])): _obj(o) for n, a, o in calls if n in _LOOKUPS}
        for tool, ident in needed_lookups(case_obj, cid):
            if (tool, ident) not in looked:
                return tool, {_LOOKUPS[tool]: ident}
        return _decision_call(cid, build_case(cid, case_obj, looked), self.decide, docs)

    def complete(self, messages: list[dict], tools: list | None = None, **kw: Any) -> SimpleNamespace:
        name, args = self.next_call(messages)
        n = sum(len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant")
        call = {"id": f"call_{n + 1}", "name": name, "arguments": json.dumps(args)}
        return SimpleNamespace(content="", reasoning=None, finish_reason="tool_calls", tool_calls=[call])


# ---------------------------------------------------------------- trace -> case
def decode(trace: list[dict]) -> tuple[Case, str | None]:
    """Rebuild (Case, action) from a completed public trace of upstream ``run_turns`` steps.

    Reads only kind, name, args and obs of accepted tool steps. Raises ValueError unless the trace
    contains a case lookup, exactly one decision call and a finish. The action is returned for a
    singleton (``approve`` / ``deny:reason`` / ``escalate:reason``) and None for legs or batches.
    """
    steps = [s for s in trace if s.get("kind") in ("tool", "finish") and not s.get("rejected")]
    if not any(s["kind"] == "finish" for s in steps):
        raise ValueError("trace is not complete: no finish")
    tools = [s for s in steps if s["kind"] == "tool"]
    decisions = [s for s in tools if s.get("name") in _DECISIONS]
    if len(decisions) != 1:
        raise ValueError(f"expected exactly one decision call, found {len(decisions)}")
    head = next((s for s in tools if s.get("name") == "get_case_details"), None)
    case_obj = _obj(head.get("obs")) if head else None
    if case_obj is None:
        raise ValueError("trace has no usable get_case_details observation")
    cid = str((head.get("args") or {}).get("case_id", ""))
    looked = {
        (s["name"], (s.get("args") or {}).get(_LOOKUPS[s["name"]])): _obj(s.get("obs"))
        for s in tools
        if s.get("name") in _LOOKUPS
    }
    case = build_case(cid, case_obj, looked)
    call, args = decisions[0]["name"], decisions[0].get("args") or {}
    if case.form != "single":
        return case, None
    if call == "approve_case":
        return case, "approve"
    if call in ("deny_case", "escalate_case"):
        return case, f"{call.split('_')[0]}:{args.get('reason', '')}"
    raise ValueError(f"{call} does not settle a single request")
