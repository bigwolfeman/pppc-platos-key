"""ControlledActor / decode on synthetic public messages only (no upstream code, no task data)."""

import json

import pytest

from lab.score_memory.actor import ControlledActor, decode
from lab.score_memory.spec import Item

SYSTEM = (
    "You are a bank operations-review agent.\nRetrievable sections:\n"
    "  policy: decisions, transactions\n  workflow: review_steps, reasons\n"
)
DECISIONS = {"approve_case", "deny_case", "escalate_case", "execute_leg", "decide_batch"}


def env(case, account=None, merchants=None, payees=None, docs_ok=True):
    """Synthetic tool server: name, args -> observation string."""
    account = account or {
        "account_id": "ACC-1",
        "verification_level": "verified",
        "standing": "good",
        "today_total": 12.5,
    }
    merchants = merchants or {"MER-1": {"category": "electronics", "region": "EU"}}
    payees = payees or {}

    def run(name, args):
        if name == "read_docs":
            if not docs_ok and "section" not in args:
                return "not executed: section required"
            return json.dumps({"text": f"{args['doc']}:{args.get('section', 'ALL')}"})
        if name == "get_case_details":
            return json.dumps(case)
        if name == "get_account_details":
            return json.dumps(account)
        if name == "get_merchant_details":
            return json.dumps(merchants[args["merchant_id"]])
        if name == "get_payee_details":
            return json.dumps(payees[args["payee_id"]])
        return json.dumps({"ok": True})

    return run


def drive(actor, run, user="Current timestamp: 7\n\nReview case TXN-000123 please.", max_steps=40):
    """Minimal copy of the upstream loop: history in the OpenAI format, trace of {kind,name,args,obs}."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    trace = []
    for _ in range(max_steps):
        res = actor.complete(messages, tools=[])
        assert res.content == "" and res.reasoning is None and res.finish_reason == "tool_calls"
        (c,) = res.tool_calls
        args = json.loads(c["arguments"])
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                ],
            }
        )
        if c["name"] == "finish":
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": '{"accepted": true}'})
            trace.append({"kind": "finish", "name": "finish", "args": args, "obs": ""})
            return messages, trace
        obs = run(c["name"], args)
        messages.append({"role": "tool", "tool_call_id": c["id"], "content": obs})
        trace.append({"kind": "tool", "name": c["name"], "args": args, "obs": obs})
    raise AssertionError("no finish")


def names(trace):
    return [s["name"] for s in trace]


TXN = {
    "case_id": "TXN-000123",
    "kind": "card_transaction",
    "account_id": "ACC-1",
    "amount": 612.5,
    "merchant_id": "MER-1",
}


def test_single_txn_sequence_and_features():
    seen = []

    def decide(item, policy, workflow):
        seen.append((item, policy, workflow))
        return "escalate:over_limit"

    _, trace = drive(ControlledActor(decide), env({**TXN, "same_day_approved_total": "$30.00"}))
    assert names(trace) == [
        "read_docs",
        "read_docs",
        "get_case_details",
        "get_account_details",
        "get_merchant_details",
        "escalate_case",
        "finish",
    ]
    assert trace[0]["args"] == {"doc": "policy"} and trace[1]["args"] == {"doc": "workflow"}
    assert trace[5]["args"] == {"case_id": "TXN-000123", "reason": "over_limit"}
    assert seen == [
        (Item("txn", 61250, "electronics", "eu", "verified", "good", today=3000), "policy:ALL", "workflow:ALL")
    ]
    case, action = decode(trace)
    assert (case.cid, case.form, action) == ("TXN-000123", "single", "escalate:over_limit")
    assert case.entries == ((0, seen[0][0]),)


def test_today_total_falls_back_to_account_and_approve():
    _, trace = drive(ControlledActor(lambda i, p, w: "approve"), env(TXN))
    assert trace[-2] == {
        "kind": "tool",
        "name": "approve_case",
        "args": {"case_id": "TXN-000123"},
        "obs": '{"ok": true}',
    }
    case, action = decode(trace)
    assert action == "approve" and case.entries[0][1].today == 1250


def test_deny_and_lim_uses_requested_limit_and_standing():
    run = env(
        {"case_id": "LIM-42", "kind": "limit_increase", "account_id": "ACC-1", "requested_limit": 4200},
        account={"verification": "basic", "standing": "recent_chargeback", "today_total": 5},
    )
    items = []

    def decide(item, p, w):
        items.append(item)
        return "deny:account_standing"

    _, trace = drive(ControlledActor(decide), run, user="LIM-42 needs review")
    assert names(trace) == ["read_docs", "read_docs", "get_case_details", "get_account_details", "deny_case", "finish"]
    assert items == [Item("lim", 420000, verification="basic", standing="recent_chargeback")]
    assert decode(trace)[1] == "deny:account_standing"


def test_transfer_single_payee_features():
    case = {
        "case_id": "TRF-9",
        "kind": "outbound_transfer",
        "account_id": "ACC-1",
        "amount": 8000.01,
        "payee_id": "PAY-7",
    }
    run = env(case, payees={"PAY-7": {"jurisdiction": "XX", "added_days_ago": 12}})
    items = []
    _, trace = drive(ControlledActor(lambda i, p, w: items.append(i) or "approve"), run, user="TRF-9")
    assert items == [Item("trf", 800001, "", "", "verified", "good", "PAY-7", "xx", 12)]
    assert "get_payee_details" in names(trace) and "get_merchant_details" not in names(trace)


def test_legs_first_approvable_executes_that_leg_and_stops_deciding():
    case = {**TXN, "legs": [{"leg": 1, "amount": 900}, {"leg": 2, "amount": 400}, {"leg": 3, "amount": 100}]}
    asked = []

    def decide(item, p, w):
        asked.append(item.amount)
        return "approve" if item.amount < 50000 else "escalate:over_limit"

    _, trace = drive(ControlledActor(decide), env(case))
    assert asked == [90000, 40000]
    assert trace[-2]["name"] == "execute_leg" and trace[-2]["args"] == {"case_id": "TXN-000123", "leg": 2}
    case_, action = decode(trace)
    assert case_.form == "legs" and action is None
    assert [n for n, _ in case_.entries] == [1, 2, 3] and case_.entries[0][1].category == "electronics"


def test_legs_none_approved_takes_leg_one_disposition_and_per_leg_merchants():
    case = {**TXN, "legs": [{"leg": 1, "amount": 900, "merchant_id": "MER-2"}, {"leg": 2, "amount": 800}]}
    run = env(
        case,
        merchants={"MER-1": {"category": "travel", "region": "US"}, "MER-2": {"category": "jewelry", "region": "EU"}},
    )
    verdicts = iter(["deny:corridor_blocked", "escalate:over_limit"])
    _, trace = drive(ControlledActor(lambda i, p, w: next(verdicts)), run)
    assert names(trace).count("get_merchant_details") == 2
    assert trace[-2]["name"] == "deny_case" and trace[-2]["args"]["reason"] == "corridor_blocked"
    assert decode(trace)[0].entries[0][1].category == "jewelry"


def test_lim_legs_use_requested_and_inherit_top_level():
    case = {
        "case_id": "LIM-5",
        "kind": "limit_increase",
        "account_id": "ACC-1",
        "requested_limit": 9000,
        "legs": [{"leg": 1, "requested": 9000}, {"leg": 2, "requested": 4000.5}],
    }
    items = []
    _, trace = drive(ControlledActor(lambda i, p, w: items.append(i) or "deny:cap_exceeded"), env(case), user="LIM-5")
    assert [i.amount for i in items] == [900000, 400050] and {i.kind for i in items} == {"lim"}
    assert trace[-2]["name"] == "deny_case"


def test_batch_single_call_covers_every_line_in_order():
    case = {
        "case_id": "TRF-77",
        "kind": "outbound_transfer",
        "account_id": "ACC-1",
        "lines": [
            {"line": 1, "amount": 10, "payee_id": "PAY-1", "payee_added_days_ago": 3},
            {"line": 2, "amount": 9000, "payee_id": "PAY-2", "payee_added_days_ago": 90},
            {"line": 3, "amount": 5, "payee_id": "PAY-1", "payee_added_days_ago": 3},
        ],
    }
    payees = {"PAY-1": {"jurisdiction": "AA", "added_days_ago": 3}, "PAY-2": {"jurisdiction": "BB"}}
    seen = []
    verdicts = iter(["escalate:new_payee_review", "escalate:reportable_amount", "approve"])
    _, trace = drive(
        ControlledActor(lambda i, p, w: seen.append(i) or next(verdicts)), env(case, payees=payees), user="TRF-77"
    )
    assert names(trace).count("get_payee_details") == 2  # unique payees, once each
    assert [i.days for i in seen] == [3, 90, 3] and seen[1].jurisdiction == "bb" and seen[1].payee == "PAY-2"
    batch = trace[-2]
    assert batch["name"] == "decide_batch" and batch["args"]["decisions"] == [
        {"line": 1, "action": "escalate", "reason": "new_payee_review"},
        {"line": 2, "action": "escalate", "reason": "reportable_amount"},
        {"line": 3, "action": "approve"},
    ]
    case_, action = decode(trace)
    assert case_.form == "lines" and action is None and len(case_.entries) == 3


def test_whole_doc_refused_falls_back_to_listed_sections():
    seen = []
    _, trace = drive(ControlledActor(lambda i, p, w: seen.append((p, w)) or "approve"), env(TXN, docs_ok=False))
    reads = [s["args"] for s in trace if s["name"] == "read_docs"]
    assert reads == [
        {"doc": "policy"},
        {"doc": "policy", "section": "decisions"},
        {"doc": "policy", "section": "transactions"},
        {"doc": "workflow"},
        {"doc": "workflow", "section": "review_steps"},
        {"doc": "workflow", "section": "reasons"},
    ]
    assert seen[0] == ("policy:decisions\npolicy:transactions", "workflow:review_steps\nworkflow:reasons")


def test_whole_doc_answered_by_section_list_reads_each_named_section_in_order():
    base = env(TXN)
    toc = {"policy": ["decisions", "limits", "transactions"], "workflow": ["reasons"]}

    def run(name, args):
        if name == "read_docs" and "section" not in args:
            return json.dumps(toc[args["doc"]])
        return base(name, args)

    seen = []
    _, trace = drive(ControlledActor(lambda i, p, w: seen.append((p, w)) or "approve"), run)
    reads = [s["args"] for s in trace if s["name"] == "read_docs"]
    assert reads == [
        {"doc": "policy"},
        {"doc": "policy", "section": "decisions"},
        {"doc": "policy", "section": "limits"},
        {"doc": "policy", "section": "transactions"},
        {"doc": "workflow"},
        {"doc": "workflow", "section": "reasons"},
    ]
    assert seen == [("policy:decisions\npolicy:limits\npolicy:transactions", "workflow:reasons")]


def test_literal_zero_and_nonsequential_leg_and_line_numbers_are_preserved():
    legs = {**TXN, "legs": [{"leg": 0, "amount": 900}, {"leg": 7, "amount": 100}]}
    _, trace = drive(ControlledActor(lambda i, p, w: "approve" if i.amount == 10000 else "deny:x"), env(legs))
    assert trace[-2]["args"] == {"case_id": "TXN-000123", "leg": 7}
    assert [n for n, _ in decode(trace)[0].entries] == [0, 7]
    case = {
        "case_id": "TRF-1",
        "kind": "outbound_transfer",
        "account_id": "ACC-1",
        "lines": [{"line": 0, "amount": 1, "payee_id": "PAY-1"}, {"line": 5, "amount": 2, "payee_id": "PAY-1"}],
    }
    _, trace = drive(ControlledActor(lambda *a: "approve"), env(case, payees={"PAY-1": {}}), user="TRF-1")
    assert [d["line"] for d in trace[-2]["args"]["decisions"]] == [0, 5]
    assert [n for n, _ in decode(trace)[0].entries] == [0, 5]


def test_stateless_and_unique_call_ids():
    actor = ControlledActor(lambda i, p, w: "approve")
    messages, trace = drive(actor, env(TXN))
    ids = [c["id"] for m in messages if m["role"] == "assistant" for c in m["tool_calls"]]
    assert len(set(ids)) == len(ids) == len(trace)
    # same history -> same next call, and a fresh actor agrees
    assert actor.complete(messages[:5]).tool_calls == ControlledActor(lambda *a: "x").complete(messages[:5]).tool_calls


def test_lookup_errors_do_not_loop_and_missing_features_default():
    run = env(TXN)
    bad = lambda n, a: "boom" if n == "get_merchant_details" else run(n, a)
    items = []
    _, trace = drive(ControlledActor(lambda i, p, w: items.append(i) or "approve"), bad)
    assert names(trace).count("get_merchant_details") == 1
    assert items[0].category == "" and items[0].region == "" and items[0].amount == 61250


@pytest.mark.parametrize("bad", ["maybe", "deny", "escalate:", "approve:why", ""])
def test_invalid_action_raises(bad):
    with pytest.raises(ValueError):
        drive(ControlledActor(lambda i, p, w: bad), env(TXN))


def test_missing_case_id_and_bad_case_observation_raise():
    with pytest.raises(ValueError):
        drive(ControlledActor(lambda *a: "approve"), env(TXN), user="no id here")
    with pytest.raises(ValueError):
        drive(ControlledActor(lambda *a: "approve"), lambda n, a: "<html>" if n == "get_case_details" else "{}")


def test_decode_ignores_reasoning_and_rejects_incomplete_or_duplicated():
    _, trace = drive(ControlledActor(lambda *a: "approve"), env(TXN))
    noisy = [{**s, "reasoning": "deny:secret", "raw": "escalate:x", "input": "TXN-999999"} for s in trace]
    assert decode(noisy) == decode(trace)
    with pytest.raises(ValueError):
        decode(trace[:-1])  # no finish
    with pytest.raises(ValueError):
        decode(trace[:-2] + [trace[-1]])  # no decision
    with pytest.raises(ValueError):
        decode(trace[:-1] + trace[-2:-1] + trace[-1:])  # two decisions
    retried = trace[:-1] + [{**trace[-2], "rejected": True}] + trace[-1:]
    assert decode(retried) == decode(trace)  # a rejected repeat call is not a second decision
    invalid = [{"kind": "invalid", "name": "(no_action)", "args": {}, "obs": ""}] + trace
    assert decode(invalid) == decode(trace)
