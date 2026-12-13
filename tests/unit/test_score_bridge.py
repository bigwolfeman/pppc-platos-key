"""Memory boundaries without a benchmark checkout, any labeled task or model API."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lab.score_memory.bridge import Method, apply, dump, public_steps, validate_trace
from lab.score_memory.spec import Item

POLICY = "A charge above its limit is escalated with reason over_limit."
WORKFLOW = "Reason codes: over_limit | daily_cap."


class Sentinel:
    def __getattribute__(self, name):
        raise AssertionError("forbidden: " + name)

    def __bool__(self):
        raise AssertionError("privileged conditioning")


def turn(i, reward, amount=15):
    instruction = f"Current timestamp: {i}\n\nReview TXN-111111."
    lines = ["INSTRUCTION: " + instruction, ""]
    steps = [
        ("read_docs", {"doc": "policy", "section": "transactions"}, POLICY),
        ("read_docs", {"doc": "workflow", "section": "reasons"}, WORKFLOW),
        (
            "get_case_details",
            {"case_id": "TXN-111111"},
            dump(
                {
                    "kind": "card_transaction",
                    "account_id": "ACC-000001",
                    "merchant_id": "MER-111",
                    "case_id": "TXN-111111",
                    "amount": amount,
                }
            ),
        ),
        ("get_account_details", {"account_id": "ACC-000001"}, dump({"verification": "basic", "standing": "good"})),
        ("get_merchant_details", {"merchant_id": "MER-111"}, dump({"category": "fixture", "region": "test"})),
        ("approve_case", {"case_id": "TXN-111111"}, "Case TXN-111111 approved"),
        ("finish", {}, ""),
    ]
    for j, (name, args, obs) in enumerate(steps, 1):
        lines.extend([f"[step {j}]", f"  action: {name}({dump(args)})"])
        if obs:
            lines.append("  observation: " + obs)
        lines.append("")
    lines.append(f"Score: {100 * reward}/100.")
    return SimpleNamespace(
        instruction=instruction, record="\n".join(lines), reward=reward, timestamp=i, task_id=Sentinel()
    )


@pytest.mark.parametrize("arm", ["rules", "nearest", "failures", "recent"])
def test_time_order_and_hidden_fields(arm):
    method = Method(arm)
    private = Sentinel()
    method.setup(private)
    assert method.context(private, private, private) == method.context(None, "test", 99)
    old = method.state
    with pytest.raises(ValueError):
        method.update([turn(1, 0), turn(3, 0)])
    assert method.history == [] and method.state == old
    method.update([turn(1, 0), turn(2, 1), turn(3, 0)])
    assert method.seen == 3 and len(method.history) == (2 if arm == "failures" else 3)
    assert method.context(private, private, private).endswith(method.state)
    assert "TXN-" not in method.state and "ACC-" not in method.state
    sample = Item("txn", 1500, category="fixture", region="test", standing="good", verification="basic")
    assert apply(method.state, sample, POLICY, WORKFLOW) == apply(
        dump(json.loads(method.state)), sample, POLICY, WORKFLOW
    )
    with pytest.raises(ValueError):
        method.update([turn(1, 0)])


def test_no_untrusted_credit():
    with pytest.raises(ValueError):
        Method("docs").update([turn(1, 1)])
    report = turn(1, 1)
    trace = public_steps(report)
    trace[2]["obs"] = "Error: incomplete observation"
    with pytest.raises(ValueError):
        validate_trace(trace)
    report.reward = 0
    with pytest.raises(ValueError):
        public_steps(report)
