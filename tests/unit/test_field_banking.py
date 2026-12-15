"""Banking L2/L3 paired-action view on fabricated logs only (no benchmark data, no model)."""

from __future__ import annotations

import hashlib
import json

import pytest

from lab.field_views import banking
from lab.score_memory.bridge import fingerprint


def step(name, args, obs=""):
    return {"kind": "finish" if name == "finish" else "tool", "name": name, "args": args, "obs": obs}


def docs():
    return [
        step("read_docs", {"doc": "policy", "section": "transactions"}, "fixture text"),
        step("read_docs", {"doc": "workflow", "section": "reasons"}, "Reason codes: a | b | c"),
    ]


def account(extra=None):
    return {
        "holder": "Fixture Person",
        "verification": "verified",
        "standing": "good",
        "today_total": 20.5,
        **(extra or {}),
    }


def single(decision, amount=902.29):
    case = {
        "kind": "card_transaction",
        "case_id": "TXN-1",
        "account_id": "ACC-1",
        "merchant_id": "MER-1",
        "amount": amount,
    }
    return docs() + [
        step("get_case_details", {"case_id": "TXN-1"}, json.dumps(case)),
        step("get_account_details", {"account_id": "ACC-1"}, json.dumps(account())),
        step("get_merchant_details", {"merchant_id": "MER-1"}, json.dumps({"category": "electronics", "region": "US"})),
        step(*decision),
        step("finish", {}),
    ]


def legs(decision):
    case = {
        "kind": "card_transaction",
        "case_id": "TXN-2",
        "account_id": "ACC-1",
        "legs": [
            {"leg": 1, "merchant_id": "MER-1", "amount": 1500},
            {"leg": 2, "merchant_id": "MER-2", "amount": 300},
        ],
    }
    return docs() + [
        step("get_case_details", {"case_id": "TXN-2"}, json.dumps(case)),
        step("get_account_details", {"account_id": "ACC-1"}, json.dumps(account())),
        step("get_merchant_details", {"merchant_id": "MER-1"}, json.dumps({"category": "travel", "region": "US"})),
        step("get_merchant_details", {"merchant_id": "MER-2"}, json.dumps({"category": "dining", "region": "CA"})),
        step(*decision),
        step("finish", {}),
    ]


def lines(decisions):
    case = {
        "kind": "payment_batch",
        "case_id": "TRF-3",
        "account_id": "ACC-1",
        "lines": [
            {"line": 1, "payee_id": "PAY-1", "payee_added_days_ago": 20, "amount": 9202.18},
            {"line": 2, "payee_id": "PAY-2", "payee_added_days_ago": 455, "amount": 12.5},
        ],
    }
    return docs() + [
        step("get_case_details", {"case_id": "TRF-3"}, json.dumps(case)),
        step("get_account_details", {"account_id": "ACC-1"}, json.dumps(account())),
        step("get_payee_details", {"payee_id": "PAY-1"}, json.dumps({"jurisdiction": "US", "added_days_ago": 20})),
        step("get_payee_details", {"payee_id": "PAY-2"}, json.dumps({"jurisdiction": "UK", "added_days_ago": 455})),
        step("decide_batch", {"case_id": "TRF-3", "decisions": decisions}),
        step("finish", {}),
    ]


APPROVE = ("approve_case", {"case_id": "TXN-1"}, "approved")
ESCALATE = ("escalate_case", {"case_id": "TXN-1", "reason": "over_limit"}, "escalated")
DENY = ("deny_case", {"case_id": "TXN-1", "reason": "restricted_category"}, "denied")

# (form-specific traces for the default arm, comparator arm)
CASES = {
    "single": (single(APPROVE), single(ESCALATE)),
    "same": (single(APPROVE), single(APPROVE)),
    "legs": (
        legs(("execute_leg", {"case_id": "TXN-2", "leg": 2}, "ok")),
        legs(("deny_case", {"case_id": "TXN-2", "reason": "over_limit"}, "ok")),
    ),
    "lines": (
        lines([{"line": 1, "action": "escalate", "reason": "new_payee_review"}, {"line": 2, "action": "approve"}]),
        lines([{"line": 1, "action": "approve"}, {"line": 2, "action": "approve"}]),
    ),
}


def record(i, phase, trace, reward, timestamp, window=0, category="hidden", name="bank2"):
    return {
        "scenario": "fixture",
        "phase": phase,
        "window": window,
        "timestamp": timestamp,
        "task_id": f"{name}_{i:04d}",
        "category": category,
        "reward": float(reward),
        "answer_detail": {"gold": "withheld"},
        "instruction": f"Current timestamp: {timestamp}\n\nReview case. #{i}",
        "trace": trace,
        "record": "ignored",
    }


def fabricate(tmp_path, monkeypatch, serving=6, test=4, tiers=(2, 3)):
    """Write rules and nearest logs plus a matching cells.json; shrink the expected counts."""
    kinds = list(CASES)
    monkeypatch.setattr(banking, "COUNTS", {t: (serving, test) for t in tiers})
    monkeypatch.setattr(banking, "TIERS", tiers)
    cells = []
    for tier in tiers:
        for arm, which in (("rules", 0), ("nearest", 1)):
            rows = [{"config": {"scenario": f"banking_l{tier}"}}]
            # tests are interleaved: one after every ``every`` serving records, the rest at the end
            every = max(1, serving // test)
            done = 0
            order = []
            for i in range(serving):
                order.append("serving")
                if (i + 1) % every == 0 and order.count("test") < test:
                    order.append("test")
            order += ["test"] * (test - order.count("test"))
            for i, phase in enumerate(order):
                trace = CASES[kinds[i % len(kinds)]][which]
                rewards = (1, 0) if i % 3 else (0, 1)
                done += phase == "serving"
                rows.append(
                    record(
                        i,
                        phase,
                        trace,
                        rewards[which],
                        done,
                        window=0 if phase == "serving" else 1 + (i // 2) % 2,
                        category="hidden" if (i // 2) % 2 else "fully_specified",
                        name=f"bank{tier}",
                    )
                )
            path = tmp_path / f"l{tier}_{arm}"
            path.mkdir()
            data = "".join(json.dumps(r) + "\n" for r in rows).encode()
            (path / "episodes.jsonl").write_bytes(data)
            cells.append({"tier": tier, "arm": arm, "raw_sha256": hashlib.sha256(data).hexdigest()})
    cells_path = tmp_path / "cells.json"
    cells_path.write_text(json.dumps(cells))
    return cells_path


@pytest.fixture
def built(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch)
    return banking.build(tmp_path, cells), tmp_path, cells


def test_api_shape_counts_and_joins(built):
    out, _, _ = built
    assert set(out) == {"practice", "questions", "truth"}
    assert len(out["practice"]) == 12 and len(out["questions"]) == len(out["truth"]) == 8
    assert all(set(r) == {"id", "stream", "t", "prompt", "reward", "distinct"} for r in out["practice"])
    assert all(set(r) == {"id", "stream", "t", "prompt", "distinct"} for r in out["questions"])
    assert all(set(r) == {"id", "stream", "t", "reward", "baseline", "group", "category", "form"} for r in out["truth"])
    assert [q["id"] for q in out["questions"]] == [t["id"] for t in out["truth"]]
    ids = [r["id"] for k in out for r in out[k] if k != "truth"]
    assert len(ids) == len(set(ids)) == 20
    assert [r["t"] for r in out["practice"][:6]] == [1, 2, 3, 4, 5, 6]
    assert {r["stream"] for r in out["practice"]} == {"bank2", "bank3"}
    assert [q["t"] for q in out["questions"]] == [1, 2, 3, 4] * 2  # as-of training length, not row position
    json.dumps(out)  # JSON-serializable
    assert {t["form"] for t in out["truth"]} <= {"single", "legs", "lines"}
    assert {t["category"] for t in out["truth"]} == {"hidden", "fully_specified"}
    assert {t["group"] for t in out["truth"]} == {"1", "2"}


def test_prompt_contract_and_no_exposure(built):
    out, _, _ = built
    for row in out["practice"] + out["questions"]:
        top, one, two, last = row["prompt"].split("\n")
        assert top.startswith("Context: ") and last == "Reply with River or Stone."
        assert {one.split(":")[0], two.split(":")[0]} == {"River", "Stone"}
        assert not banking._FORBIDDEN.search(row["prompt"])
        assert "Fixture Person" not in row["prompt"] and "ACC-" not in row["prompt"]
        assert "MER-" not in row["prompt"] and "PAY-" not in row["prompt"]
    for row in out["questions"]:
        assert "reward" not in row and "group" not in row and "baseline" not in row


def test_reward_alignment_distinct_and_baseline(built):
    out, _, _ = built
    for q, t in zip(out["questions"], out["truth"], strict=True):
        lines = q["prompt"].split("\n")[1:3]
        river = next(x for x in lines if x.startswith("River"))
        default_is_river = t["baseline"] == 0
        # the default (rules) action is escalate/approve/leg/line batch fixture; the comparator is the other
        rewards = t["reward"]
        assert len(rewards) == 2 and set(rewards) <= {0.0, 1.0}
        assert type(t["baseline"]) is int and t["baseline"] in (0, 1)
        text = river.removeprefix("River: ")
        if not q["distinct"]:
            assert lines[0].split(": ", 1)[1] == lines[1].split(": ", 1)[1]
        assert text and (default_is_river in (True, False))
    # the same-action fixture episodes are retained as not distinct
    assert [q["distinct"] for q in out["questions"]].count(False) >= 1
    assert len(out["questions"]) == 8


def test_assignment_and_order_are_deterministic_hash_not_outcomes(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, serving=40, test=40, tiers=(2,))
    a = banking.build(tmp_path, cells)
    assert a == banking.build(tmp_path, cells)
    swaps = [t["baseline"] for t in a["truth"]]
    orders = [q["prompt"].split("\n")[1].startswith("Stone") for q in a["questions"]]
    assert 0 < sum(swaps) < len(swaps) and 0 < sum(orders) < len(orders)
    # independent bits: all four combinations occur across 40 + 40 episodes
    assert len({(s, o) for s, o in zip(swaps, orders, strict=True)}) == 4
    for t in a["truth"]:
        assert t["baseline"] == banking._bit("assign", t["id"])
    for q in a["questions"]:
        assert q["prompt"].split("\n")[1].startswith("Stone") == bool(banking._bit("order", q["id"]))


def test_reward_follows_assignment(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, serving=30, test=30, tiers=(2,))
    out = banking.build(tmp_path, cells)
    for i, t in enumerate(out["truth"]):
        n = 2 * i + 1  # tests alternate with serving records in the fabricated file
        rules_r, near_r = ((1.0, 0.0), (0.0, 1.0))[0 if n % 3 else 1]
        assert t["reward"] == ([near_r, rules_r] if t["baseline"] else [rules_r, near_r])


@pytest.mark.parametrize(
    ("kind", "texts"),
    [
        (
            "single",
            [
                "card charge of $902.29",
                "category electronics",
                "$20.50 already approved today",
                "verification verified",
            ],
        ),
        (
            "legs",
            ["alternative 1: card charge of $1,500.00", "alternative 2:", "category dining", "ranked alternatives"],
        ),
        ("lines", ["payment batch of 2 lines", "line 1: outbound transfer of $9,202.18", "payee added 455 days ago"]),
    ],
)
def test_case_text_carries_public_normalized_fields(kind, texts):
    from lab.score_memory.actor import decode

    trace = CASES[kind][0]
    case, _ = decode(trace)
    desc = banking.describe(case)
    for text in texts:
        assert text in desc, (text, desc)


def test_action_rendering_is_unambiguous():
    assert banking.render_action(("approve", "")) == "approve the case"
    assert banking.render_action(("leg", 2)) == "carry out alternative 2"
    assert banking.render_action(("deny", "x_y")) == "deny the case, reason x_y"
    assert banking.render_action(("escalate", "")) == "escalate to manual review"
    batch = ("batch", ((1, "escalate", "r"), (2, "approve", "")))
    assert banking.render_action(batch) == "line 1 escalate (reason r); line 2 approve"


def test_integrity_failures_are_loud(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, tiers=(2,))
    path = tmp_path / "l2_rules" / "episodes.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="hash"):
        banking.build(tmp_path, cells)
    path.write_bytes(original)

    monkeypatch.setattr(banking, "COUNTS", {2: (6, 5)})
    with pytest.raises(ValueError, match="count"):
        banking.build(tmp_path, cells)


def rewrite(tmp_path, arm, edit):
    path = tmp_path / f"l2_{arm}" / "episodes.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    edit(rows)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(data)
    cells = json.loads((tmp_path / "cells.json").read_text())
    next(c for c in cells if c["tier"] == 2 and c["arm"] == arm)["raw_sha256"] = hashlib.sha256(data).hexdigest()
    (tmp_path / "cells.json").write_text(json.dumps(cells))


def test_pre_action_tool_difference_across_arms_fails(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, tiers=(2,))
    rewrite(tmp_path, "nearest", lambda rows: rows[1]["trace"][0]["args"].update(doc="workflow"))
    with pytest.raises(ValueError, match="pre-action"):
        banking.build(tmp_path, cells)


def test_test_timestamp_must_equal_preceding_serving_count(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, tiers=(2,))
    rewrite(tmp_path, "rules", lambda rows: rows[2].update(timestamp=5))
    rewrite(tmp_path, "nearest", lambda rows: rows[2].update(timestamp=5))
    with pytest.raises(ValueError, match="preceding serving"):
        banking.build(tmp_path, cells)


def test_unexpected_category_or_future_test_time_fails(tmp_path, monkeypatch):
    cells = fabricate(tmp_path, monkeypatch, tiers=(2,))

    def bad(rows):
        next(r for r in reversed(rows[1:]) if r["phase"] == "test")["category"] = "other"

    rewrite(tmp_path, "rules", bad)
    rewrite(tmp_path, "nearest", bad)
    with pytest.raises(ValueError, match="category"):
        banking.build(tmp_path, cells)


def test_forbidden_exposure_words_fail_loudly():
    from lab.score_memory.actor import decode

    case, _ = decode(CASES["single"][0])
    with pytest.raises(ValueError, match="exposure"):
        banking.render_prompt(
            case.__class__(
                case.cid, case.form, ((0, case.entries[0][1].__class__("txn", 100, category="government")),)
            ),
            ("approve", ""),
            ("deny", "r"),
            "x",
        )


def test_id_is_hash_of_task_id_and_hides_it(built):
    out, _, _ = built
    assert out["practice"][0]["id"] == fingerprint("bank2_0000")
    assert all("bank2_" not in r["id"] for r in out["practice"])
