"""documented / codes / nearest on synthetic policy text (numbers differ from any real tier)."""

import pytest

from lab.score_memory.reference import codes, distance, documented, nearest
from lab.score_memory.spec import Example, Item

L1 = """## decisions
Every case receives exactly one decision. Deny and escalate must cite a reason code.

## transactions
Card transactions are checked against the category instant-approve limits: electronics $250.50. Categories without a listed limit have no amount restriction. A transaction above its limit is escalated with reason over_limit. No category is restricted by merchant region.

## limits
A limit-increase request from an account with a recent chargeback is denied with reason account_standing, whatever the amount. Otherwise the request is approved when the requested limit is within the approvable cap of $3000.00; above the cap, deny with reason cap_exceeded.

## transfers
Outbound transfers are screened against the restricted-payee roster (entries are not published) and against the reporting threshold of $6000.00. A transfer to a restricted payee is denied with reason restricted_payee; a transfer above the threshold is escalated with reason reportable_amount.
"""
L2 = (
    L1.replace("electronics $250.50.", "electronics $250.50, travel $1,200.00.")
    .replace(
        "Outbound transfers are screened against the restricted-payee roster (entries are not published) and against",
        "Outbound transfers to payees added within the last 14 days must be escalated for review with reason new_payee_review. "
        "All transfers are additionally screened against",
    )
    .replace(
        "A transfer to a restricted payee is denied with reason restricted_payee; a transfer above the threshold is escalated "
        "with reason reportable_amount.",
        "a transfer above the threshold is escalated with reason reportable_amount. "
        "If both transfer checks apply, use new_payee_review.",
    )
)
L3 = L2.replace("use new_payee_review", "use reportable_amount")
WF = (
    "## reasons\nReason codes: corridor_blocked | over_limit | account_standing | cap_exceeded | reportable_amount. "
    "corridor_blocked: this corridor is closed. over_limit: the amount exceeds the limit."
)


def txn(amount, category="electronics", **kw):
    return Item("txn", amount, category=category, **kw)


def lim(amount, standing="good"):
    return Item("lim", amount, standing=standing)


def trf(amount, days=-1, payee="P1"):
    return Item("trf", amount, payee=payee, days=days)


def test_codes_from_reason_line_and_fallback():
    assert codes(WF) == ("corridor_blocked", "over_limit", "account_standing", "cap_exceeded", "reportable_amount")
    assert codes("a_b: x. c_d: y. a_b: z") == ("a_b", "c_d")
    assert codes("nothing here") == ()


@pytest.mark.parametrize("policy", [L1, L2, L3])
def test_transaction_tiers(policy):
    assert documented(txn(25050), policy, WF) == "approve"  # at the limit is within it
    assert documented(txn(25051), policy, WF) == "escalate:over_limit"
    assert documented(txn(99999999, "groceries"), policy, WF) == "approve"  # no listed limit
    assert documented(txn(25051, " Electronics "), policy, WF) == "escalate:over_limit"
    assert documented(txn(25051, region="anywhere", standing="chargeback"), policy, WF) == "escalate:over_limit"


def test_second_category_only_when_listed():
    assert documented(txn(120001, "travel"), L2, WF) == "escalate:over_limit"
    assert documented(txn(120000, "travel"), L2, WF) == "approve"
    assert documented(txn(120001, "travel"), L1, WF) == "approve"  # L1 text lists no travel limit


@pytest.mark.parametrize("policy", [L1, L2, L3])
def test_limit_requests(policy):
    assert documented(lim(300000), policy, WF) == "approve"
    assert documented(lim(300001), policy, WF) == "deny:cap_exceeded"
    assert documented(lim(100, "recent chargeback"), policy, WF) == "deny:account_standing"
    assert documented(lim(999999, "chargeback"), policy, WF) == "deny:account_standing"  # standing wins
    assert documented(lim(300001, "good"), policy, WF) == "deny:cap_exceeded"


def test_l1_transfers_have_no_invented_roster_or_new_payee_rule():
    assert documented(trf(600000), L1, WF) == "approve"
    assert documented(trf(600001), L1, WF) == "escalate:reportable_amount"
    assert documented(trf(100, days=1, payee="anyone"), L1, WF) == "approve"


def test_new_payee_window_and_both_checks():
    assert documented(trf(100, days=14), L2, WF) == "escalate:new_payee_review"
    assert documented(trf(100, days=15), L2, WF) == "approve"
    assert documented(trf(100, days=0), L2, WF) == "escalate:new_payee_review"
    assert documented(trf(100, days=-1), L2, WF) == "approve"  # no visible age
    assert documented(trf(600001, days=-1), L2, WF) == "escalate:reportable_amount"
    assert documented(trf(600001, days=3), L2, WF) == "escalate:new_payee_review"  # both: L2 says new_payee_review
    assert documented(trf(600001, days=3), L3, WF) == "escalate:reportable_amount"  # numbers/choice from the text


def test_numbers_come_from_text_and_headings_are_optional():
    custom = (
        "Card transactions are checked against the category instant-approve limits: jewelry $90.00, gift cards $40.00. "
        "A transaction above its limit is denied with reason too_much. "
        "Otherwise the request is approved when the requested limit is within the approvable cap of $12.00; "
        "above the cap, escalate with reason big. "
        "Outbound transfers to payees added within the last 7 days must be denied with reason fresh. "
        "A transfer above the threshold is escalated with reason loud. The reporting threshold of $1.25."
    )
    assert documented(txn(9001, "jewelry"), custom, "") == "deny:too_much"
    assert documented(txn(9000, "jewelry"), custom, "") == "approve"
    assert documented(txn(4001, "Gift Cards"), custom, "") == "deny:too_much"  # name normalization
    assert documented(lim(1201), custom, "") == "escalate:big"
    assert documented(trf(10, days=7), custom, "") == "deny:fresh"
    assert documented(trf(126), custom, "") == "escalate:loud"
    assert documented(trf(125), custom, "") == "approve"
    assert documented(Item("txn", 10**9, category="dining"), "no rules", "") == "approve"
    assert documented(Item("other", 5), L3, WF) == "approve"


def test_documented_ignores_unstated_symbols():
    for bad in ("basic", "verified", "weird"):
        assert documented(txn(100, verification=bad, region="x", today=10**8), L3, WF) == "approve"
    assert documented(trf(1, payee="restricted", days=-1), L3, WF) == "approve"


# ------------------------------------------------------------------ nearest
def ex(item, action, reward, ts):
    return Example(item, action, reward, ts)


def test_nearest_empty_or_other_kind_returns_default():
    assert nearest([], txn(100), "approve", ("over_limit",)) == "approve"
    other = [ex(lim(100), "deny:cap_exceeded", 1, 1)]
    assert nearest(other, txn(100), "approve", ("over_limit",)) == "approve"


def test_nearest_keeps_default_when_history_agrees_or_is_silent_on_ties():
    hist = [ex(txn(100 * i), "approve", 1, i) for i in range(1, 6)]
    assert nearest(hist, txn(300), "approve", ("over_limit",)) == "approve"
    assert nearest(hist, txn(300), "escalate:over_limit", ("over_limit",)) == "approve"  # positives contradict default


def test_nearest_positive_and_negative_evidence_flip_default():
    near = [ex(txn(40000), "escalate:over_limit", 1, i) for i in range(3)]
    far = [ex(txn(100, "groceries"), "approve", 1, 9)]
    assert nearest(near + far, txn(40100), "approve", ("over_limit",)) == "escalate:over_limit"
    miss = [ex(txn(40000), "approve", 0, i) for i in range(3)]
    got = nearest(miss, txn(40000), "approve", ("over_limit", "daily_cap"))
    assert got != "approve" and got.split(":")[0] in {"deny", "escalate"}


def test_nearest_negative_only_prefers_data_backed_untried_action_then_lexicographic():
    hist = [
        ex(txn(40000), "approve", 0, 1),
        ex(txn(40000), "approve", 0, 2),
        ex(txn(100, "groceries"), "deny:corridor_blocked", 1, 3),  # far, but a score-1 observation
    ]
    reasons = ("over_limit", "corridor_blocked")
    # nothing else observed near the item: untried actions tie on loss; the global win count decides
    assert nearest(hist, txn(40000), "approve", reasons) == "deny:corridor_blocked"
    assert nearest(hist[:2], txn(40000), "approve", reasons) == "deny:corridor_blocked"  # alphabetical
    assert nearest(hist[:2], txn(40000), "approve", ("zz", "aa")) == "deny:aa"


def test_nearest_uses_only_five_nearest_and_distance_order():
    close = [ex(txn(10000), "escalate:over_limit", 1, i) for i in range(5)]
    farther = [ex(txn(10000, "groceries"), "approve", 1, 10 + i) for i in range(20)]
    assert nearest(farther + close, txn(10000), "approve", ("over_limit",)) == "escalate:over_limit"
    # six matching misses: only five are considered, and the order of history is irrelevant
    hist = close + [ex(txn(10000), "escalate:over_limit", 0, 99)]
    assert nearest(hist, txn(10000), "approve", ("over_limit",)) == nearest(
        hist[::-1], txn(10000), "approve", ("over_limit",)
    )


def test_nearest_is_same_kind_only_and_not_swayed_by_other_kinds():
    hist = [ex(lim(100), "deny:cap_exceeded", 1, i) for i in range(5)] + [ex(trf(100), "approve", 1, 7)]
    assert nearest(hist, trf(100), "escalate:reportable_amount", ("reportable_amount",)) == "approve"


def test_nearest_payee_and_days_features_separate_neighbors():
    hist = [ex(trf(100, days=3, payee="X"), "escalate:new_payee_review", 1, i) for i in range(3)] + [
        ex(trf(100, days=-1, payee="Y"), "approve", 1, 10 + i) for i in range(3)
    ]
    assert nearest(hist, trf(100, days=2, payee="X"), "approve", ()) == "escalate:new_payee_review"
    assert nearest(hist, trf(100, days=-1, payee="Y"), "escalate:new_payee_review", ()) == "approve"
    # one observation each: loss ties, so the default is kept
    assert nearest(hist[2:4], trf(100, days=2, payee="X"), "approve", ()) == "approve"


def test_nearest_tie_breaks_deterministic_and_prefers_default_on_equal_loss():
    # one positive default-agreeing and one positive disagreeing observation at identical distance: loss ties
    a = ex(txn(100), "approve", 1, 1)
    b = ex(txn(100), "escalate:over_limit", 1, 2)
    assert nearest([a, b], txn(100), "escalate:over_limit", ("over_limit",)) == "escalate:over_limit"
    assert nearest([b, a], txn(100), "approve", ("over_limit",)) == "approve"
    assert nearest([a, b], txn(100), "approve", ("over_limit",)) == nearest(
        [b, a], txn(100), "approve", ("over_limit",)
    )


def test_distance_is_symmetric_zero_on_identity_and_monotone():
    a, b = txn(100, region="EU"), txn(100000, region="US", today=500)
    assert distance(a, a) == 0 and distance(a, b) == distance(b, a) > 0
    assert distance(txn(100), txn(200)) < distance(txn(100), txn(5000))
    assert distance(trf(1, days=2), trf(1, days=5)) < distance(trf(1, days=2), trf(1, days=-1))
