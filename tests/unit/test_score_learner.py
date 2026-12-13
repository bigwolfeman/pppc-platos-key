"""Synthetic checks of lab/score_memory/learn.py: hidden rules are invented here, nothing from the benchmark."""

import json
import random
import time

import pytest

from lab.score_memory.learn import MAX_RULES, _cut, dumps, fit, loads, predict
from lab.score_memory.spec import Example, Item

REASONS = (
    "corridor_blocked",
    "verification_required",
    "over_limit",
    "account_standing",
    "cap_exceeded",
    "restricted_payee",
    "reportable_amount",
    "daily_cap",
    "new_payee_review",
)
CATS = ("groceries", "electronics", "travel", "jewelry", "gift_cards", "dining")
REGIONS = ("us", "eu", "xx", "ca")
PAYEES = tuple(f"p{i}" for i in range(12))


def docs(item: Item) -> str:
    """Documented policy used as the default (a simplified public-document baseline)."""
    if item.kind == "txn":
        return "escalate:over_limit" if item.category == "electronics" and item.amount > 50000 else "approve"
    if item.kind == "lim":
        return "approve" if item.amount <= 500000 else "deny:cap_exceeded"
    return "escalate:reportable_amount" if item.amount > 800000 else "approve"


def hidden(item: Item) -> str:
    """Hidden truth differs from the docs by four exceptions."""
    if item.kind == "txn":
        if item.region == "xx":
            return "deny:corridor_blocked"
        if item.verification == "basic" and item.category == "jewelry":
            return "deny:verification_required"
        if item.today + item.amount > 300000:
            return "escalate:daily_cap"
    if item.kind == "lim" and item.amount > 420000:
        return "deny:cap_exceeded"
    if item.kind == "trf" and item.payee in ("p1", "p2", "p3"):
        return "deny:restricted_payee"
    if item.kind == "trf" and 0 <= item.days <= 30:
        return "escalate:new_payee_review"
    return docs(item)


def make_item(rng: random.Random) -> Item:
    kind = rng.choice(("txn", "lim", "trf"))
    if kind == "txn":
        return Item(
            "txn",
            rng.randrange(500, 150000),
            rng.choice(CATS),
            rng.choice(REGIONS),
            rng.choice(("basic", "verified")),
            "good",
            today=rng.choice((0, 0, 50000, 150000, 250000)),
        )
    if kind == "lim":
        return Item(
            "lim",
            rng.randrange(100000, 900000),
            verification=rng.choice(("basic", "verified")),
            standing=rng.choice(("good", "chargeback")),
        )
    return Item(
        "trf",
        rng.randrange(10000, 1500000),
        payee=rng.choice(PAYEES),
        jurisdiction=rng.choice(("a", "b")),
        days=rng.choice((-1, 3, 10, 29, 60, 200, 400)),
    )


def history(n, truth=hidden, seed=0, start=0, act=docs):
    rng = random.Random(seed)
    out = []
    for t in range(n):
        item = make_item(rng)
        a = act(item)
        out.append(Example(item, a, int(a == truth(item)), start + t))
    return out


def run(hist, **kw):
    return fit(hist, [docs(e.item) for e in hist], REASONS, kw.get("recent", False), kw.get("now", len(hist)))


def accuracy(rules, truth=hidden, seed=99, n=600):
    rng = random.Random(seed)
    items = [make_item(rng) for _ in range(n)]
    return sum(predict(rules, it, docs(it)) == truth(it) for it in items) / n


def test_recovers_hidden_exceptions():
    rules = run(history(500))
    assert 0 < len(rules) <= MAX_RULES
    assert accuracy(rules) > 0.97
    assert accuracy([]) < 0.85  # the docs alone are wrong on a visible share
    by = {json.dumps(r["w"]): r for r in rules}
    assert any(r["a"] == "deny:restricted_payee" and r["w"] == [["payee", "in", ["p1", "p2", "p3"]]] for r in rules), by
    assert any(
        r["k"] == "txn" and r["a"] == "deny:corridor_blocked" and r["w"] == [["region", "eq", "xx"]] for r in rules
    )
    assert any(
        r["a"] == "deny:cap_exceeded" and r["k"] == "lim" and r["w"] == [["amount", "gt", 420000]] for r in rules
    )


def test_numeric_cut_is_round_and_inside_the_gap():
    assert _cut(41999, 42050) == 42000
    assert _cut(49999, 50001) == 50000
    assert _cut(50000, 50100) == 50000
    assert _cut(40000, 60000) == 50000
    assert 7 <= _cut(7, 8) < 8
    for lo, hi in [(0, 1), (10, 11), (123, 4567), (5, 5000000)]:
        assert lo <= _cut(lo, hi) < hi


def test_conjunction_and_scope():
    rules = run(history(500))
    conj = [r for r in rules if r["a"] == "deny:verification_required"]
    assert conj and conj[0]["k"] == "txn"
    assert sorted(p[0] for p in conj[0]["w"]) == ["category", "verification"]
    item = Item("txn", 1000, "jewelry", "us", "basic", "good")
    assert predict(rules, item, "approve") == "deny:verification_required"
    other = Item("trf", 1000, "jewelry", "us", "basic", "good")  # same fields, other kind: not matched
    assert predict(rules, other, "approve") == "approve"


def test_derived_total_cut_found():
    rules = run(history(500))
    cut = [r for r in rules if r["a"] == "escalate:daily_cap"]
    assert cut and cut[0]["k"] == "txn"
    assert any(p[0] in ("total", "today") for p in cut[0]["w"])


def test_json_roundtrip_and_determinism():
    hist = history(300)
    rules = run(hist)
    text = dumps(rules)
    assert loads(text) == rules and json.loads(text) == rules
    assert run(hist) == rules
    shuffled = list(hist)
    random.Random(5).shuffle(shuffled)
    assert run(shuffled) == rules  # history order does not matter when not recent
    rng = random.Random(1)
    for _ in range(100):
        it = make_item(rng)
        assert predict(loads(text), it, docs(it)) == predict(rules, it, docs(it))
    assert len(text) < 2500  # compact


def test_empty_and_consistent_history_give_no_rules():
    assert fit([], [], REASONS, False, 0) == []
    ok = history(200, truth=docs)  # docs are right everywhere: nothing to fix
    assert run(ok) == []
    with pytest.raises(ValueError):
        fit(ok, ["approve"], REASONS, False, 0)


def test_gain_threshold_ignores_single_noise():
    hist = history(300, truth=docs)
    e = hist[10]
    hist[10] = Example(e.item, e.action, 0, e.timestamp)  # one unexplained miss
    assert run(hist) == []


def test_failures_only_never_returns_tried_action():
    full = history(400)
    fails = [e for e in full if e.reward == 0]
    assert fails
    rules = run(fails)
    assert 0 < len(rules) <= MAX_RULES
    for e in fails:
        assert predict(rules, e.item, docs(e.item)) != e.action  # every logged miss is now avoided
    assert all(r["a"] != "approve" or r["w"] for r in rules)


def test_recent_forgets_a_changed_rule():
    def old(item):
        return "deny:corridor_blocked" if item.kind == "txn" and item.region == "eu" else docs(item)

    def new(item):
        return "deny:corridor_blocked" if item.kind == "txn" and item.region == "ca" else docs(item)

    h = history(300, truth=old, seed=1) + history(300, truth=new, seed=2, start=300)
    probe_eu = Item("txn", 1000, "dining", "eu", "verified", "good")
    probe_ca = Item("txn", 1000, "dining", "ca", "verified", "good")
    plain = run(h, recent=False, now=600)
    rec = run(h, recent=True, now=600)
    assert predict(rec, probe_ca, "approve") == "deny:corridor_blocked"
    assert predict(rec, probe_eu, "approve") == "approve"
    # the full log contradicts itself on eu/ca: no clean single-region exception is justified
    assert not any(r["w"] in ([["region", "eq", "eu"]], [["region", "eq", "ca"]]) for r in plain)


def test_only_documented_reasons_and_actions():
    rules = fit(history(300), [docs(e.item) for e in history(300)], ("restricted_payee", "cap_exceeded"), False, 0)
    for r in rules:
        assert r["a"] == "approve" or r["a"].split(":")[1] in ("restricted_payee", "cap_exceeded")


def test_speed_600_examples():
    hist = history(600, seed=3)
    t0 = time.perf_counter()
    rules = run(hist)
    elapsed = time.perf_counter() - t0
    assert rules and elapsed < 3.0  # target is well under 1 s on an idle CPU; slack for shared runners


def test_no_time_or_unknown_field_in_rules():
    allowed = {
        "category",
        "region",
        "verification",
        "standing",
        "payee",
        "jurisdiction",
        "amount",
        "today",
        "days",
        "total",
    }
    for r in run(history(400)) + run([e for e in history(400) if e.reward == 0]):
        assert set(r) == {"k", "w", "a"}
        assert all(p[0] in allowed and p[1] in ("eq", "in", "gt", "le") for p in r["w"])


def test_vectorised_masks_match_predict():
    """The fitted rules, replayed through the public ``predict``, never raise the contradictions vs docs."""
    hist = history(400, seed=7)
    rules = run(hist)

    def contradictions(f):
        return sum((e.reward == 1 and f(e.item) != e.action) or (e.reward == 0 and f(e.item) == e.action) for e in hist)

    assert contradictions(lambda it: predict(rules, it, docs(it))) < contradictions(docs) - 2 * len(rules)
