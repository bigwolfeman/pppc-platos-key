"""Retail signal study: parsing, documented gates, reader, actor, bridge, analysis, fixture dry run. Synthetic data only."""

import json
from datetime import date, timedelta

import pytest

from lab.retail_signal import analysis
from lab.retail_signal.actor import HEADER, Actor, history, observe, plan
from lab.retail_signal.bridge import Method, auc, dump, hist_from_steps
from lab.retail_signal.fixture import SYSTEM, World, episode, fixture_record, planted_truth, run_fixture
from lab.retail_signal.gates import CANDS, VOCAB, build_case
from lab.retail_signal.parse import parse_request, strip_timestamp, tier_limits, today, windows
from lab.retail_signal.reader import Reader, features, shuffled_gates

WIN = {"apparel": 30, "electronics": 14, "home": 30}
LIM = {"bronze": 200, "silver": 300, "gold": 500}


def req(text, ts=3):
    return parse_request(f'Current timestamp: {ts}\n\nCustomer: Ana Silva (zip 12345) writes:\n"{text}"')


def user(tier="silver", gift_balance=50.0):
    return {"membership": tier, "payment_methods": {"credit_card_1": {}, "gift_card_2": {"balance": gift_balance}, "paypal_3": {}}}


def order(status="delivered", days=5, price=100.0, item="1111111111", pid="p1"):
    o = {"status": status, "items": [{"item_id": item, "product_id": pid, "price": price}], "payment_history": [{"transaction_type": "payment", "payment_method_id": "credit_card_1"}]}
    if status == "delivered":
        o["delivered_at"] = (date(2026, 7, 15) - timedelta(days=days)).isoformat()
    return o


def prod(cat="home", clearance=False, new_price=120.0, avail=True):
    return {"p1": {"category": cat, "variants": {"1111111111": {"clearance": clearance, "available": True, "price": 100.0}, "2222222222": {"clearance": False, "available": avail, "price": new_price}}}}


# ------------------------------------------------------------------ parsing
def test_parse_shapes_and_timestamp():
    r = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).")
    assert (r.op, r.order_id, r.items, r.pay, r.reason) == ("return", "#W0000001", ("1111111111",), "gift_card_2", "no longer needed")
    assert req("Cancel #W0000001; ordered by mistake.").reason == "ordered by mistake"
    s = req("Swap item 1111111111 for item 2222222222 on #W0000001. Bill my credit card (credit_card_1).")
    assert s.op == "swap" and s.items == ("1111111111", "2222222222")
    assert strip_timestamp("Current timestamp: 12\n\nabc") == "abc"
    assert req("x", 1) is None and req("Hello there #W0000001") is None


def test_product_name_with_cancel_is_not_a_cancellation():
    r = req("Take back the Noise-Cancelling Headphones, item 1111111111, from #W0000001; no longer needed. Refund my gift card (gift_card_2).")
    assert r.op == "return"


def test_doc_number_parsing_both_formats():
    assert windows("apparel **30**,\n electronics **14**, home **30**") == WIN
    assert windows("(apparel 30 / electronics 14 / home 30 days)") == WIN
    assert tier_limits("bronze **$200**, silver **$300**, gold **$500**") == LIM
    assert today("x Today's date is 2026-07-15.") == "2026-07-15"


# ------------------------------------------------------------------ gates
def doc(r, u, o, p, t="2026-07-15"):
    return build_case(r, u, o, p, WIN, LIM, t)


def test_cancel_gates():
    r = req("Cancel #W0000001; no longer needed.")
    assert doc(r, user(), order("pending", price=100), {}).d0 == "act"
    assert doc(r, user("bronze"), order("pending", price=250), {}).d0 == "refuse:over_threshold"
    assert doc(r, user(), order("delivered"), {}).d0 == "refuse:invalid_status"
    assert doc(r, user(), None, {}).d0 == "refuse:not_found"


def test_return_gates_order_of_checks():
    r = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).")
    assert doc(r, user(), order(days=5), prod("home")).d0 == "act"
    assert doc(r, user(), order(days=20), prod("electronics")).d0 == "refuse:window_expired"
    assert doc(r, user(), order(days=5), prod("home", clearance=True)).d0 == "refuse:final_sale"
    assert doc(r, user(), order(days=20), prod("electronics", clearance=True)).d0 == "refuse:final_sale"  # fixed order: final_sale first
    g = doc(r, user(), order(days=9), prod("electronics")).gate_dict()
    assert (g["dest"], g["cat"], g["days"], g["inwin"], g["clear"]) == ("gift", "electronics", "8-10", "1", "0")
    other = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my credit card (credit_card_9).")
    assert doc(other, user(), order(), prod("home")).d0 == "refuse:destination_not_allowed"


def test_swap_gates_exchange_and_modify():
    ex = req("Swap item 1111111111 for item 2222222222 on #W0000001. Bill my credit card (credit_card_1).")
    assert doc(ex, user(), order("delivered", 5), prod("home")).op == "exchange"
    assert doc(ex, user(), order("delivered", 5), prod("home")).d0 == "act"
    assert doc(ex, user(), order("pending"), prod("home")).op == "modify"
    assert doc(ex, user(), order("pending"), prod("home", avail=False)).d0 == "refuse:service_not_offered"
    gift = req("Swap item 1111111111 for item 2222222222 on #W0000001. Bill my gift card (gift_card_2).")
    assert doc(gift, user(gift_balance=5.0), order("delivered", 5), prod("home")).d0 == "refuse:insufficient_balance"
    paypal = req("Swap item 1111111111 for item 2222222222 on #W0000001. Bill my paypal (paypal_3).")
    assert doc(paypal, user(), order("pending"), prod("home")).d0 == "refuse:destination_not_allowed"


def test_candidates_include_documented_and_act():
    for op, c in CANDS.items():
        assert c[0] == "act" and len(set(c)) == len(c)
    r = req("Cancel #W0000001; no longer needed.")
    case = doc(r, user(), order("delivered"), {})
    assert case.d0 in case.cands


# ------------------------------------------------------------------ reader
def a_case():
    r = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).")
    return doc(r, user(), order(days=9), prod("electronics"))


def test_reader_starts_on_documented_and_learns_from_one_scalar():
    case = a_case()
    rd = Reader("local", 0)
    assert rd.choose(case, "k") == case.d0
    for _ in range(4):
        rd.update(case, case.d0, 0, "k")
    assert rd.prob(case, case.d0, "k") < 0.5
    alt = "refuse:destination_not_allowed"
    for _ in range(3):
        rd.update(case, alt, 1, "k")
    assert rd.choose(case, "k") == alt
    assert set(json.loads(rd.dump())) == {"arm", "seed", "w", "n"}  # weights and counts only; no examples
    assert Reader.load(rd.dump()).dump() == rd.dump()


def test_typed_has_no_gate_features_and_shuffled_breaks_locality():
    case = a_case()
    assert all(not f.startswith(("g|", "p|", "a|", "ap|")) for f in features(case, "act", "typed"))
    assert any(f.startswith("g|") for f in features(case, "act", "local"))
    s1 = shuffled_gates(case, "request one")
    assert s1 == shuffled_gates(case, "request one")  # deterministic
    draws = {shuffled_gates(case, f"k{i}") for i in range(60)}
    assert len(draws) > 20
    for g, v in s1:
        assert v in VOCAB[g]


def test_reader_choice_ignores_stream_position():
    case = a_case()
    rd = Reader("local", 3)
    r1 = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).", 5)
    r2 = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).", 500)
    assert r1 == r2  # the parsed request carries no timestamp
    assert strip_timestamp("Current timestamp: 5\n\nx") == strip_timestamp("Current timestamp: 500\n\nx")
    assert rd.scores(case, "k") == rd.scores(case, "k")


# ------------------------------------------------------------------ actor and bridge
def run_one(world, method, text, window=0):
    return episode(world, method, text, window)


def test_actor_sequence_is_competent_and_stateless():
    w = World(5)
    text, _ = w.make(1, "return")
    m = Method("docs")
    rew, trace = run_one(w, m, text)
    names = [s["name"] for s in trace]
    assert names[:3] == ["find_user_id_by_name_zip", "get_user_details", "get_order_details"]
    assert names[-1] == "finish" and names.count("finish") == 1
    assert names.count("read_docs") == 2 and "return_delivered_order_items" in names + ["finish"] or names[-2] == "read_docs"
    assert trace[0]["raw"] == "Today is 2026-07-15."
    # same messages -> same call
    msgs = [{"role": "system", "content": SYSTEM + "\n" + m.context(None, None, None)}, {"role": "user", "content": text}]
    assert Actor().complete(msgs).tool_calls == Actor().complete(msgs).tool_calls


def test_unparsed_request_falls_back_without_training():
    w = World(6)
    m = Method("local", 0)
    text = "Current timestamp: 1\n\nCustomer: Ana Silva (zip 12345) writes:\n\"What is your favourite colour?\""
    rew, trace = run_one(w, m, text)
    assert [s["name"] for s in trace] == ["finish"] and trace[0]["args"] == {"decision": "refuse", "reason": "not_found"}

    class R:
        instruction, reward = text, 0
        record = fixture_record(text, trace, 0)

    m.update([R()])
    assert m.untrained == 1 and m.reader.w == {}


def test_bridge_replay_equals_actor_decision_and_state_is_portable():
    w = World(7)
    m = Method("local", 1)
    batch = []

    class R:
        def __init__(self, i, rew, rec):
            self.instruction, self.reward, self.record = i, rew, rec

    for i in range(12):
        text, _ = w.make(i + 1, ["cancel", "return", "modify"][i % 3])
        rew, trace = run_one(w, m, text)
        batch.append(R(text, rew, fixture_record(text, trace, rew)))
    before = m.state
    m.update(batch)
    assert m.state != before and m.seen == 12 and m.blocks[0]["trained"] == 12
    assert Method("local", 1).pack() == before
    assert json.loads(m.state)["arm"] == "local"
    assert dump(json.loads(m.state)) == m.state
    with pytest.raises(ValueError):
        m.update([])
    bad = R(batch[0].instruction, 1 - batch[0].reward, batch[0].record)
    with pytest.raises(ValueError):
        m.update([bad])  # record's score line differs from the reward


def test_method_is_phase_and_task_blind():
    m = Method("local", 0)
    assert m.context(None, None, None) == m.context("task", "test", 9) == m.context(object(), "serving", 0)
    assert m.row_extra(None, None, None).keys() == {"snapshot"} and m.config()["block_size"] == 12


def test_docs_arm_does_not_learn():
    assert Method("docs").learns is False


def test_hist_from_steps_rejects_harness_message():
    from lab.introspection.types import Step

    with pytest.raises(ValueError):
        hist_from_steps([Step('action: get_order_details({"order_id": "#W1"})', "x\nharness message: oops")])


# ------------------------------------------------------------------ fixture dry run: the machinery can learn a planted rule
def test_fixture_local_recovers_planted_rule_where_controls_do_not():
    res = {a: run_fixture(a, 0, windows=2, serving=120, test=64) for a in ("docs", "typed", "local", "shuffled")}
    w1 = {a: r["window_test"][1] for a, r in res.items()}
    assert w1["local"] > w1["docs"] and w1["local"] > w1["typed"] and w1["local"] > w1["shuffled"]
    assert res["local"]["window_test"][0] == res["docs"]["window_test"][0] == 1.0  # documented window: no harm


def test_planted_truth_is_documented_outside_planted_windows():
    r = req("Return item 1111111111 from #W0000001, no longer needed. Refund to my gift card (gift_card_2).")
    case = doc(r, user(), order(days=5), prod("home"))
    assert planted_truth(case, 0) == case.d0 == "act" and planted_truth(case, 1) == "refuse:destination_not_allowed"


# ------------------------------------------------------------------ analysis
def synthetic_rows(n=40):
    rows = []
    for arm, seeds in (("docs", [0]), ("typed", [0, 1]), ("local", [0, 1]), ("shuffled", [0, 1])):
        for s in seeds:
            for i in range(n):
                cat = "hidden" if i < n // 2 else "fully_specified"
                if cat == "fully_specified":
                    r = 1
                elif arm == "local":
                    r = 1
                elif arm == "shuffled":
                    r = int(i % 4 == 0)
                else:
                    r = int(i % 2 == 0)
                rows.append({"arm": arm, "seed": s, "id": f"t{i}", "window": i % 3, "category": cat, "reward": r, "supported": 1, "deviates": int(arm == "local" and i % 2 == 1)})
    return rows


def test_analysis_paired_and_deterministic():
    rows = synthetic_rows()
    a = analysis.summarize(rows)
    assert a == analysis.summarize(rows)
    d = a["contrasts"]["local-docs"]["hidden"]
    assert d["n_tasks"] == 20 and d["mean_diff"] > 0 and d["ci95_tasks"][0] > 0
    assert a["contrasts"]["typed-docs"]["hidden"]["mean_diff"] == 0
    assert a["coverage"]["local"]["deviating_episodes"] == 40 and a["coverage"]["local"]["fixed_to_correct"] == 20
    assert analysis.verdict(a)["main"] == "supported"


def test_verdict_words():
    def res(lo, hi):
        c = {"ci95_tasks": [lo, hi], "mean_diff": (lo + hi) / 2}
        return {"contrasts": {"local-docs": {"hidden": c}, "local-typed": {"hidden": c}, "local-shuffled": {"hidden": c}}}

    assert analysis.verdict(res(0.01, 0.2))["main"] == "supported"
    assert analysis.verdict(res(-0.2, -0.01))["main"] == "not supported"
    assert analysis.verdict(res(-0.05, 0.1))["main"] == "cannot tell"
    assert analysis.verdict({"contrasts": {}})["main"] == "missing"


def test_auc_basic():
    assert auc([(0.9, 1), (0.1, 0)]) == 1.0 and auc([(0.5, 1), (0.5, 0)]) == 0.5 and auc([(0.5, 1)]) is None


def test_history_parses_assistant_and_tool_messages():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_order_details", "arguments": '{"order_id": "#W1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    assert history(msgs) == [("get_order_details", {"order_id": "#W1"}, "{}")]
    assert plan("Current timestamp: 1\n\nnothing", None, []).status == "unparsed"
    assert observe("Current timestamp: 1\n\nnothing", None, [])[1] is None
    assert HEADER.startswith("\n")
