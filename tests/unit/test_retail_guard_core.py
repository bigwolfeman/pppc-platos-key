"""Retail L2 guard study: signed-kappa reader, L2 plan wrapper, analysis, encoding, boundary, fixture gate. Synthetic only."""

import json
import re
from pathlib import Path

import pytest

from lab.retail_guard import analysis
from lab.retail_guard.actor import plan2
from lab.retail_guard.fixture import fixture_gate
from lab.retail_guard.reader import ARMS, KAPPA_CONSERVATIVE, KAPPA_OPTIMISTIC, GuardReader
from lab.retail_signal.gates import build_case
from lab.retail_signal.parse import parse_request
from lab.retail_signal.reader import Reader

GUARD = Path(__file__).resolve().parents[2] / "lab/retail_guard"
POLICY = "Return window by product category: apparel **30**, electronics **14**, home **30**. bronze **$200**, silver **$300**, gold **$500**."


def _req(text):
    return parse_request(f'Current timestamp: 3\n\nCustomer: Ana Silva (zip 12345) writes:\n"{text}"')


def _cases():
    out = []
    user = {"membership": "silver", "payment_methods": {"credit_card_1": {}, "gift_card_2": {"balance": 50.0}}}
    for status, pay in (("delivered", "gift_card_2"), ("delivered", "credit_card_1"), ("pending", "credit_card_1")):
        order = {"status": status, "items": [{"item_id": "1111111111", "product_id": "p1", "price": 100.0}], "payment_history": [{"transaction_type": "payment", "payment_method_id": "credit_card_1"}]}
        if status == "delivered":
            order["delivered_at"] = "2026-07-10"
        prod = {"p1": {"category": "home", "variants": {"1111111111": {"clearance": False, "available": True, "price": 100.0}, "2222222222": {"clearance": False, "available": True, "price": 120.0}}}}
        r = _req(f"Please swap item 1111111111 in #W1234567 for item 2222222222, difference on {pay}.")
        out.append(build_case(r, user, order, prod, {"apparel": 30, "electronics": 14, "home": 30}, {"bronze": 200, "silver": 300, "gold": 500}, "2026-07-15"))
    return out


def test_optimistic_reader_is_bit_equal_to_l1_reader():
    for case in _cases():
        a, b = Reader("local", 3), GuardReader("local", 3, kappa=KAPPA_OPTIMISTIC)
        for step in range(40):
            key = f"req{step}"
            assert a.scores(case, key) == b.scores(case, key) and a.choose(case, key) == b.choose(case, key)
            c = case.cands[step % len(case.cands)]
            a.update(case, c, step % 2, key)
            b.update(case, c, step % 2, key)
        assert a.w == b.w and a.n == b.n


def test_signs_arms_and_portable_state():
    assert KAPPA_OPTIMISTIC == 0.8 and KAPPA_CONSERVATIVE == -0.8
    assert ARMS["local_optimistic"] == ("local", 0.8) and ARMS["local_conservative"] == ("local", -0.8) and ARMS["typed_conservative"] == ("typed", -0.8) and ARMS["docs"] is None
    r = GuardReader("typed", 1, kappa=-0.8)
    case = _cases()[1]
    r.update(case, case.d0, 0, "k")
    r2 = GuardReader.load(r.dump())
    assert r2.kappa == -0.8 and r2.n == r.n and r2.dump() == r.dump()


def test_untrained_arms_follow_documented_decision_and_failure_shifts_only_the_conservative_one():
    for case in _cases():
        for kappa in (0.8, -0.8):
            assert all(GuardReader("local", s, kappa=kappa).choose(case, f"x{s}") == case.d0 for s in range(20))
    case = _cases()[1]
    assert case.d0 == "act"
    cons = GuardReader("local", 0, kappa=-0.8)
    for i in range(4):  # the documented action keeps failing in this context
        cons.update(case, "act", 0, f"k{i}")
    assert cons.choose(case, "new") != "act"
    # unseen context: no evidence against the documented action, so conservative stays; the margin is the prior
    assert GuardReader("local", 0, kappa=-0.8).scores(case, "z")["act"] > max(v for c, v in GuardReader("local", 0, kappa=-0.8).scores(case, "z").items() if c != "act")


def _hist(order, user, prod, extra=()):
    return [("find_user_id_by_name_zip", {}, '"u1"'), ("get_user_details", {}, json.dumps(user)), ("get_order_details", {}, json.dumps(order)), ("get_product_details", {}, json.dumps(prod["p1"] | {"product_id": "p1"})), ("read_docs", {}, POLICY), ("read_docs", {}, "refusals"), *extra]


def _world(second_in_order=False, gift=True):
    user = {"membership": "gold", "payment_methods": {"credit_card_1": {}, "gift_card_2": {"balance": 500.0}}}
    items = [{"item_id": "1111111111", "product_id": "p1", "price": 100.0}]
    if second_in_order:
        items.append({"item_id": "2222222222", "product_id": "p1", "price": 120.0})
    order = {"status": "delivered", "delivered_at": "2026-07-10", "items": items, "payment_history": [{"transaction_type": "payment", "payment_method_id": "credit_card_1"}]}
    prod = {"p1": {"category": "home", "variants": {"1111111111": {"clearance": False, "available": True, "price": 100.0}, "2222222222": {"clearance": False, "available": True, "price": 120.0}}}}
    return user, order, prod


def test_l2_wrapper_gift_card_upcharge_is_documented_refusal_and_shape_check():
    user, order, prod = _world()
    msg = lambda pay: f'Current timestamp: 3\n\nCustomer: Ana Silva (zip 12345) writes:\n"Please swap item 1111111111 in #W1234567 for item 2222222222, paid with {pay}."'
    p = plan2(msg("gift_card_2"), "2026-07-15", _hist(order, user, prod))
    assert p.status == "ready" and p.case.d0 == "refuse:service_not_offered" and p.case.act is not None
    p = plan2(msg("credit_card_1"), "2026-07-15", _hist(order, user, prod))
    assert p.status == "ready" and p.case.d0 == "act"
    # an earlier documented failure keeps its own code: expired window
    order["delivered_at"] = "2026-05-01"
    p = plan2(msg("gift_card_2"), "2026-07-15", _hist(order, user, prod))
    assert p.case.d0 == "refuse:window_expired"
    # both named items in the order: not a one-old-one-new exchange, unsupported
    user, order, prod = _world(second_in_order=True)
    assert plan2(msg("credit_card_1"), "2026-07-15", _hist(order, user, prod)).status == "unparsed"


def _row(arm, seed, i, window, cat, reward, sup=1, chg=0, op="return", chosen="act", doc="act"):
    return {"arm": arm, "seed": seed, "id": f"t{i}", "window": window, "category": cat, "reward": reward, "supported": sup, "changed": chg, "op": op if sup else None, "chosen": chosen if sup else None, "documented": doc if sup else None}


def _rows():
    rows = []
    for i in range(24):
        w = i % 3
        cat = "hidden" if i % 2 else "fully_specified"
        rows.append(_row("docs", 0, i, w, cat, 0 if cat == "hidden" else 1, sup=int(i % 4 != 0)))
        for s in range(3):
            for arm in analysis.LEARNERS:
                sup = int(i % 4 != 0)
                if cat == "hidden":
                    chg = int(sup and (arm != "local_conservative" or s > 0))
                    rows.append(_row(arm, s, i, w, cat, int(bool(chg)), sup, chg, chosen="refuse:final_sale" if chg else "act"))
                else:
                    chg = int(sup and arm == "local_optimistic" and s == 0)
                    rows.append(_row(arm, s, i, w, cat, 0 if chg else 1, sup, chg, chosen="refuse:final_sale" if chg else "act"))
    return rows


def test_analysis_counts_pairs_and_verdict_words():
    rows = _rows()
    res = analysis.summarize(rows)
    ledger = res["arms"]["local_optimistic"]
    assert ledger["fully_specified"]["wrong"] > 0 and ledger["hidden"]["wrong"] == 0 and ledger["hidden"]["help"] == ledger["hidden"]["changed"]
    assert res["arms"]["local_conservative"]["fully_specified"]["wrong"] == 0
    c = res["contrasts"]["local_conservative-local_optimistic"]["all"]
    assert c["n_tasks"] == 24 and len(c["ci95_tasks"]) == 2 and len(c["ci95_windows"]) == 2 and c["windows_positive"][1] == 3
    # paired by task: hand check of one task mean
    rows2 = [r for r in rows if r["id"] == "t1" and r["arm"] in ("local_conservative", "local_optimistic")]
    cons = sum(r["reward"] for r in rows2 if r["arm"] == "local_conservative") / 3
    opt = sum(r["reward"] for r in rows2 if r["arm"] == "local_optimistic") / 3
    assert abs(cons - opt) <= 1 / 3 + 1e-12
    assert res["room"]["no_room"] is False and set(res["verdicts"]) == {"main_all_tasks_conservative_above_optimistic", "wrong_change_rate_fully_specified_lower", "conservative_hidden_gain_over_docs"}
    assert analysis._word({"n_tasks": 5, "ci95_tasks": [1, 2], "ci95_windows": [-1, 2]}, +1) == "can't tell"
    assert analysis._word({"n_tasks": 5, "ci95_tasks": [-3, -1], "ci95_windows": [-4, 0]}, +1) == "not supported"
    assert analysis._word({"n_tasks": 5, "ci95_tasks": [-3, -1], "ci95_windows": [-4, -0.5]}, -1) == "supported"


def test_no_room_when_nothing_changes():
    rows = [r | {"changed": 0, "chosen": "act"} for r in _rows()]
    assert analysis.summarize(rows)["room"]["no_room"] is True


def test_report_encoding_roundtrip():
    from lab.retail_guard.run import decode, encode

    rows = _rows()
    back = decode(json.loads(json.dumps(encode(rows))))
    keep = ("arm", "seed", "id", "window", "category", "reward", "supported", "changed", "op", "chosen")
    assert [{k: v for k, v in r.items() if k in keep} for r in back] == [{k: v for k, v in r.items() if k in keep} for r in rows]


def test_information_boundary_in_actor_reader_and_bridge_sources():
    banned = re.compile(r"\.(z|actions|answer|rules|category|window_id)\b|\[\"(category|window)\"\]|windows\.json|task\.")
    for name in ("actor.py", "reader.py", "bridge.py"):
        text = (GUARD / name).read_text()
        body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert not banned.search(body.replace("task, phase, window", "")), name
    assert "def context(self, task, phase, window)" in (GUARD / "bridge.py").read_text()
    ctx = (GUARD / "bridge.py").read_text().split("def context(self, task, phase, window) -> str:")[1].split("def ")[0]
    assert "task" not in ctx.replace("(self, task", "") and "phase" not in ctx and "window" not in ctx


def test_fixture_gate_conservative_leaves_docs_where_plant_makes_it_wrong():
    g = fixture_gate(seed=0)
    assert g["conservative_leaves_docs_where_wrong"] is True
    assert sum(g["changes_per_window"]["local_conservative"]) > 0 and sum(g["changes_per_window"]["docs"]) == 0
    assert g["changes_per_window"]["local_conservative"][0] <= g["changes_per_window"]["local_optimistic"][0]


def test_config_dials_and_no_absolute_paths():
    from hydra import compose, initialize_config_dir

    conf = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(conf), version_base="1.3"):
        cfg = compose(config_name="retail_guard")
    assert cfg.scenario == "retail_l2" and cfg.block == 12 and cfg.workers == 1 and cfg.wandb.mode == "disabled"
    assert cfg.kappa_optimistic == 0.8 and cfg.kappa_conservative == -0.8 and list(cfg.seeds) == [0, 1, 2, 3, 4]
    text = (conf / "retail_guard.yaml").read_text()
    assert "/home/" not in text and "/Users/" not in text


def test_run_module_imports_without_upstream():
    import lab.retail_guard.run as run

    assert run.PIN == "57aa919b5ae71d60c38a7ed559262447406f1e8b" and run.COUNTS == (810, 765) and run.SCENARIO == "retail_l2"
    assert run.LEARNERS == ("local_optimistic", "local_conservative", "typed_conservative")


def test_process_episode_record_on_fixture_trace():
    from lab.retail_guard.actor import GuardActor
    from lab.retail_guard.bridge import GuardMethod
    from lab.retail_guard.run import process
    from lab.retail_signal.fixture import World, episode

    w = World(5)
    for arm in ("docs", "local_conservative"):
        m = GuardMethod(arm, 0)
        text, _ = w.make(1, "return")
        rew, trace = episode(w, m, text, 0, GuardActor())
        rec = {"reward": rew, "trace": trace, "instruction": text, "phase": "test", "task_id": "x", "window": 0, "category": "hidden"}
        kind, row, view, steps, errs = process(rec, arm, 0)
        assert kind == "test" and row["supported"] == 1 and row["changed"] == 0 and row["chosen"] == row["documented"] and view["chosen"] == row["chosen"] and "reward" not in view
        kind, row, view, steps, errs = process(dict(rec, phase="serving"), arm, 0)
        assert kind == "serving" and set(row) == {"reward", "supported", "changed"} and steps == len(trace)
