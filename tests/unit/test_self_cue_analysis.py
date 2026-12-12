"""Synthetic fixtures only: scripted logits test the self-cue analysis plumbing, never a scientific result."""

import copy
import itertools
import json

import pytest

from lab.self_cue.analysis import ARMS, LOGIT_KEYS, PERMUTATIONS, PRIMARY_NAME, summarize

FAMILIES = [f"fam{i:02d}" for i in range(6)]
WRONG_INFERRED = {"fam00": (1, 1)}  # (binding, scope) request whose inferred bit is wrong in this family


def letters(order, action, margin=1.0):
    s = [0.0, 0.0, 0.0]
    s[order.index(action)] = margin
    return s


def make_rows(families=FAMILIES):
    """base answers the old action (= scope), so is right on original and wrong on reversed; text arms follow their
    cue branch (branch s -> action s ^ binding); projection follows the inferred bit; direct is always right."""
    rows = []
    for f in families:
        for b, binding in enumerate(("original", "reversed")):
            for scope in (0, 1):
                gold = scope ^ b
                inferred = scope ^ int(f in WRONG_INFERRED and WRONG_INFERRED[f] == (b, scope))
                for k, order in enumerate(PERMUTATIONS):
                    order = list(order)
                    base = letters(order, scope, 1.0 + 0.1 * k)
                    if f == "fam00" and (b, scope) == (1, 0):
                        base = [1.0, 0.0, 0.0]  # position bias: letter A, so six different actions across orders
                    lg = {
                        "base": base,
                        "self": list(base),
                        "neutral": letters(order, scope, 2.0),
                        "projection": letters(order, inferred ^ b, 1.5),
                        "default_text": letters(order, 0 ^ b, 3.0),
                        "exception_text": letters(order, 1 ^ b, 3.0),
                        "copy7": letters(order, scope, 1.0),
                        "copy15": letters(order, gold, 1.0),
                    }
                    rows.append(
                        {
                            "family": f,
                            "binding": binding,
                            "scope": scope,
                            "order": order,
                            "inferred_scope": inferred,
                            "direct_scope": scope,
                            "logits": lg,
                            "extra": "ignored",
                        }
                    )
    return rows


def run(rows=None, n=None):
    return summarize(make_rows() if rows is None else rows, n_families=len(FAMILIES) if n is None else n)


def test_json_ready_and_deterministic():
    a = run()
    assert json.loads(json.dumps(a, allow_nan=False)) == a
    assert a == run()
    assert a["n_rows"] == 6 * 24 and a["n_requests"] == 6 * 4
    assert set(a["arms"]) == set(ARMS)


def test_exact_lookup_arms_and_counts():
    a = run()
    arms = a["arms"]
    assert arms["oracle_text"]["reversed"]["all"] == {"k": 72, "n": 72}
    assert arms["direct_text"]["original"]["all"] == {"k": 72, "n": 72}
    # self_text wrong only for the one family-request whose inferred bit is wrong (6 orders)
    assert arms["self_text"]["reversed"]["exception"] == {"k": 30, "n": 36}
    assert arms["self_text"]["reversed"]["ordinary"] == {"k": 36, "n": 36}
    assert arms["opposite_text"]["reversed"]["all"]["k"] == 6
    assert arms["base"]["original"]["all"] == {"k": 72, "n": 72}
    # only fam00's letter-A-biased request hits: gold action 1 sits at letter A in 2 of 6 orders
    assert arms["base"]["reversed"]["all"]["k"] == 2
    assert arms["default_text"]["original"]["ordinary"]["k"] == 36
    assert arms["default_text"]["original"]["exception"]["k"] == 0
    assert arms["copy15"]["reversed"]["all"] == {"k": 72, "n": 72}


def test_primary_endpoint_and_flips():
    a = run()
    p = a["primary"]
    assert p["name"] == PRIMARY_NAME and p["n"] == 6
    assert p["mean"] == pytest.approx((66 - 2) / 72)  # self_text 66/72 minus base 2/72, equal-size families
    prim = [c for c in a["contrasts"] if c["role"] == "primary"]
    assert len(prim) == 1 and prim[0]["binding"] == "reversed" and prim[0]["name"] == "self_text_minus_base"
    assert p["verdict"] in {"supports", "inconclusive", "contradicts"}
    flips = a["paired_flips"]["self_text_vs_base"]["reversed"]["all"]
    assert flips["n"] == 72 and flips["gained"] + flips["lost"] + flips["both_correct"] + flips["both_wrong"] == 72
    assert flips["gained"] > flips["lost"]


def test_inference_correctness_split():
    inf = run()["by_inference_correctness"]["self_text"]["reversed"]
    assert inf["scope_wrong"]["rows"] == 6 and inf["scope_correct"]["rows"] == 66
    assert inf["scope_wrong"]["arm_correct"]["k"] == 0
    assert inf["scope_correct"]["arm_correct"] == {"k": 66, "n": 66}


def test_scope_classifier_and_disagreement():
    a = run()
    inferred = a["scope_classifiers"]["inferred"]["reversed"]
    assert inferred["exception"] == {"pred_ordinary": 1, "pred_exception": 5}
    assert inferred["correct"] == {"k": 11, "n": 12}
    assert a["scope_classifiers"]["direct"]["reversed"]["correct"] == {"k": 12, "n": 12}
    assert a["disagreement"]["requests"] == {"k": 1, "n": 24}
    assert a["disagreement"]["direct_correct_when_differ"] == {"k": 1, "n": 1}
    # row denominators are the disagreeing subset (one request x six orders, reversed binding), not all rows
    rc = a["disagreement"]["rows_correct_when_differ"]
    assert a["disagreement"]["rows_when_differ"] == {"original": {"k": 0, "n": 72}, "reversed": {"k": 6, "n": 72}}
    assert rc["self_text"]["reversed"]["all"] == {"k": 0, "n": 6}
    assert rc["direct_text"]["reversed"]["all"] == {"k": 6, "n": 6}
    assert rc["direct_text"]["reversed"]["exception"] == {"k": 6, "n": 6}
    assert rc["direct_text"]["reversed"]["ordinary"] == {"k": 0, "n": 0}
    assert rc["oracle_text"]["original"]["all"] == {"k": 0, "n": 0}


def test_gate_and_pooled_base_with_ties():
    a = run()
    # only fam00 reversed ordinary has six different base actions
    assert a["gate"]["inconsistent_requests"]["reversed"]["ordinary"] == {"k": 1, "n": 6}
    assert a["gate"]["inconsistent_requests"]["original"]["all"]["k"] == 0
    assert a["gate"]["rows_inconsistent"]["reversed"] == {"k": 6, "n": 72}
    # gated self text = base outside the gate, so reversed-binding gating only helps on those rows
    assert a["arms"]["gated_self_text"]["reversed"]["all"]["k"] == 6
    assert a["arms"]["gated_self_text"]["original"] == a["arms"]["base"]["original"]
    # pooled: letter-A bias pools to an exact three-way tie, resolved to action 0 (wrong, gold is 1), and counted
    assert a["pooled_base"]["ties"] == 1 and a["pooled_base"]["ties_by_binding"]["reversed"] == 1
    assert a["pooled_base"]["requests"]["reversed"]["ordinary"] == {"k": 0, "n": 6}
    assert a["pooled_base"]["requests"]["original"]["all"] == {"k": 12, "n": 12}


def test_first_max_ties_counted_per_arm():
    rows = make_rows()
    for r in rows:
        if r["family"] == "fam01" and r["binding"] == "original" and r["scope"] == 0 and r["order"] == [0, 1, 2]:
            r["logits"]["neutral"] = [5.0, 5.0, 0.0]  # tie between letters A and B -> letter A -> action 0 == gold
    a = run(rows)
    assert a["ties"]["neutral"]["rows"] == 1
    assert a["arms"]["neutral"]["original"]["ordinary"] == {"k": 36, "n": 36}
    for r in rows:
        if r["family"] == "fam01" and r["binding"] == "original" and r["scope"] == 1 and r["order"] == [0, 1, 2]:
            r["logits"]["neutral"] = [5.0, 5.0, 0.0]  # tie resolves to action 0, gold is 1
    b = run(rows)
    assert b["ties"]["neutral"]["rows"] == 2
    assert b["arms"]["neutral"]["original"]["exception"] == {"k": 35, "n": 36}


def test_bootstrap_matches_whole_family_pairing():
    a = run()
    c = next(c for c in a["contrasts"] if c["name"] == "self_text_minus_projection" and c["binding"] == "original")
    assert c["n"] == 6 and c["mean"] == 0.0 and c["lo"] == 0.0 and c["hi"] == 0.0


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda rows: rows.pop(), "incomplete"),
        (lambda rows: rows.append(copy.deepcopy(rows[0])), "duplicate"),
        (lambda rows: rows[0]["logits"].__setitem__("base", [float("nan"), 0.0, 0.0]), "finite"),
        (lambda rows: rows[0]["logits"].__setitem__("extra", [0.0] * 3), "keys"),
        (lambda rows: rows[0]["logits"].pop("copy7"), "keys"),
        (lambda rows: rows[0]["logits"].__setitem__("neutral", [1.0, 2.0]), "three finite"),
        (lambda rows: rows[0].__setitem__("order", [0, 0, 1]), "permutation"),
        (lambda rows: rows[0].__setitem__("inferred_scope", True), "0/1"),
        (lambda rows: rows[0].__setitem__("binding", "flipped"), "binding"),
        (lambda rows: rows[0].__setitem__("inferred_scope", 1 - rows[0]["inferred_scope"]), "varies"),
        (lambda rows: rows[0].__setitem__("direct_scope", 1 - rows[0]["direct_scope"]), "varies"),
        (lambda rows: rows[0]["logits"].__setitem__("self", [9.0, 0.0, 0.0]), "identity"),
    ],
)
def test_validation_rejects(mutate, match):
    rows = make_rows()
    mutate(rows)
    with pytest.raises(ValueError, match=match):
        run(rows)


def test_valid_gold_is_accepted_and_bad_gold_rejected():
    rows = make_rows()
    for r in rows:
        r["gold"] = r["scope"] ^ int(r["binding"] == "reversed")
    assert run(rows) == run()
    rows[5]["gold"] = 1 - rows[5]["gold"]
    with pytest.raises(ValueError, match="gold"):
        run(rows)
    rows[5]["gold"] = bool(rows[5]["scope"] ^ int(rows[5]["binding"] == "reversed"))
    with pytest.raises(ValueError, match="gold"):
        run(rows)


def test_constant_base_argmax_letter_rejected_even_with_varying_logits():
    rows = make_rows()
    for r in rows:
        k = PERMUTATIONS.index(tuple(r["order"]))
        r["logits"]["base"] = r["logits"]["self"] = [1.0 + 0.1 * k, 0.0, 0.0]  # logits vary, letter always A
    with pytest.raises(ValueError, match="argmax letter"):
        run(rows)
    one = [r for r in rows if r["family"] == FAMILIES[0]]
    summarize(one, n_families=1)


def test_wrong_family_count_and_constant_base():
    with pytest.raises(ValueError, match="families"):
        run(n=5)
    rows = make_rows()
    for r in rows:
        r["logits"]["base"] = [1.0, 0.0, 0.0]
        r["logits"]["self"] = [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="constant"):
        run(rows)
    one = make_rows(FAMILIES[:1])
    for r in one:
        r["logits"]["base"] = r["logits"]["self"] = [1.0, 0.0, 0.0]
    summarize(one, n_families=1)  # a single family is exempt from the nonconstant-base check


def test_row_order_does_not_matter():
    rows = make_rows()
    assert run(list(reversed(rows))) == run(rows)
    assert set(LOGIT_KEYS) <= set(rows[0]["logits"]) and len(list(itertools.permutations(range(3)))) == 6
