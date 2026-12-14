"""Synthetic-row tests for lab/voice_transfer/score.py. No case data is read."""

from __future__ import annotations

import copy
import json

import pytest

from lab.voice_transfer import score
from lab.voice_transfer.score import ARMS, ScoreGateError, check_gates, compare


def make_rows(smoke=False, arm_fn=None):
    """Full registered rows. Twin projects have opposite gold; arm_fn(arm, row) -> pred (default: gold)."""
    rows = []
    fams = score.SMOKE_FAMILIES if smoke else score.PRIMARY_FAMILIES
    for f in fams:
        for p in (0, 1):
            for q in (0, 1):
                g_sw = (f + q) % 2 if p == 0 else 1 - (f + q) % 2
                for kind, g in (("switch", g_sw), ("stay", 1 - g_sw)):
                    rows.append(
                        {"id": f"x{f}-{p}-{q}-{kind}", "family": f, "project": p, "pair": q, "kind": kind, "gold": g}
                    )
        for k in range(2):
            rows.append({"id": f"x{f}-u{k}", "family": f, "project": -1, "pair": -1, "kind": "unrelated", "gold": k})
    for r in rows:
        r["pred"] = {a: (arm_fn(a, r) if arm_fn else r["gold"]) for a in ARMS}
    return rows


def wrong(r):
    return 1 - r["gold"]


def test_perfect_rows_totals_and_json():
    out = compare(make_rows())
    json.dumps(out)
    p = out["protocol"]
    assert (p["pairs"], p["singles"], p["unrelated"], p["rows"]) == (128, 256, 64, 320)
    assert out["arms"]["protected"]["pairs"] == {"k": 128, "n": 128, "rate": 1.0}
    assert out["arms"]["protected"]["switch"]["n"] == 128 and out["arms"]["protected"]["stay"]["n"] == 128
    assert out["arms"]["protected"]["project_A"]["n"] == 128 and out["arms"]["protected"]["project_B"]["n"] == 128
    assert out["arms"]["native"]["unrelated"]["n"] == 64
    assert out["primary"]["verdict"] == "inconclusive"  # zero effect, zero width
    assert out["primary"]["estimate"] == 0.0


def test_primary_supported_and_gains_harms():
    # native always picks 0: gets exactly half the singles, so no pair is correct
    def fn(a, r):
        return 0 if a in ("native", "disabled") else r["gold"]

    out = compare(make_rows(arm_fn=fn))
    pr = out["primary"]
    assert pr["estimate"] == 1.0 and pr["lo"] == 1.0 and pr["hi"] == 1.0
    assert pr["verdict"] == "supported"
    assert (pr["fixed"], pr["broken"], pr["n_pairs"]) == (128, 0, 128)
    assert out["secondary"]["protected_vs_shuffled"]["verdict"] == "inconclusive"
    assert out["association_claim_allowed"] is False
    pa = out["arms"]["protected"]
    assert pa["gains_vs_native"]["pairs"] == 128 and pa["harms_vs_native"]["pairs"] == 0
    assert pa["gains_vs_native"]["singles"] == 128 and pa["gains_vs_native"]["unrelated"] == 32
    assert pa["unrelated_regressions"] == {"k": 0, "n": 32, "rate": 0.0}
    assert out["arms"]["native"]["switch"]["k"] + out["arms"]["native"]["stay"]["k"] == 128


def test_association_requires_shuffle_beaten_and_contrary():
    def fn(a, r):
        return r["gold"] if a == "protected" else 0 if a in ("native", "disabled") else wrong(r)

    out = compare(make_rows(arm_fn=fn))
    assert out["association_claim_allowed"] is True
    assert out["secondary"]["protected_vs_shuffled"]["verdict"] == "positive"

    def worse2(a, r):
        if a in ("native", "disabled"):
            return r["gold"]
        return wrong(r) if a == "protected" else r["gold"]

    out2 = compare(make_rows(arm_fn=worse2))
    assert out2["primary"]["verdict"] == "contrary"
    assert out2["association_claim_allowed"] is False


def test_retention_interval_and_zero_denominator():
    # after_a correct everywhere on A; protected loses nothing, plain loses every A single
    def fn(a, r):
        if a == "plain" and r["project"] == 0:
            return wrong(r)
        return r["gold"]

    out = compare(make_rows(arm_fn=fn))
    ret = out["secondary"]["retention_loss_protected_vs_plain"]
    assert ret["denominator_initially_correct"] == 128
    assert ret["lost_protected"]["k"] == 0 and ret["lost_plain"]["k"] == 128
    assert ret["estimate"] == -1.0 and ret["hi"] == -1.0
    assert ret["verdict"] == "favors_protected"

    # after_a wrong on all A singles: denominator zero -> explicitly undefined
    def fn0(a, r):
        return wrong(r) if a == "after_a" and r["project"] == 0 else r["gold"]

    ret0 = compare(make_rows(arm_fn=fn0))["secondary"]["retention_loss_protected_vs_plain"]
    assert ret0["verdict"] == "undefined" and ret0["lo"] is None and ret0["estimate"] is None
    assert ret0["draws_used"] == 0


def test_retention_drops_zero_denominator_draws():
    # only family 0 has an initially-correct A single; resamples without it have zero denominator
    def fn(a, r):
        if a == "after_a" and r["project"] == 0 and r["family"] != 0:
            return wrong(r)
        if a == "plain" and r["project"] == 0 and r["family"] == 0:
            return wrong(r)
        return r["gold"]

    ret = compare(make_rows(arm_fn=fn))["secondary"]["retention_loss_protected_vs_plain"]
    assert 0 < ret["draws_used"] < ret["draws"]
    assert ret["estimate"] == -1.0 and ret["lo"] == -1.0 and ret["hi"] == -1.0


def test_swap_diagnostic_and_deterministic():
    def fn(a, r):
        return wrong(r) if a == "swap" and r["kind"] != "unrelated" else r["gold"]

    out = compare(make_rows(arm_fn=fn))
    d = out["diagnostic_swap"]
    assert d["singles_flipped_by_swap"] == {"k": 256, "n": 256, "rate": 1.0}
    assert d["singles_flipped_to_wrong"]["k"] == 256
    assert d["unrelated_flipped"]["k"] == 0
    assert d["pairs_protected_minus_swap"]["estimate"] == 1.0
    assert compare(make_rows(arm_fn=fn)) == out


def test_per_arm_split_counts():
    def fn(a, r):
        return wrong(r) if a == "note" and r["project"] == 1 and r["kind"] == "stay" else r["gold"]

    note = compare(make_rows(arm_fn=fn))["arms"]["note"]
    assert note["stay"]["k"] == 128 - 32 * 2 and note["switch"]["k"] == 128
    assert note["project_B"]["k"] == 128 - 64 and note["project_A"]["k"] == 128
    assert note["pairs"]["k"] == 128 - 64 and note["pairs_B"]["k"] == 64 - 64


def test_smoke_mode():
    out = compare(make_rows(smoke=True), smoke=True)
    assert out["protocol"]["pairs"] == 16 and out["protocol"]["unrelated"] == 8
    with pytest.raises(ScoreGateError):
        compare(make_rows(smoke=True))
    with pytest.raises(ScoreGateError):
        compare(make_rows(), smoke=True)


def mutated(fn):
    rows = make_rows()
    fn(rows)
    return rows


GATE_CASES = {
    "duplicate id": lambda rows: rows[1].__setitem__("id", rows[0]["id"]),
    "disabled mismatch": lambda rows: rows[0]["pred"].__setitem__("disabled", 1 - rows[0]["pred"]["native"]),
    "missing row": lambda rows: rows.pop(),
    "missing unrelated": lambda rows: rows.pop(-1),
    "extra row": lambda rows: rows.append({**copy.deepcopy(rows[0]), "id": "extra"}),
    "duplicate test": lambda rows: rows[1].update(pair=rows[0]["pair"], kind=rows[0]["kind"]),
    "same gold in pair": lambda rows: rows[1].__setitem__("gold", rows[0]["gold"]),
    "bad pred key": lambda rows: rows[0]["pred"].pop("history"),
    "extra pred key": lambda rows: rows[0]["pred"].__setitem__("oracle", 0),
    "extra row key": lambda rows: rows[0].__setitem__("answer", 1),
    "bad pred value": lambda rows: rows[0]["pred"].__setitem__("note", 2),
    "bool pred": lambda rows: rows[0]["pred"].__setitem__("note", True),
    "float family": lambda rows: rows[0].__setitem__("family", 0.0),
    "int id": lambda rows: rows[0].__setitem__("id", 7),
    "bad kind": lambda rows: rows[0].__setitem__("kind", "other"),
    "unrelated with project": lambda rows: rows[-1].__setitem__("project", 0),
    "family out of range": lambda rows: rows[0].__setitem__("family", 99),
}


@pytest.mark.parametrize("name", sorted(GATE_CASES))
def test_gates_reject(name):
    rows = mutated(GATE_CASES[name])
    assert check_gates(rows)
    with pytest.raises(ScoreGateError):
        compare(rows)


def test_twin_kind_may_flip_and_order_is_irrelevant():
    rows = make_rows()
    scrambled = sorted(rows, key=lambda r: r["id"][::-1])
    assert not check_gates(scrambled)
    # same-kind twins with equal gold, as when switch/stay flips between projects: no gate, scorer has no prompt hashes
    for r in rows:
        if (r["family"], r["project"], r["pair"]) == (3, 1, 1):
            r["gold"] = 1 - r["gold"]
    assert not check_gates(rows)
    compare(rows)


def test_constant_answers_fail_pairs_without_raising():
    for c in (0, 1):
        out = compare(make_rows(arm_fn=lambda a, r, c=c: c))
        for arm in ARMS:
            assert out["arms"][arm]["pairs"] == {"k": 0, "n": 128, "rate": 0.0}
            assert out["arms"][arm]["singles"]["k"] == 128
        assert out["primary"]["estimate"] == 0.0
        assert out["primary"]["verdict"] == "inconclusive"
        json.dumps(out)


def test_empty_and_non_list_rejected():
    for bad in ([], None, "rows", [1]):
        with pytest.raises(ScoreGateError):
            compare(bad)
