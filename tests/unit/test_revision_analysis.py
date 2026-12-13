import copy
import json
import random

import pytest

from lab.revision import analysis as A


def P(js, margin, review, placebo):
    return {"js": js, "margin": margin, "review": review, "placebo": placebo}


def row(
    seed=1, picks=None, choices=(0, 0, 0), revised=(0, 0, 0), current=None, future=None, nr=(0, 0, 0), nc=(0, 0, 0)
):
    return {
        "seed": seed,
        "picks": picks or {"js": 0, "margin": 0, "review": 0, "placebo": 0},
        "choices": list(choices),
        "revised": list(revised),
        "current": list(current if current is not None else range(8)),
        "future": list(future if future is not None else range(8)),
        "next_raw": list(nr),
        "next_corrected": list(nc),
    }


# From choices 000 (index 0, profit 10): slot0 flip -> 100 (index 4)=3, slot1 -> 010 (index 2)=7,
# slot2 -> 001 (index 1)=14. Gains -7, -3, +4: only slot 2 is a positive flip.
CUR = [10, 14, 7, 0, 3, 0, 0, 0]


def test_binary_index_order():
    assert [
        A.plan_index(b)
        for b in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
    ] == list(range(8))
    # table entry equals its own index, so profit change identifies the indexing used
    r = row(current=range(8), choices=(0, 1, 1), revised=(1, 1, 1), picks=P(js=0, margin=1, review=2, placebo=0))
    out = A.summarize([r])
    assert out["selectors"]["js"]["immediate"]["mean_delta"] == 7 - 3  # 111 minus 011
    assert out["selectors"]["margin"]["immediate"]["mean_delta"] == 0  # revised equals choice at slot 1
    # flips of 011: slot0 -> 111 (+4), slot1 -> 001 (-2), slot2 -> 010 (-1)
    assert out["diagnostics"]["best_flip"]["localization"]["positive_k"] == 1
    assert out["selectors"]["js"]["localization"]["positive_k"] == 1
    assert out["selectors"]["margin"]["localization"]["harm_k"] == 1


def test_localization_counts_and_oracles():
    picks = P(js=2, margin=0, review=1, placebo=2)
    out = A.summarize([row(picks=picks, current=CUR)])
    s = out["selectors"]
    assert (s["js"]["localization"]["positive_k"], s["js"]["localization"]["best_positive_k"]) == (1, 1)
    assert (s["margin"]["localization"]["positive_k"], s["margin"]["localization"]["harm_k"]) == (0, 1)
    assert s["review"]["localization"]["harm_k"] == 1
    d = out["diagnostics"]
    assert d["first"]["localization"]["harm_k"] == 1
    assert d["last"]["localization"]["positive_k"] == 1
    assert d["best_flip"]["localization"]["best_positive_k"] == 1
    assert d["uniform"]["localization"]["positive_k"] == pytest.approx(1 / 3)
    assert d["uniform"]["localization"]["harm_k"] == pytest.approx(2 / 3)


def test_ties_all_count_as_best_and_best_flip_takes_first():
    cur = [10, 14, 14, 0, 3, 0, 0, 0]  # slots 2 and 1 both +4, slot 0 -7
    out = A.summarize([row(current=cur, picks=P(js=1, margin=2, review=0, placebo=0))])
    assert out["selectors"]["js"]["localization"]["best_positive_k"] == 1
    assert out["selectors"]["margin"]["localization"]["best_positive_k"] == 1
    assert out["selectors"]["review"]["localization"]["best_positive_k"] == 0
    assert out["diagnostics"]["best_flip"]["localization"]["tie_k"] == 1
    # non-best positive: slot 1 is +1, slot 2 is +4
    cur = [10, 14, 11, 0, 3, 0, 0, 0]
    out = A.summarize([row(current=cur, picks=P(js=1, margin=2, review=0, placebo=0))])
    assert out["selectors"]["js"]["localization"]["positive_k"] == 1
    assert out["selectors"]["js"]["localization"]["best_positive_k"] == 0
    assert out["selectors"]["margin"]["localization"]["best_positive_k"] == 1
    assert out["diagnostics"]["best_flip"]["localization"]["tie_k"] == 0


def test_no_positive_flip_is_a_miss_for_everyone():
    cur = [10, 1, 2, 3, 4, 5, 6, 7]  # every flip from 000 hurts
    out = A.summarize([row(current=cur)])
    assert out["diagnostics"]["best_flip"]["localization"]["any_positive_k"] == 0
    for sel in list(out["selectors"].values()) + [out["diagnostics"]["best_flip"], out["diagnostics"]["uniform"]]:
        assert sel["localization"]["positive_k"] == 0 and sel["localization"]["best_positive_k"] == 0
    assert out["diagnostics"]["best_flip"]["localization"]["harm_k"] == 1
    # flat table: neutral, not harm and not positive
    out = A.summarize([row(current=[5] * 8)])
    assert out["selectors"]["js"]["localization"]["neutral_k"] == 1
    assert out["selectors"]["js"]["localization"]["harm_k"] == 0


def test_immediate_gains_harms_unchanged_and_all_write():
    rows = [
        row(1, picks=P(js=2, margin=0, review=1, placebo=1), current=CUR, revised=(0, 1, 1)),  # slot2 revised 0->1 : +4
        row(2, picks=P(js=0, margin=1, review=1, placebo=2), current=CUR, revised=(1, 1, 0)),
        row(3, picks=P(js=0, margin=0, review=0, placebo=0), current=CUR, revised=(0, 0, 0)),
    ]
    out = A.summarize(rows)
    im = out["selectors"]["js"]["immediate"]
    # row1: 000 -> 001 gains 4; row2: slot0 revised 0->1 = 100 -> 3 - 10 = -7; row3 unchanged
    assert (im["gains"], im["harms"], im["unchanged"], im["changed"], im["zero_changed"]) == (1, 1, 1, 2, 0)
    assert im["total_delta"] == -3 and im["mean_delta"] == pytest.approx(-1)
    assert im["mean_profit"] == pytest.approx((14 + 3 + 10) / 3)
    # row1 revised (0,1,1)->index 3 = 0, row2 (1,1,0)->index 6 = 0
    aw = out["diagnostics"]["all_write"]["immediate"]
    assert (aw["gains"], aw["harms"], aw["unchanged"]) == (0, 2, 1) and aw["total_delta"] == -20
    assert out["diagnostics"]["all_write"]["localization"] is None
    nw = out["diagnostics"]["no_write"]["immediate"]
    assert nw["total_delta"] == 0 and nw["changed"] == 0 and nw["unchanged"] == 3
    # a changed choice with zero profit effect is neither gain nor harm
    z = A.summarize([row(current=[5] * 8, revised=(0, 0, 1), picks=P(js=2, margin=2, review=2, placebo=2))])
    zi = z["selectors"]["js"]["immediate"]
    assert (zi["changed"], zi["zero_changed"], zi["gains"], zi["harms"]) == (1, 1, 0, 0)


def test_future_vs_no_write_and_diagnostics():
    fut = [0, 5, 9, 1, 2, 3, 4, 6]
    # no-write 000 -> 0. corrected differs in slots 1 (->010: 9) and 2 (->001: 5); slot 0 unchanged
    r = row(future=fut, nr=(0, 0, 0), nc=(0, 1, 1), picks=P(js=1, margin=2, review=0, placebo=0))
    out = A.summarize([r])
    f = out["selectors"]["js"]["future"]
    assert f["mean_profit"] == 9 and f["mean_delta"] == 9 and f["gains"] == 1
    assert out["selectors"]["margin"]["future"]["mean_profit"] == 5
    rv = out["selectors"]["review"]["future"]
    assert rv["unchanged"] == 1 and rv["mean_delta"] == 0 and rv["mean_profit"] == 0
    d = out["diagnostics"]
    assert d["future_best"]["future"]["mean_profit"] == 9
    assert d["future_best"]["localization"] is None and d["future_best"]["immediate"] is None
    assert d["no_write"]["future"]["mean_profit"] == 0
    assert d["uniform"]["future"]["mean_profit"] == pytest.approx((0 + 9 + 5) / 3)
    assert d["all_write"]["future"]["mean_profit"] == fut[3]  # 011
    # harm when the corrected value hurts
    r = row(future=[8, 5, 2, 0, 0, 0, 0, 0], nr=(0, 0, 0), nc=(0, 1, 1), picks=P(js=1, margin=2, review=0, placebo=0))
    assert A.summarize([r])["selectors"]["js"]["future"]["harms"] == 1


def test_future_metrics_independent_of_current_season():
    base = row(
        future=[0, 5, 9, 1, 2, 3, 4, 6],
        nr=(0, 0, 0),
        nc=(0, 1, 1),
        picks=P(js=1, margin=2, review=0, placebo=1),
        current=CUR,
    )
    other = copy.deepcopy(base)
    other["current"] = [3, 1, 4, 1, 5, 9, 2, 6]
    other["choices"] = [1, 0, 1]
    other["revised"] = [0, 0, 0]
    a, b = A.summarize([base]), A.summarize([other])
    assert a["selectors"]["js"]["future"] == b["selectors"]["js"]["future"]
    assert a["selectors"]["js"]["immediate"] != b["selectors"]["js"]["immediate"]
    assert a["diagnostics"]["future_best"] == b["diagnostics"]["future_best"]
    assert a["comparisons"]["transfer_js_vs_margin"] == b["comparisons"]["transfer_js_vs_margin"]
    # and picks of a selector only choose the slot; changing the future table changes only future outputs
    third = copy.deepcopy(base)
    third["future"] = [1] * 8
    c = A.summarize([third])
    assert c["selectors"]["js"]["immediate"] == a["selectors"]["js"]["immediate"]
    assert c["selectors"]["js"]["localization"] == a["selectors"]["js"]["localization"]


def _cohort(n, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        picks = {k: rng.randrange(3) for k in ("js", "margin", "review", "placebo", "extra")}
        rows.append(
            row(
                100 + i,
                picks=picks,
                choices=[rng.randrange(2) for _ in range(3)],
                revised=[rng.randrange(2) for _ in range(3)],
                current=[rng.randrange(-20, 60) for _ in range(8)],
                future=[rng.randrange(-20, 60) for _ in range(8)],
                nr=[rng.randrange(2) for _ in range(3)],
                nc=[rng.randrange(2) for _ in range(3)],
            )
        )
    return rows


def test_comparisons_schema_signs_and_determinism():
    rows = _cohort(128)
    out = A.summarize(rows)
    assert out == A.summarize(rows)
    assert out["n_farms"] == 128 and out["seeds"] == list(range(100, 228))
    assert out["n_boot"] == 10000 and out["boot_seed"] == 0
    assert out["selector_names"] == ["extra", "js", "margin", "placebo", "review"]
    assert set(out["comparisons"]) == {
        "localization_js_vs_margin",
        "localization_js_vs_review",
        "localization_js_vs_placebo",
        "transfer_js_vs_margin",
        "transfer_js_vs_no_write",
    }
    assert out["comparisons"]["localization_js_vs_margin"]["role"] == "primary"
    assert out["comparisons"]["transfer_js_vs_no_write"]["role"] == "secondary"
    c = out["comparisons"]["localization_js_vs_margin"]
    assert c["n_a_greater"] + c["n_b_greater"] + c["n_equal"] == 128
    assert c["mean_diff"] == pytest.approx(
        (
            out["selectors"]["js"]["localization"]["positive_k"]
            - out["selectors"]["margin"]["localization"]["positive_k"]
        )
        / 128
    )
    t = out["comparisons"]["transfer_js_vs_no_write"]
    assert t["mean_diff"] == pytest.approx(out["selectors"]["js"]["future"]["mean_delta"])
    assert t["lo"] <= t["mean_diff"] <= t["hi"]
    json.dumps(out, allow_nan=False)
    for diag in out["diagnostics"].values():
        for blk in diag.values():
            assert blk is None or isinstance(blk, dict)


def test_verdict_supports_contradicts_cannot_tell():
    good = [row(i, picks=P(js=2, margin=0, review=0, placebo=0), current=CUR) for i in range(1, 11)]
    c = A.summarize(good)["comparisons"]["localization_js_vs_margin"]
    assert (c["verdict"], c["n_a_greater"], c["lo"], c["hi"]) == ("supports", 10, 1.0, 1.0)
    bad = [row(i, picks=P(js=0, margin=2, review=0, placebo=0), current=CUR) for i in range(1, 11)]
    assert A.summarize(bad)["comparisons"]["localization_js_vs_margin"]["verdict"] == "contradicts"
    same = [row(i, current=CUR) for i in range(1, 11)]
    c = A.summarize(same)["comparisons"]["localization_js_vs_margin"]
    assert c["verdict"] == "cannot_tell" and c["n_equal"] == 10 and c["mean_diff"] == 0
    # single farm still valid and finite
    json.dumps(A.summarize([row()]), allow_nan=False)


def bad(**kw):
    r = row()
    r.update(kw)
    return r


@pytest.mark.parametrize(
    "rows",
    [
        [],
        None,
        [row(2), row(1)],
        [row(1), row(1)],
        [row(1), row(2, picks={"js": 0, "margin": 0, "review": 0, "placebo": 0, "extra": 1})],
        [bad(seed=True)],
        [bad(seed=1.0)],
        [bad(picks={"js": 0, "margin": 0, "review": 0})],
        [bad(picks={"js": 3, "margin": 0, "review": 0, "placebo": 0})],
        [bad(picks={"js": -1, "margin": 0, "review": 0, "placebo": 0})],
        [bad(picks={"js": 1.0, "margin": 0, "review": 0, "placebo": 0})],
        [bad(picks={"js": True, "margin": 0, "review": 0, "placebo": 0})],
        [bad(picks={"js": 0, "margin": 0, "review": 0, "placebo": 0, "first": 1})],
        [bad(picks=[0, 0, 0])],
        [bad(choices=[0, 0])],
        [bad(choices=[0, 2, 0])],
        [bad(revised=[0, 0, True])],
        [bad(current=[0] * 7)],
        [bad(current=[0.5] * 8)],
        [bad(future=[float("nan")] * 8)],
        [bad(next_raw=[0, 0, 0, 0])],
        [bad(next_corrected="000")],
        [{k: v for k, v in row().items() if k != "future"}],
        [{**row(), "extra": 1}],
        ["nope"],
    ],
)
def test_invalid_data_fails_closed(rows):
    with pytest.raises(ValueError):
        A.summarize(rows)
