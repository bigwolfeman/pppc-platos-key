"""Freeze and join of the field-view arms, on fabricated rows and margins only."""

import copy
import math
import re

import numpy as np
import pytest

from lab.field_views import join, score
from lab.field_views.join import JoinError, freeze, lexical_margins, merge
from lab.field_views.score import ARMS, compare

WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta", "zeta", "lambda"]


def prompt(ctx, river, stone, stone_first=False):
    opts = [f"River: {river}", f"Stone: {stone}"]
    if stone_first:
        opts.reverse()
    return "\n".join([f"Context: {ctx}", *opts, "Reply with River or Stone."])


def make_inputs(n_practice=60, n_question=8, seed=0, stream="bank2", qt=None):
    """Random fabricated rows of one stream; margins random; some tied and some identical rows."""
    rng = np.random.default_rng(seed)

    def text(k=4):
        return " ".join(rng.choice(WORDS, k)) + f" {int(rng.integers(0, 50))}"

    practice, training = [], []
    for i in range(n_practice):
        distinct = i % 9 != 4
        reward = [float(rng.integers(0, 2)), float(rng.integers(0, 2))]
        if not distinct:
            reward = [reward[0], reward[0]]
        practice.append(
            {
                "id": f"p{i}",
                "stream": stream,
                "t": i + 1,
                "prompt": prompt(text(), text(), text(), bool(i % 2)),
                "reward": reward,
                "distinct": distinct,
            }
        )
        if distinct:
            training.append({"id": f"p{i}", "margins": {"native": float(rng.normal())}})
    questions, single, multi = [], [], []
    for i in range(n_question):
        distinct = i != 3
        t = int(rng.integers(0, n_practice + 1)) if qt is None else qt
        questions.append(
            {"id": f"q{i}", "stream": stream, "t": t, "prompt": prompt(text(), text(), text()), "distinct": distinct}
        )
        if distinct:
            native = float(rng.normal())
            single.append(
                {"id": f"q{i}", "margins": {k: float(rng.normal()) for k in join.SINGLE_KEYS} | {"native": native}}
            )
            multi.append(
                {"id": f"q{i}", "margins": {k: float(rng.normal()) for k in join.MULTI_KEYS} | {"native": native}}
            )
    return practice, questions, training, single, multi


def fails(match, *args, **kw):
    with pytest.raises(JoinError, match=match):
        freeze(*args, **kw)


# ------------------------------------------------------------------ reference lexical model
def ref_tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def ref_lexical(practice, native, t, q_prompt, q_native):
    """One query at a time with explicit flattened outer-product features and an explicit weight vector."""
    snap = 20 * (t // 20)
    rows = [r for r in practice if r["t"] <= snap and r["distinct"] and r["reward"][0] != r["reward"][1]]
    if not rows:
        return q_native
    split = lambda p: (
        p.split("\n")[0][len("Context: ") :],
        {ln.split(": ", 1)[0]: ln.split(": ", 1)[1] for ln in p.split("\n")[1:3]},
    )
    vocab = sorted(
        {tok for r in rows for ln in r["prompt"].split("\n")[:3] for tok in ref_tokens(ln.split(": ", 1)[1])}
    )

    def vec(text):
        v = np.array([ref_tokens(text).count(w) for w in vocab], dtype=float)
        return v

    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n else v

    def phi(p):
        ctx, opts = split(p)
        return np.kron(unit(vec(opts["Stone"]) - vec(opts["River"])), unit(vec(ctx))).reshape(-1)

    feats = np.array([phi(r["prompt"]) for r in rows])
    y = np.array([float(r["reward"][1] > r["reward"][0]) for r in rows])
    prior = np.array([native[r["id"]] for r in rows])
    w = np.zeros(feats.shape[1])
    for _ in range(8):
        z = prior + feats @ w
        w = w - 16 * ((1 / (1 + np.exp(-z)) - y) @ feats) / len(rows)
    return q_native + 2 * float(phi(q_prompt) @ w)


# ------------------------------------------------------------------ freeze: shape and rules
def test_freeze_shape_order_and_arms():
    practice, questions, training, single, multi = make_inputs()
    out = freeze(practice, questions, training, single, multi)
    assert [r["id"] for r in out] == [q["id"] for q in questions]
    assert len(set(ARMS)) == 13
    for r, q in zip(out, questions, strict=True):
        assert set(r) == {"id", "stream", "t", "distinct", "pred"}
        assert (r["stream"], r["t"], r["distinct"]) == (q["stream"], q["t"], q["distinct"])
        assert set(r["pred"]) == set(ARMS) and all(v in (0, 1) and type(v) is int for v in r["pred"].values())


def test_inputs_are_not_mutated():
    args = make_inputs()
    before = copy.deepcopy(args)
    freeze(*args)
    assert args == before


def test_margin_sign_and_tie_choose_river():
    practice, questions, training, single, multi = make_inputs(n_question=4)
    questions[3]["distinct"] = True
    single.append({"id": "q3", "margins": dict.fromkeys(join.SINGLE_KEYS, 0.0)})
    multi.append({"id": "q3", "margins": dict.fromkeys(join.MULTI_KEYS, 0.0)})
    by = {s["id"]: s for s in single}
    byM = {s["id"]: s for s in multi}
    for i, (a, b) in enumerate([(0.5, -0.5), (-1e-300, 1e-300), (0.0, 0.0), (-3.0, 3.0)]):
        by[f"q{i}"]["margins"].update(native=a, one_one=a, four_one=b, swap=0.0, rank2=-0.0)
        byM[f"q{i}"]["margins"].update(
            native=a, one_four=b, four_four=a, exchange=0.0, relist=b, double_gain=a, vote=b, combined=0.0
        )
    out = freeze(practice, questions, training, single, multi)
    p = [r["pred"] for r in out]
    assert [(r["native"], r["one_one"], r["four_one"]) for r in p] == [(1, 1, 0), (0, 0, 1), (0, 0, 0), (0, 0, 1)]
    assert all(r["swap"] == 0 and r["rank2"] == 0 and r["exchange"] == 0 and r["combined"] == 0 for r in p)
    assert [r["one_four"] for r in p] == [0, 1, 0, 1]
    assert [r["relist"] for r in p] == [0, 1, 0, 1] and [r["vote"] for r in p] == [0, 1, 0, 1]
    assert [r["four_four"] for r in p] == [1, 0, 0, 0] and [r["double_gain"] for r in p] == [1, 0, 0, 0]


def test_each_arm_reads_its_own_margin():
    practice, questions, training, single, multi = make_inputs(n_question=2)
    questions[1]["distinct"] = False
    questions[0]["distinct"] = True
    single, multi = single[:1], multi[:1]
    assert single[0]["id"] == "q0"
    for key in (join.SINGLE_KEYS | join.MULTI_KEYS) - {"native"}:
        s, m = copy.deepcopy(single), copy.deepcopy(multi)
        for d in (s[0], m[0]):
            d["margins"] = {k: (-1.0 if k != "native" else 0.0) for k in d["margins"]}
        (s if key in join.SINGLE_KEYS else m)[0]["margins"][key] = 1.0
        pred = freeze(practice, questions, training, s, m)[0]["pred"]
        assert [a for a in ARMS if pred[a] and a != "lexical"] == [key]


def test_identical_actions_bypass_every_arm():
    practice, questions, training, single, multi = make_inputs()
    out = freeze(practice, questions, training, single, multi)
    same = [r for r in out if not r["distinct"]]
    assert same and all(set(r["pred"].values()) == {0} for r in same)
    # Even with huge positive margins nothing is read for an identical pair.
    assert all(q["id"] != "q3" for q in single)


def test_identical_practice_rows_never_supervise():
    # Identical rows with unequal rewards (a broken adapter would do this) still carry no learning credit.
    practice, questions, training, single, multi = make_inputs(n_practice=40, qt=40)
    ref = freeze(practice, questions, training, single, multi)
    for r in practice:
        if not r["distinct"]:
            r["reward"] = [0.0, 1.0]
    assert freeze(practice, questions, training, single, multi) == ref


# ------------------------------------------------------------------ freeze: gates
def test_rejects_missing_and_extra_ids():
    base = make_inputs()
    for pos, name in ((2, "training"), (3, "single"), (4, "multi")):
        for change in ("drop", "extra", "dup", "nonstring"):
            args = copy.deepcopy(base)
            lst = args[pos]
            if change == "drop":
                lst.pop()
            elif change == "extra":
                lst.append({"id": "ghost", "margins": copy.deepcopy(lst[0]["margins"])})
            elif change == "dup":
                lst.append(copy.deepcopy(lst[0]))
            else:
                lst[0]["id"] = 5
            fails(name, *args)


def test_identical_item_ids_are_extra_in_single_and_multi():
    args = make_inputs()
    args[3].append({"id": "q3", "margins": copy.deepcopy(args[3][0]["margins"])})
    fails("single ids differ", *args)


def test_rejects_wrong_margin_keys_and_nonfinite():
    base = make_inputs()
    for pos in (2, 3, 4):
        args = copy.deepcopy(base)
        args[pos][0]["margins"]["lexical"] = 0.0
        fails("keys must be exactly", *args)
        args = copy.deepcopy(base)
        args[pos][0]["margins"].pop("native")
        fails("keys must be exactly", *args)
        for bad in (math.nan, math.inf, -math.inf, True, "1.0", None):
            args = copy.deepcopy(base)
            args[pos][1]["margins"]["native"] = bad
            if pos != 2:  # keep native equal so the first failure is the type
                args[7 - pos if pos == 3 else 3][1]["margins"]["native"] = bad
            fails("finite number", *args)
    args = copy.deepcopy(base)
    args[3][0]["margins"]["swap"] = math.nan
    fails("finite number", *args)
    args = copy.deepcopy(base)
    args[4][0]["margins"]["combined"] = math.inf
    fails("finite number", *args)


def test_extra_item_keys_are_ignored_and_native_must_match_exactly():
    practice, questions, training, single, multi = make_inputs()
    ref = freeze(practice, questions, training, single, multi)
    for lst in (training, single, multi):
        for item in lst:
            item["note"] = "ignored"
    assert freeze(practice, questions, training, single, multi) == ref
    multi[0]["margins"]["native"] = np.nextafter(multi[0]["margins"]["native"], 10.0)
    fails("native margin differs", practice, questions, training, single, multi)


def test_rejects_metadata_leakage_and_role_overlap():
    base = make_inputs()
    for key, val in (
        ("reward", [1, 0]),
        ("baseline", 0),
        ("group", "0"),
        ("category", "hidden"),
        ("form", "single"),
        ("window", 1),
    ):
        args = copy.deepcopy(base)
        args[1][0][key] = val
        fails("fields differ", *args)
    args = copy.deepcopy(base)
    args[0][0]["group"] = "0"
    fails("fields differ", *args)
    args = copy.deepcopy(base)
    del args[1][0]["distinct"]
    fails("fields differ", *args)
    args = copy.deepcopy(base)
    args[1][0]["id"] = args[0][0]["id"]
    fails("share ids", *args)
    args = copy.deepcopy(base)
    args[1][1]["id"] = args[1][0]["id"]
    fails("duplicate id", *args)


def test_rejects_bad_t():
    base = make_inputs(n_practice=60)
    for bad in (-1, 61, 1.0, True, "20", None):
        args = copy.deepcopy(base)
        args[1][0]["t"] = bad
        fails("t must be an int|outside", *args)
    for edit in (
        lambda p: p[5].update(t=7),
        lambda p: p.pop(5),
        lambda p: p[0].update(t=0),
        lambda p: p[3].update(t=4.0),
    ):
        args = copy.deepcopy(base)
        edit(args[0])
        fails("1-based positions|t must be an int", *args)
    args = copy.deepcopy(base)
    args[0][3]["t"] = True
    fails("t must be an int", *args)


def test_rejects_bad_rows():
    base = make_inputs()
    cases = [
        (0, lambda r: r.update(stream="bank9"), "bad stream"),
        (0, lambda r: r.update(reward=[math.nan, 0.0]), "reward"),
        (0, lambda r: r.update(reward=[1.0]), "reward"),
        (0, lambda r: r.update(reward=[True, 0.0]), "reward"),
        (0, lambda r: r.update(distinct=1), "distinct"),
        (0, lambda r: r.update(prompt=None), "prompt"),
        (0, lambda r: r.update(id=""), "id"),
        (1, lambda r: r.update(distinct="yes"), "distinct"),
        (1, lambda r: r.update(stream="farm"), "no practice rows for stream"),
    ]
    for pos, edit, msg in cases:
        args = copy.deepcopy(base)
        edit(args[pos][0])
        fails(msg, *args)
    for pos in (0, 1):
        args = copy.deepcopy(base)
        args[pos][0]["prompt"] = "Context: x\nRiver: a\nStone: b"
        fails("four-line", *args)
        args = copy.deepcopy(base)
        args[pos][0]["prompt"] = prompt("x", "a", "b").replace("River: a", "Stone: a")
        fails("River|Stone", *args)
    args = list(copy.deepcopy(base))
    args[0] = []
    fails("non-empty", *args)


def test_empty_streams_are_independent():
    p1, q1, t1, s1, m1 = make_inputs(stream="bank2", seed=1)
    p2, q2, t2, s2, m2 = make_inputs(stream="bank3", seed=2)
    for lst in (p2, q2, t2, s2, m2):
        for item in lst:
            item["id"] = "x" + item["id"]
    out = freeze(p1 + p2, q1 + q2, t1 + t2, s1 + s2, m1 + m2)
    assert out[: len(q1)] == freeze(p1, q1, t1, s1, m1)
    assert out[len(q1) :] == freeze(p2, q2, t2, s2, m2)


# ------------------------------------------------------------------ lexical
def lex_pred_margins(practice, questions, training, single):
    """Lexical margins from the library for the distinct questions, in question order."""
    nat = {t["id"]: t["margins"]["native"] for t in training}
    nq = {s["id"]: s["margins"]["native"] for s in single}
    qs = [q for q in questions if q["distinct"]]
    return qs, lexical_margins(practice, nat, [(q["t"], q["prompt"], nq[q["id"]]) for q in qs]), nat, nq


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_lexical_gram_equals_explicit_outer_product_model(seed):
    practice, questions, training, single, _multi = make_inputs(n_practice=90, n_question=12, seed=seed)
    qs, got, nat, nq = lex_pred_margins(practice, questions, training, single)
    want = [ref_lexical(practice, nat, q["t"], q["prompt"], nq[q["id"]]) for q in qs]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
    assert len({20 * (q["t"] // 20) for q in qs}) > 1  # several snapshots were exercised
    assert np.abs(np.array(want) - np.array([nq[q["id"]] for q in qs])).max() > 1e-3  # and the model moved


def test_lexical_closed_form_one_row():
    # One strict row. context unit: 'a b' -> (1,1)/sqrt2, option diff: Stone 'x' minus River 'y' -> (1,-1)/sqrt2.
    practice = [
        {"id": "p", "stream": "farm", "t": 1, "prompt": prompt("a b", "y", "x"), "reward": [0.0, 1.0], "distinct": True}
    ]
    prior = 0.3
    a = 0.0
    for _ in range(8):  # K[0,0] = 1; mean over one row
        a -= 16 * (1 / (1 + math.exp(-(prior + a))) - 1.0)
    # query: same context, same option -> kernel 1; identical text but t < 20 means snapshot 0: native only
    out = lexical_margins(
        practice, {"p": prior}, [(0, prompt("a b", "y", "x"), 0.1), (20, prompt("a b", "y", "x"), 0.1)]
    )
    assert out[0] == 0.1
    assert out[1] == pytest.approx(0.1 + 2 * a, abs=1e-12)
    # Opposite options flip the sign of the feature; an orthogonal context adds nothing.
    out = lexical_margins(
        practice, {"p": prior}, [(20, prompt("a b", "x", "y"), 0.1), (20, prompt("c d", "y", "x"), 0.1)]
    )
    assert out[0] == pytest.approx(0.1 - 2 * a, abs=1e-12)
    assert out[1] == 0.1
    # Half overlap: 'z' is out of vocabulary and dropped first, so the unit context is (1, 0); its dot with
    # the training context (1, 1)/sqrt2 is 1/sqrt2.
    out = lexical_margins(practice, {"p": prior}, [(20, prompt("a z", "y", "x"), 0.0)])
    assert out[0] == pytest.approx(2 * a / math.sqrt(2), abs=1e-12)


def test_lexical_oov_is_dropped_before_unit_normalization():
    practice = [
        {"id": "p", "stream": "farm", "t": 1, "prompt": prompt("a b", "y", "x"), "reward": [0.0, 1.0], "distinct": True}
    ]
    a = 0.0
    for _ in range(8):
        a -= 16 * (1 / (1 + math.exp(-a)) - 1.0)
    got = lexical_margins(practice, {"p": 0.0}, [(20, prompt("a z z z", "y", "x"), 0.0)])[0]
    assert got == pytest.approx(2 * a / math.sqrt(2), abs=1e-12)  # context (1,0): dot with (1,1)/sqrt2


def test_lexical_learns_a_visible_preference_where_native_ties():
    # Stone's body says 'solid' in every winning row and River's 'liquid'; one shared context word links them.
    practice, training = [], []
    for i in range(40):
        stone_wins = i % 2 == 0
        good, bad = "solid", "liquid"
        practice.append(
            {
                "id": f"p{i}",
                "stream": "bank2",
                "t": i + 1,
                "prompt": prompt("shared", bad if stone_wins else good, good if stone_wins else bad),
                "reward": [0.0, 1.0] if stone_wins else [1.0, 0.0],
                "distinct": True,
            }
        )
        training.append({"id": f"p{i}", "margins": {"native": 0.0}})
    questions = [
        {"id": "a", "stream": "bank2", "t": 40, "prompt": prompt("shared", "liquid", "solid"), "distinct": True},
        {"id": "b", "stream": "bank2", "t": 40, "prompt": prompt("shared", "solid", "liquid"), "distinct": True},
        {"id": "c", "stream": "bank2", "t": 19, "prompt": prompt("shared", "liquid", "solid"), "distinct": True},
    ]
    single = [{"id": q["id"], "margins": dict.fromkeys(join.SINGLE_KEYS, 0.0)} for q in questions]
    multi = [{"id": q["id"], "margins": dict.fromkeys(join.MULTI_KEYS, 0.0)} for q in questions]
    out = freeze(practice, questions, training, single, multi)
    # Balanced, so the weight is about zero; this checks only that ties still pick River and nothing breaks.
    assert [r["pred"]["native"] for r in out] == [0, 0, 0]
    # Make the preference one-sided: Stone with 'solid' always wins.
    for p in practice:
        p["prompt"] = prompt("shared", "liquid", "solid")
        p["reward"] = [0.0, 1.0]
    out = freeze(practice, questions, training, single, multi)
    assert [r["pred"]["lexical"] for r in out] == [1, 0, 0]  # t 19 -> snapshot 0, no memory, native tie


def test_lexical_no_strict_preferences_returns_native():
    practice, questions, training, single, _multi = make_inputs(n_practice=60, n_question=8, qt=60)
    for r in practice:
        r["reward"] = [r["reward"][0], r["reward"][0]]
    qs, got, _nat, nq = lex_pred_margins(practice, questions, training, single)
    np.testing.assert_array_equal(got, [nq[q["id"]] for q in qs])


def test_lexical_snapshot_zero_and_flooring():
    practice, questions, training, single, _multi = make_inputs(n_practice=60, n_question=8)
    for q, t in zip(questions, (0, 19, 20, 39, 40, 59, 60, 5), strict=True):
        q["t"] = t
    qs, got, _nat, nq = lex_pred_margins(practice, questions, training, single)
    base = {q["id"]: m for q, m in zip(qs, got, strict=True)}
    # Moving t within a snapshot window changes nothing.
    for q, t in zip(questions, (7, 0, 33, 20, 55, 40, 60, 19), strict=True):
        q["t"] = t
    qs2, got2, _, _ = lex_pred_margins(practice, questions, training, single)
    assert {q["id"]: m for q, m in zip(qs2, got2, strict=True)} == base
    # Snapshot 0 is the native margin.
    assert base["q0"] == nq["q0"]


def test_lexical_no_as_of_leakage():
    practice, questions, training, single, multi = make_inputs(n_practice=80, n_question=10, qt=40)
    ref = freeze(practice, questions, training, single, multi)
    lex_ref = lex_pred_margins(practice, questions, training, single)[1]
    # Change rewards, prompts and native margins of every later practice row: vocabulary and fit must not move.
    p2, t2 = copy.deepcopy(practice), copy.deepcopy(training)
    rng = np.random.default_rng(5)
    for r in p2:
        if r["t"] > 40:
            r["reward"] = [r["reward"][1], r["reward"][0] + 1.0]
            r["prompt"] = prompt("omega novel", "brandnew token", "other unseen 99")
    for item in t2:
        if int(item["id"][1:]) + 1 > 40:
            item["margins"]["native"] = float(rng.normal() * 50)
    assert freeze(p2, questions, t2, single, multi) == ref
    assert lex_pred_margins(p2, questions, t2, single)[1].tolist() == lex_ref.tolist()
    # A change at or before the snapshot may matter.
    p3 = copy.deepcopy(practice)
    for r in p3:
        if r["t"] <= 40 and r["reward"][0] != r["reward"][1]:
            r["reward"] = [r["reward"][1], r["reward"][0]]
    assert lex_pred_margins(p3, questions, training, single)[1].tolist() != lex_ref.tolist()


def test_lexical_vocab_comes_only_from_strict_rows():
    # A tied-reward row and an identical row contribute no vocabulary: with only unseen words in them nothing changes.
    practice = [
        {
            "id": "p1",
            "stream": "bank2",
            "t": 1,
            "prompt": prompt("a b", "y", "x"),
            "reward": [0.0, 1.0],
            "distinct": True,
        },
        {
            "id": "p2",
            "stream": "bank2",
            "t": 2,
            "prompt": prompt("q r", "s", "u"),
            "reward": [1.0, 1.0],
            "distinct": True,
        },
    ]
    nat = {"p1": 0.0, "p2": 0.0}
    query = [(20, prompt("a q q", "y", "x"), 0.0)]
    with_tied = lexical_margins(practice, nat, query)
    only_strict = lexical_margins(practice[:1], nat, query)
    assert with_tied.tolist() == only_strict.tolist() != [0.0]
    # 'q' is out of the vocabulary even though a tied row contains it: context (1,0), not (1, 2)/sqrt5.
    assert with_tied[0] == pytest.approx(2 * _one_row_a() / math.sqrt(2), abs=1e-12)


def _one_row_a():
    a = 0.0
    for _ in range(8):
        a -= 16 * (1 / (1 + math.exp(-a)) - 1.0)
    return a


def test_lexical_tokens_and_digits():
    assert join._tokens("Pay $1,200.50 to ACC-77!") == ["pay", "1", "200", "50", "to", "acc", "77"]
    practice = [
        {
            "id": "p",
            "stream": "bank2",
            "t": 1,
            "prompt": prompt("Pay $50.", "No!", "Yes"),
            "reward": [0.0, 1.0],
            "distinct": True,
        }
    ]
    a = lexical_margins(practice, {"p": 0.0}, [(20, prompt("PAY 50", "no", "YES"), 0.0)])
    b = lexical_margins(practice, {"p": 0.0}, [(20, prompt("pay--50", "no..", "yes??"), 0.0)])
    assert a[0] == pytest.approx(b[0]) and a[0] != 0.0


def test_lexical_ignores_listing_order_and_labels():
    practice, questions, training, single, _multi = make_inputs(n_practice=60, n_question=6, qt=60)
    a = lex_pred_margins(practice, questions, training, single)[1]
    for q in questions:
        q["prompt"] = prompt(*(re.sub(r"^\w+: ", "", ln) for ln in q["prompt"].split("\n")[:3]), stone_first=True)
    b = lex_pred_margins(practice, questions, training, single)[1]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_lexical_is_independent_of_input_order_and_other_arms():
    practice, questions, training, single, multi = make_inputs(n_practice=60, n_question=6, qt=60)
    ref = freeze(practice, questions, training, single, multi)
    out = freeze(practice[::-1], questions, training[::-1], single[::-1], multi[::-1])
    assert out == ref


def test_lexical_empty_vocabulary_and_zero_features():
    practice = [
        {
            "id": "p",
            "stream": "bank2",
            "t": 1,
            "prompt": prompt("!!", "??", ".."),
            "reward": [0.0, 1.0],
            "distinct": True,
        }
    ]
    out = lexical_margins(practice, {"p": 0.25}, [(20, prompt("!!", "??", ".."), 0.5)])
    assert out.tolist() == [0.5]


def test_lexical_is_vectorized_enough_for_the_full_streams():
    # 600 practice rows and 551 questions: must finish quickly (a loop per query and prefix would not).
    import time

    practice, questions, training, single, multi = make_inputs(n_practice=600, n_question=551, seed=9)
    start = time.perf_counter()
    freeze(practice, questions, training, single, multi)
    assert time.perf_counter() - start < 20


# ------------------------------------------------------------------ merge
def fabricate_run():
    """Full-coverage frozen and truth rows for score.compare (sealed counts and windows)."""
    frozen, truth = [], []
    for stream, total, wins in (("bank2", 387, 5), ("bank3", 551, 6)):
        for i in range(total):
            ident = f"{stream}-{i}"
            pred = {a: (i + k) % 2 for k, a in enumerate(ARMS)}
            frozen.append({"id": ident, "stream": stream, "t": 20 * (i % 10), "distinct": True, "pred": pred})
            truth.append(
                {
                    "id": ident,
                    "stream": stream,
                    "t": 20 * (i % 10),
                    "reward": [1.0, 0.0] if i % 3 else [0.0, 1.0],
                    "baseline": i % 2,
                    "group": str(i % wins),
                    "category": "fully_specified" if i % 4 == 3 else "hidden",
                    "form": ("single", "legs", "lines")[i % 3],
                }
            )
    for group in ("d3", "d5"):
        for i in range(20):
            ident = f"farm-{group}-{i}"
            pred = {a: (i + k) % 2 for k, a in enumerate(ARMS)}
            frozen.append({"id": ident, "stream": "farm", "t": 20, "distinct": i != 7, "pred": pred})
            same = i == 7
            truth.append(
                {
                    "id": ident,
                    "stream": "farm",
                    "t": 20,
                    "reward": [0.5, 0.5] if same else [1.0, 0.25],
                    "baseline": i % 2,
                    "group": group,
                    "category": "farm",
                    "form": "plan",
                    "success": [True, True] if same else [True, False],
                    "profit": [9.0, 9.0] if same else [10.0, 4.0],
                    "status": ["completed", "completed"],
                }
            )
    return frozen, truth


def test_merge_feeds_the_scorer_unchanged_inputs():
    frozen, truth = fabricate_run()
    before = copy.deepcopy((frozen, truth))
    rows = merge(frozen, truth)
    assert (frozen, truth) == before
    assert len(rows) == len(truth) and [r["id"] for r in rows] == [r["id"] for r in truth]
    assert all("status" not in r for r in rows)
    farm = [r for r in rows if r["stream"] == "farm"]
    assert all(set(r) == score.FARM_FIELDS for r in farm)
    assert all(set(r) == score.COMMON_FIELDS for r in rows if r["stream"] != "farm")
    assert next(r for r in rows if r["id"] == "farm-d3-7")["distinct"] is False
    out = compare(rows)  # compatibility only: the join itself never calls the scorer
    assert out["coverage"] == {"bank2": 387, "bank3": 551, "farm_d3": 20, "farm_d5": 20}
    rows[0]["pred"]["native"] ^= 1
    assert frozen[0]["pred"]["native"] == before[0][0]["pred"]["native"]  # pred was copied


def test_merge_does_not_call_the_scorer(monkeypatch):
    frozen, truth = fabricate_run()
    monkeypatch.setattr(score, "compare", lambda *a, **k: pytest.fail("scorer called"))
    merge(frozen, truth)


def test_merge_gates():
    frozen, truth = fabricate_run()

    def broke(msg, f=None, t=None, edit=None):
        f2, t2 = copy.deepcopy(frozen), copy.deepcopy(truth)
        if edit:
            edit(f2, t2)
        with pytest.raises(JoinError, match=msg):
            merge(f if f is not None else f2, t if t is not None else t2)

    broke("not frozen", edit=lambda f, t: f.pop(0))
    broke("without truth", edit=lambda f, t: t.pop(0))
    broke("duplicate", edit=lambda f, t: t.append(copy.deepcopy(t[0])))
    broke("stream differs", edit=lambda f, t: f[0].update(stream="bank3"))
    broke("t differs", edit=lambda f, t: f[0].update(t=f[0]["t"] + 20))
    broke("fields differ", edit=lambda f, t: t[0].update(extra=1))
    broke("fields differ", edit=lambda f, t: t[0].pop("form"))
    broke("fields differ", edit=lambda f, t: t[-1].pop("success"))
    broke("fields differ", edit=lambda f, t: t[0].update(status=["completed", "completed"]))  # bank has no status
    broke("fields differ", edit=lambda f, t: t[-1].pop("status"))
    broke("status must be", edit=lambda f, t: t[-1].update(status=["completed", "failed"]))
    broke("status must be", edit=lambda f, t: t[-1].update(status=["completed"]))
    broke("status must be", edit=lambda f, t: t[-1].update(status=("completed", "completed")))
    broke("status must be", edit=lambda f, t: t[-1].update(status="completed"))
    broke("fields must be exactly", edit=lambda f, t: f[0].update(reward=[1, 0]))
    broke("pred must be", edit=lambda f, t: f[0]["pred"].pop("lexical"))
    broke("pred must be", edit=lambda f, t: f[0]["pred"].update(extra=0))
    broke("pred must be", edit=lambda f, t: f[0]["pred"].update(native=2))
    broke("pred must be", edit=lambda f, t: f[0]["pred"].update(native=True))
    broke("distinct", edit=lambda f, t: f[0].update(distinct=1))
    broke("lists", f=None, t="x")


def test_freeze_then_merge_roundtrip_keys():
    practice, questions, training, single, multi = make_inputs(n_practice=40, n_question=6, qt=40)
    frozen = freeze(practice, questions, training, single, multi)
    truth = [
        {
            "id": q["id"],
            "stream": "bank2",
            "t": 40,
            "reward": [1.0, 0.0],
            "baseline": 0,
            "group": "0",
            "category": "hidden",
            "form": "single",
        }
        for q in questions
    ]
    rows = merge(frozen, truth)
    assert [r["pred"] for r in rows] == [f["pred"] for f in frozen]
    assert [r["distinct"] for r in rows] == [q["distinct"] for q in questions]
