"""Portable paired-route kit: reader contract, full committed replay, and true-state subset (CPU, NumPy only)."""

import copy
import json
import shutil
import sqlite3

import numpy as np
import pytest

from lab.portable_route import INVERTED, STYLES, replay, subset, workload
from lab.portable_route.reader import PortableRoute, ReaderError, stream_for_family, two_order_mean

DATA = replay.load_committed()
ROUTE = PortableRoute.from_npz(DATA["compiled"])
STATES = subset.load_states()


# ---- reader contract -------------------------------------------------------------------------------------------


def vec(seed=0):
    return np.random.default_rng(seed).normal(size=4096)


def test_read_matches_the_reference_arithmetic():
    x = vec()
    for s in (0, 7, 31):
        r = ROUTE.read(x, s)
        g = x @ ROUTE.gate[:-1] + ROUTE.gate[-1]
        pos, neg = (x @ w[:-1] + w[-1] for w in ROUTE.values[s])
        assert r.gate_score == pytest.approx(g, abs=1e-12) and r.fires == (g > 0)
        assert r.margin == pytest.approx(neg if g > 0 else pos, abs=1e-12)
        assert r.plan == ("index" if r.margin > 0 else "scan")
        assert r.opposite_margin == (r.margin_positive if r.fires else r.margin_negative)


def test_read_equals_original_deploy_on_real_states():
    pytest.importorskip("hydra")
    from lab.paired_route.run import deploy  # reference only

    x = STATES["vectors"][:, :, :]  # (family, style, 4096)
    for i, f in enumerate(STATES["families"]):
        branch = np.vstack([ROUTE.gate, ROUTE.values[f // 16]])
        flag, margin = deploy(x[i], branch)
        for j in range(6):
            r = ROUTE.read(x[i, j], int(f) // 16)
            assert r.fires == bool(flag[j]) and r.margin == pytest.approx(margin[j], abs=1e-9)


def test_force_selects_a_branch_and_marks_it():
    x = vec(1)
    r = ROUTE.read(x, 3)
    for b in ("positive", "negative"):
        f = ROUTE.read(x, 3, force=b)
        assert f.forced and f.branch == b and not r.forced
        assert f.margin == (f.margin_positive if b == "positive" else f.margin_negative)
        assert (f.gate_score, f.margin_positive, f.margin_negative) == (
            r.gate_score,
            r.margin_positive,
            r.margin_negative,
        )


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((1, 4096)),
        np.zeros((2, 4096)),
        np.zeros(4095),
        np.zeros(4097),
        np.zeros(()),
        "x" * 4096,
        np.zeros(4096, dtype=bool),
        np.zeros(4096, dtype=complex),
        np.zeros(4096, dtype=object),
        [[0.0] * 4096],
    ],
)
def test_bad_vectors_rejected(bad):
    with pytest.raises(ReaderError):
        ROUTE.read(bad, 0)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_vector_rejected(value):
    x = vec()
    x[17] = value
    with pytest.raises(ReaderError, match="NaN or infinite"):
        ROUTE.read(x, 0)


@pytest.mark.parametrize("stream", [-1, 32, 2.0, True, None, "0"])
def test_bad_stream_rejected(stream):
    with pytest.raises(ReaderError):
        ROUTE.read(vec(), stream)


@pytest.mark.parametrize("force", ["Positive", "both", 1, True])
def test_bad_force_rejected(force):
    with pytest.raises(ReaderError):
        ROUTE.read(vec(), 0, force=force)


def test_accepts_float32_and_integer_vectors():
    x = np.arange(4096) % 5 - 2
    assert ROUTE.read(x, 0).margin == pytest.approx(ROUTE.read(x.astype(np.float32), 0).margin)


def test_weights_are_immutable_and_copied():
    with pytest.raises(ValueError):
        ROUTE.gate[0] = 0.0
    with pytest.raises(ValueError):
        ROUTE.values[0, 0, 0] = 0.0
    g, v = ROUTE.gate.copy(), ROUTE.values.copy()
    r = PortableRoute(g, v)
    before = r.read(vec(), 0)
    g[:] = 0
    v[:] = 0
    assert r.read(vec(), 0) == before
    assert not r.gate.flags.writeable and not r.values.flags.writeable
    assert ROUTE.read(vec(), 0) == ROUTE.read(vec(), 0)  # reading never changes state


def test_constructor_validates_weights(tmp_path):
    g, v = ROUTE.gate.copy(), ROUTE.values.copy()
    with pytest.raises(ReaderError):
        PortableRoute(g[:-1], v)
    with pytest.raises(ReaderError):
        PortableRoute(g, v[:31])
    g[5] = np.nan
    with pytest.raises(ReaderError, match="NaN or infinite"):
        PortableRoute(g, v)
    np.savez(tmp_path / "w.npz", gate=ROUTE.gate, values=ROUTE.values, extra=np.zeros(1))
    with pytest.raises(ReaderError, match="exactly gate and values"):
        PortableRoute.from_npz(tmp_path / "w.npz")


def test_two_order_mean_and_stream_for_family():
    a, b = vec(1), vec(2)
    np.testing.assert_array_equal(two_order_mean(a, b), (a + b) / 2)
    with pytest.raises(ReaderError):
        two_order_mean(a, vec()[:10])
    assert [stream_for_family(i) for i in (0, 15, 16, 511)] == [0, 0, 1, 31]
    for bad in (-1, 512, True, 1.0):
        with pytest.raises(ReaderError):
            stream_for_family(bad)


def test_streams_are_separate_learners_not_an_ensemble():
    x = vec(3)
    margins = [ROUTE.read(x, s).margin_negative for s in range(32)]
    assert len(set(margins)) == 32  # distinct fitted readers
    assert ROUTE.values.shape == (32, 2, 4097)


# ---- full committed score replay ---------------------------------------------------------------------------------


def test_full_replay_equals_committed_addressing_result():
    s, problems = replay.replay_addressing(DATA)
    assert problems == []
    # explicit committed totals (optimal plans out of 512 per rendering)
    assert s["arms"]["switch"]["optimal"] == {
        "standard": 470,
        "benign": 366,
        "near": 437,
        "far": 284,
        "explicit": 307,
        "number": 459,
    }
    assert s["arms"]["always"]["optimal"] == {
        "standard": 471,
        "benign": 402,
        "near": 235,
        "far": 284,
        "explicit": 273,
        "number": 460,
    }
    assert s["arms"]["inverted"]["optimal"]["near"] == 252
    assert s["gate_correct"]["switch"] == [508, 359, 479, 0, 175, 504]
    assert s["eligible"] == {"strict_reversal": 286, "stable": 223, "tied": 3}
    assert s["arms"]["switch"]["reversals"]["near"] == {
        "reversal_n": 286,
        "both_correct": 222,
        "stable_n": 223,
        "false_switch": 47,
    }


def test_full_replay_equals_committed_sibling_result():
    s, problems = replay.replay_nearby(DATA)
    assert problems == []
    assert s["accepted"] == {"standard": 418, "benign": 77, "near": 190, "far": 0, "explicit": 397, "number": 412}


def test_replay_detects_a_changed_score():
    data = copy.deepcopy(DATA)
    data["scores"]["switch"][0, 2] *= -1
    assert replay.replay_addressing(data)[1]


def test_fixes_losses_and_forced_arm():
    fl = replay.fixes_and_losses(DATA["cost"], DATA["scores"], DATA["routes"])
    assert (fl["near"]["switch_fixes"], fl["near"]["switch_losses"]) == (235, 33)
    assert (fl["benign"]["switch_fixes"], fl["benign"]["switch_losses"]) == (0, 36)
    assert fl["far"]["switch_optimal"] == fl["far"]["always_optimal"] == 284
    for st in STYLES:  # arithmetic identity: optimal_switch = always + fixes - losses
        r = fl[st]
        assert r["switch_optimal"] == r["always_optimal"] + r["switch_fixes"] - r["switch_losses"]
    # the forced negative arm reproduces committed arms where they coincide: oracle_gate on inverted styles
    neg = replay.forced_margins(DATA["scores"], DATA["routes"])["negative"]
    for j in (2, 3, 4):
        np.testing.assert_allclose(neg[:, j], DATA["scores"]["oracle_gate"][:, j], atol=1e-7)
    np.testing.assert_array_equal(
        replay.forced_margins(DATA["scores"], DATA["routes"])["positive"], DATA["scores"]["always"]
    )


# ---- true-state subset --------------------------------------------------------------------------------------------


def test_subset_matches_fixed_selection_rule():
    chosen = replay.select_examples(DATA["cost"], DATA["scores"], DATA["routes"])
    assert [e["family"] for e in chosen] == STATES["families"].tolist() == [1, 36, 8, 19, 13]
    assert chosen == STATES["provenance"]["selection"]
    assert len({e["family"] for e in chosen}) == 5


def test_raw_states_reproduce_committed_margins_gate_and_decisions():
    forced = replay.forced_margins(DATA["scores"], DATA["routes"])
    c = replay.plan_costs(DATA["cost"])
    worst = 0.0
    for i, f in enumerate(STATES["families"].tolist()):
        for j in range(6):
            r = ROUTE.read(STATES["vectors"][i, j], stream_for_family(f))
            assert r.fires == bool(DATA["routes"]["switch"][f, j])
            assert (r.margin > 0) == (DATA["scores"]["switch"][f, j] > 0)
            for got, want in (
                (r.margin, DATA["scores"]["switch"][f, j]),
                (r.margin_positive, forced["positive"][f, j]),
                (r.margin_negative, forced["negative"][f, j]),
            ):
                worst = max(worst, abs(got - want))
            m = int(INVERTED[j])
            opt = c[f, m, int(r.margin > 0)] == c[f, m].min()
            assert opt == bool(replay.optimal_mask(c, DATA["scores"]["switch"])[f, j])
    assert worst < 1e-7


def test_each_example_demonstrates_its_stated_predicate():
    c = replay.plan_costs(DATA["cost"])
    sw = replay.optimal_mask(c, DATA["scores"]["switch"])
    al = replay.optimal_mask(c, DATA["scores"]["always"])
    fires = DATA["routes"]["switch"]
    j = STYLES.index
    assert fires[1, j("near")] and sw[1, j("near")] and not al[1, j("near")]  # success
    assert fires[36, j("benign")] and al[36, j("benign")] and not sw[36, j("benign")]  # regression
    assert not fires[8, j("far")] and not sw[8, j("far")]  # miss
    assert not fires[19, j("far")] and sw[19, j("far")]  # forcing hurts
    assert fires[13, j("near")] and al[13, j("near")] and not sw[13, j("near")]  # false switch


def test_provenance_hashes_and_size_budget():
    prov = STATES["provenance"]
    seal = json.loads((replay.default_root() / replay.RESULTS / replay.NEARBY / "capture-seal.json").read_text())
    assert prov["audit_pt_sha256"] == seal["files"]["audit.pt"]
    assert prov["bank_sha256"] == seal["bank"] and prov["audit_inputs_sha256"] == seal["roles"]["audit"]["inputs"]
    assert prov["host"] == seal["host"] and prov["capture_git"] == seal["git"] and prov["layer"] == 15
    assert len(prov["rows"]) == 5 * 6 * 2 and len({r["bf16_sha256"] for r in prov["rows"]}) == 60
    assert all(r["row"] == (r["family"] * 6 + STYLES.index(r["style"])) * 2 + r["order"] for r in prov["rows"])
    assert all("prompt" in r for r in prov["rows"] if r["order"] == 0)
    pkg = replay.default_root() / "lab/portable_route"
    size = sum(p.stat().st_size for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    assert size < 700 * 1024, size


def test_tampered_states_fail_loudly(tmp_path):
    d = tmp_path / "data"
    shutil.copytree(subset.DATA, d)
    raw = bytearray((d / "states.npz").read_bytes())
    raw[-100] ^= 1
    (d / "states.npz").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="hash"):
        subset.load_states(d)


def test_bf16_widening_is_exact():
    bits = np.array([0x3F80, 0xBF80, 0x0000, 0x4049], dtype=np.uint16)
    np.testing.assert_array_equal(subset.bf16_to_float64(bits), [1.0, -1.0, 0.0, 3.140625])
    with pytest.raises(ValueError):
        subset.bf16_to_float64(bits.astype(np.int16))


@pytest.mark.skipif(sqlite3.sqlite_version != workload.EXPECTED_SQLITE, reason="tick counts depend on SQLite version")
def test_sqlite_remeasure_reproduces_true_costs():
    for f in STATES["families"].tolist():
        w = DATA["tasks"]["audit"][f]
        for m in (0, 1):
            got = workload.measure(w["n"], w["q"], w["p"] if m == 0 else 100 - w["p"], w["seed"])
            assert list(got) == DATA["cost"][f, m, :2].tolist()
