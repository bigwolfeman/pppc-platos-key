"""Readers, scripted controls and statistics for lab/world_pairs on small constructed data."""

import numpy as np
import pytest

from lab.field_views.farm import UPSTREAM
from lab.world_pairs import readers, stats


def planted(n_groups=12, seed=0, same_family=True, noise=0.0):
    """y = m.a + (u.a) z with known u. Each action is seen at a low and a high context."""
    rng = np.random.default_rng(seed)
    m, u = rng.normal(size=7), rng.normal(size=7)
    a_rows, z_rows, y_rows, groups, folds = [], [], [], [], []
    for g in range(n_groups):
        a = rng.normal(size=7)
        for z in (-1.0, 0.5):
            a_rows.append(a)
            z_rows.append(z)
            y_rows.append(float(m @ a + (u @ a) * z + rng.normal() * noise))
            groups.append(g)
            folds.append(g // 2)
    return m, u, np.array(a_rows), np.array(z_rows), np.array(y_rows), np.array(groups), np.array(folds)


def test_centered_fit_ignores_group_constants_and_recovers_context_effect():
    m, u, a, z, y, g, _f = planted()
    shift = np.random.default_rng(1).normal(size=g.max() + 1)[g] * 100  # any per-action constant is removed
    r0 = readers.fit_with("centered", 1e-6, a, z, y, g)
    r1 = readers.fit_with("centered", 1e-6, a, z, y + shift, g)
    np.testing.assert_allclose(r0.ctx_w, r1.ctx_w, atol=1e-9)
    # score gaps between two actions across contexts follow the planted truth
    probe = np.random.default_rng(5).normal(size=(2, 7))
    for ctx in (-1.0, 0.5, 2.0):
        got = r0.score(probe, np.full(2, ctx))
        want = probe @ m + (probe @ u) * ctx
        assert abs((got[0] - got[1]) - (want[0] - want[1])) < 1e-3


def test_action_only_reader_cannot_reverse_and_context_reader_can():
    _m, _u, a, z, y, g, _f = planted(noise=0.01)
    r = readers.fit_with("action_only", 1e-3, a, z, y, g)
    probe = np.random.default_rng(7).normal(size=(2, 7))
    s_lo, s_hi = r.score(probe, np.full(2, -1.0)), r.score(probe, np.full(2, 0.5))
    np.testing.assert_array_equal(s_lo, s_hi)
    assert readers.choose(s_lo) == readers.choose(s_hi)
    c = readers.fit_with("centered", 1e-4, a, z, y, g)
    flips = 0
    rng = np.random.default_rng(8)
    for _ in range(200):
        p = rng.normal(size=(2, 7))
        flips += int(readers.choose(c.score(p, np.full(2, -1.0))) != readers.choose(c.score(p, np.full(2, 2.0))))
    assert flips > 20


def test_ordinary_and_centered_share_one_function_class():
    _m, _u, a, z, y, g, _f = planted()
    o = readers.fit_with("ordinary", 1e-8, a, z, y, g)
    c = readers.fit_with("centered", 1e-8, a, z, y, g)
    probe = np.random.default_rng(3).normal(size=(5, 7))
    zz = np.full(5, 0.2)
    gap = lambda r: r.score(probe, zz) - r.score(probe, zz).mean()
    np.testing.assert_allclose(gap(o), gap(c), atol=1e-3)


def test_centered_needs_two_worlds_per_action():
    _m, _u, a, z, y, g, _f = planted()
    with pytest.raises(ValueError):
        readers.fit_with("centered", 0.1, a[:-1], z[:-1], y[:-1], g[:-1])


def test_lambda_choice_uses_only_given_rows_and_is_deterministic():
    _m, _u, a, z, y, g, f = planted(noise=0.3)
    pairs = [(2 * k, 2 * k + 1, int(f[2 * k])) for k in range(len(a) // 2)]
    # rows (2k, 2k+1) are the same action at two contexts, not two options; use options from different groups instead
    pairs = [(i, i + 2, int(f[i])) for i in range(0, len(a) - 2, 4)]
    r1 = readers.fit("centered", a, z, y, g, f, pairs)
    r2 = readers.fit("centered", a, z, y, g, f, pairs)
    assert r1.lam == r2.lam and r1.lam in readers.LAMBDAS
    np.testing.assert_array_equal(r1.ctx_w, r2.ctx_w)


def test_action_features_reject_ineligible_crops():
    with pytest.raises(ValueError):
        readers.action_numbers(50, 5, 50)
    assert readers.action_numbers(20, 4, 35).shape == (7,)


def test_choose_prefers_first_on_ties():
    assert readers.choose(np.array([1.0, 1.0])) == 0 and readers.choose(np.array([0.0, 1.0])) == 1


@pytest.mark.skipif(not UPSTREAM.is_dir(), reason="optional pinned benchmark missing")
def test_script_scores_cover_all_heads():
    from lab.world_pairs import study, worlds

    crops = {
        "a": {"name": "A", "seed_price": 10, "maturity_days": 2, "yield_per_harvest": 1, "fruit_price": 25},
        "b": {"name": "B", "seed_price": 100, "maturity_days": 2, "yield_per_harvest": 1, "fruit_price": 170},
        **{
            f"j{i}": {"name": f"J{i}", "seed_price": 50, "maturity_days": 5, "yield_per_harvest": 1, "fruit_price": 20}
            for i in range(6)
        },
    }
    task = worlds.synthetic_task("small", crops, "s", 1)
    lo, hi = worlds.world(task, 100, "lo"), worlds.world(task, 1600, "hi")
    for w in (lo, hi):
        choices = study.script_choices(study.public(w), ["a", "b"])
        assert set(choices) == set(readers.SCRIPT_NAMES) and set(choices.values()) <= {0, 1}
    # the bare priors cannot see cash: same choice in both worlds
    for h in range(4):
        assert study.script_choices(lo, ["a", "b"])[f"prior{h}"] == study.script_choices(hi, ["a", "b"])[f"prior{h}"]


def test_winner_and_pair_counts():
    assert stats.win([3, 3]) is None and stats.win([4, 3]) == 0 and stats.win([3, 4]) == 1
    prof = {"lo": [5, 1], "hi": [1, 5], "hip": [1, 6]}  # reversal; the small change keeps the winner
    c = stats.pair_counts(prof, "001")  # right in lo, wrong in hi, then flips between hi and hi+25%
    assert (c["reversals"], c["both_correct_reversals"], c["small_stable"], c["small_false_flips"]) == (1, 0, 1, 1)
    c = stats.pair_counts(prof, "011")
    assert c["both_correct_reversals"] == 1 and c["small_false_flips"] == 0
    c = stats.pair_counts(prof, "000")
    assert c["both_correct_reversals"] == 0 and c["world_correct"] == 1  # right in lo only
    stable = {"lo": [5, 1], "hi": [4, 2], "hip": [2, 1]}
    c = stats.pair_counts(stable, "010")
    assert (c["stable"], c["false_reversals"], c["reversals"]) == (1, 1, 0)
    tie = {"lo": [5, 5], "hi": [1, 5], "hip": [1, 6]}
    c = stats.pair_counts(tie, "011")
    assert c["verified"] == 0 and c["world_decisions"] == 2


def test_bootstrap_uses_whole_streams_and_equal_arms_give_zero():
    n = 8
    rng = np.random.default_rng(0)
    a = np.zeros((n, len(stats.COUNTS)))
    a[:, stats.COUNTS.index("reversals")] = rng.integers(5, 15, n)
    a[:, stats.COUNTS.index("both_correct_reversals")] = a[:, stats.COUNTS.index("reversals")] // 2
    same = stats.bootstrap_diff(a, a.copy(), "both_correct_reversals", "reversals", 500)
    assert same["difference"] == 0 and same["interval"] == [0.0, 0.0] and same["streams"] == n
    better = a.copy()
    better[:, stats.COUNTS.index("both_correct_reversals")] = a[:, stats.COUNTS.index("reversals")]
    r = stats.bootstrap_diff(better, a, "both_correct_reversals", "reversals", 500)
    assert r["interval"][0] > 0 and r["draws_omitted"] == 0
    # a stream with zero reversals everywhere: draws that resample only such streams are omitted, not scored
    z = a.copy()
    z[0, :] = 0
    zz = stats.bootstrap_diff(z, z, "both_correct_reversals", "reversals", 500)
    assert zz["draws_used"] + zz["draws_omitted"] == 500


def test_swap_report_counts_partner_winner():
    row = {"profits": {"lo": [5, 1], "hi": [1, 5], "hip": [1, 5]}, "preds": {"m": "010", "swap_m": "102"}}
    r = stats.swap_report([row], "m")
    assert r == {
        "reversals": 1,
        "swap_follows_partner": 1,
        "own_context_follows_partner": 0,
        "decisions_changed_by_swap": 2,
    }
    row["preds"]["swap_m"] = "102"
    row["preds"]["m"] = "000"  # right in lo, wrong in hi
    assert stats.swap_report([row], "m")["decisions_changed_by_swap"] == 1
