"""Synthetic rows only: plumbing tests for lab.codec_choice.stats, never a measurement."""

import copy
import json

import numpy as np
import pytest

from lab.codec_choice import stats
from lab.codec_choice.stats import ARMS, COLUMNS, compare


def row(rid, group, domain, n, sizes, **picks):
    base = dict.fromkeys(ARMS, 0)
    base.update(picks)
    return {"id": rid, "group": group, "domain": domain, "n": n, "sizes": list(sizes), "picks": base}


def hand_rows():
    return [
        # sizes (zlib, bz2, xz): oracle 1, 1(tie first), 2 ...
        row("a", "g1", "docs", 100, [50, 40, 45], content=1, size=0, fixed=0, binned=2, action=1, runner=1, inverted=2),
        row("b", "g1", "docs", 200, [60, 60, 80], content=0, size=1, fixed=0, binned=2, action=1, runner=2, inverted=1),
        row("c", "g2", "docs", 50, [30, 35, 20], content=2, size=0, fixed=0, binned=1, action=2, runner=0, inverted=0),
        row("d", "g3", "python", 10, [9, 8, 7], content=2, size=1, fixed=0, binned=0, action=2, runner=0, inverted=0),
    ]


def test_hand_computed_docs_tables_and_contrasts():
    out = compare(hand_rows())
    docs = out["domains"]["docs"]
    assert (docs["n_files"], docs["n_groups"]) == (3, 2)
    content = docs["columns"]["content"]
    assert content["total_bytes"] == 40 + 60 + 20
    assert content["mean_encoded_fraction"] == pytest.approx((40 / 100 + 60 / 200 + 20 / 50) / 3)
    assert content["best_choice_k"] == 3
    assert content["choices"] == {"zlib": 1, "bz2": 1, "xz": 1}
    size = docs["columns"]["size"]
    assert size["total_bytes"] == 50 + 60 + 30 and size["best_choice_k"] == 1  # ties count: b picks bz2 = 60
    oracle = docs["columns"]["oracle"]  # b ties zlib/bz2 at 60: first method wins
    assert oracle["choices"] == {"zlib": 1, "bz2": 1, "xz": 1} and oracle["total_bytes"] == 40 + 60 + 20
    assert docs["columns"]["always_xz"]["total_bytes"] == 45 + 80 + 20
    c = docs["contrasts"]["content_minus_size"]
    assert out["primary"] == {"domain": "docs", **c}
    assert c["mean_saving_fraction"] == pytest.approx(((50 - 40) / 100 + 0 + (30 - 20) / 50) / 3)
    assert c["total_bytes_saved"] == 10 + 0 + 10
    assert (c["wins"], c["losses"], c["ties"], c["n_changed"]) == (2, 0, 1, 3)
    assert docs["contrasts"]["content_minus_oracle"]["total_bytes_saved"] == 0
    assert docs["contrasts"]["size_minus_fixed"]["n_changed"] == 1
    lo, hi = c["interval95_mean_fraction"]
    assert lo <= hi


def test_python_is_separate_and_missing_domain_is_none():
    out = compare(hand_rows())
    py = out["domains"]["python"]
    assert py["n_files"] == 1 and py["columns"]["content"]["total_bytes"] == 7
    assert py["contrasts"]["content_minus_size"]["total_bytes_saved"] == 1
    only_docs = compare([r for r in hand_rows() if r["domain"] == "docs"])
    assert only_docs["domains"]["python"] is None and only_docs["diagnostic"]["python"] is None
    assert compare([hand_rows()[3]])["primary"] is None


def test_output_names_and_json_safe():
    out = compare(hand_rows())
    assert tuple(out["columns"]) == COLUMNS and COLUMNS[:7] == ARMS
    assert COLUMNS[7:] == ("always_zlib", "always_bz2", "always_xz", "oracle")
    assert set(out["domains"]["docs"]["contrasts"]) == {f"{a}_minus_{b}" for a, b in stats.CONTRASTS}
    assert len(stats.CONTRASTS) == 10
    json.dumps(out)


def synthetic(seed, n_groups=7, domain="docs"):
    rng = np.random.default_rng(seed + 100)
    rows = []
    for g in range(n_groups):
        for f in range(int(rng.integers(1, 6))):  # unequal group sizes: whole-group resampling matters
            sizes = [int(v) for v in rng.integers(10, 90, size=3)]
            picks = {a: int(rng.integers(0, 3)) for a in ARMS}
            rows.append(row(f"{domain}{g}-{f}", f"grp{g:02d}", domain, int(rng.integers(100, 200)), sizes))
            rows[-1]["picks"] = picks
    return rows


def reference_interval(rows, a, b):
    """Independent plain-Python bootstrap: whole groups, file-level mean, np.percentile."""
    names = sorted({r["group"] for r in rows})
    by_group = {g: [r for r in rows if r["group"] == g] for g in names}

    def col(r, c):
        k = {"oracle": int(np.argmin(r["sizes"])), "always_zlib": 0}.get(c, r["picks"].get(c))
        return r["sizes"][k]

    draws = np.random.default_rng(0).integers(0, len(names), size=(10000, len(names)))
    means = []
    for d in draws:
        total, files = 0.0, 0
        for gi in d:
            for r in by_group[names[gi]]:
                total += (col(r, b) - col(r, a)) / r["n"]
                files += 1
        means.append(total / files)
    return list(np.percentile(means, [2.5, 97.5]))


@pytest.mark.parametrize("seed", [1, 2])
def test_bootstrap_matches_independent_reference(seed):
    rows = synthetic(seed)
    docs = compare(rows)["domains"]["docs"]
    for a, b in [("content", "size"), ("content", "oracle"), ("content", "always_zlib"), ("size", "binned")]:
        got = docs["contrasts"][f"{a}_minus_{b}"]["interval95_mean_fraction"]
        assert got == pytest.approx(reference_interval(rows, a, b), rel=1e-9, abs=1e-12)


def test_bootstrap_ignores_row_order_and_uses_each_domain_alone():
    rows = synthetic(3) + synthetic(4, n_groups=5, domain="python")
    base = compare(rows)
    shuffled = copy.deepcopy(rows)
    np.random.default_rng(9).shuffle(shuffled)
    assert compare(shuffled)["domains"] == base["domains"]
    docs_only = compare([r for r in rows if r["domain"] == "docs"])
    assert docs_only["domains"]["docs"] == base["domains"]["docs"]  # python rows never touch the docs draws


def test_single_group_interval_collapses_to_the_mean():
    rows = [r for r in synthetic(5) if r["group"] == "grp00"]
    c = compare(rows)["domains"]["docs"]["contrasts"]["content_minus_size"]
    assert c["interval95_mean_fraction"] == pytest.approx([c["mean_saving_fraction"]] * 2)


def test_chunked_draws_equal_one_draw():
    one = np.random.default_rng(0).integers(0, 6, size=(10000, 6))
    assert (stats._draws(6) == one).all()


def test_diagnostic_matches_global_winners_by_sorted_id():
    # zlib-vs-bz2 pair. Global winners: zlib on z1,z2,z3; bz2 on b1,b2. z3 is the unmatched tail.
    # "t" ties zlib and bz2 (not a winner); "x" has xz as global winner (not in this pair).
    rows = [
        row("z3", "g", "docs", 100, [10, 20, 30], content=0),
        row("z1", "g", "docs", 100, [10, 20, 30], content=0),
        row("z2", "h", "docs", 100, [10, 20, 30], content=1),
        row("b2", "h", "docs", 100, [20, 10, 30], content=1),
        row("b1", "i", "docs", 100, [20, 10, 30], content=1),
        row("t", "i", "docs", 100, [10, 10, 30], content=0),
        row("x", "i", "docs", 100, [30, 20, 10], content=2),
    ]
    pair = compare(rows)["diagnostic"]["docs"]["zlib_vs_bz2"]
    assert pair["matched_ids"] == [["z1", "b1"], ["z2", "b2"]]
    assert (pair["n_global_winner_a"], pair["n_global_winner_b"], pair["n_matched"]) == (3, 2, 2)
    assert (pair["n_pairwise_strict_a"], pair["n_pairwise_strict_b"]) == (3, 3)  # t ties, so it is in neither direction
    content = pair["arms"]["content"]
    assert content == {"both_right": 1, "switched": 1, "denominator": 2}  # z1/b1 right; z2/b2 picks bz2 twice
    assert pair["arms"]["fixed"] == {"both_right": 0, "switched": 0, "denominator": 2}
    assert compare(rows)["diagnostic"]["all"]["zlib_vs_bz2"]["n_matched"] == 2
    other = compare(rows)["diagnostic"]["docs"]["zlib_vs_xz"]
    assert other["n_global_winner_b"] == 1 and other["matched_ids"] == [["z1", "x"]]
    assert other["arms"]["content"] == {"both_right": 1, "switched": 1, "denominator": 1}


def test_diagnostic_never_matches_across_domains_in_domain_view():
    rows = [
        row("p", "g", "python", 10, [1, 2, 3]),
        row("q", "h", "docs", 10, [2, 1, 3]),
    ]
    out = compare(rows)["diagnostic"]
    assert out["docs"]["zlib_vs_bz2"]["n_matched"] == 0 and out["python"]["zlib_vs_bz2"]["n_matched"] == 0
    assert out["all"]["zlib_vs_bz2"]["n_matched"] == 1


def broken(**change):
    r = hand_rows()[0]
    r.update(change)
    return [r]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        "abc",
        [None],
        broken(id=""),
        broken(id=5),
        broken(group=""),
        broken(domain="prose"),
        broken(n=0),
        broken(n=1.5),
        broken(n=True),
        broken(sizes=[1, 2]),
        broken(sizes=(1, 2, 3)),
        broken(sizes=[1, 0, 3]),
        broken(sizes=[1, 2.0, 3]),
        broken(picks={a: 3 for a in ARMS}),
        broken(picks={a: -1 for a in ARMS}),
        broken(picks={a: True for a in ARMS}),
        broken(picks={a: 0 for a in ARMS[:-1]}),
        broken(picks={**dict.fromkeys(ARMS, 0), "oracle": 0}),
        broken(picks=[0] * 7),
        broken(extra=1),
        hand_rows() + hand_rows()[:1],  # duplicate id
    ],
)
def test_invalid_rows_fail_loud(rows):
    with pytest.raises((TypeError, ValueError)):
        compare(rows)


def test_missing_field_fails_loud():
    r = hand_rows()[0]
    del r["group"]
    with pytest.raises(ValueError):
        compare([r])
