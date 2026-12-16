"""Fixtures for lab/world_pairs: altered-world semantics, pair draws, roles and the official executor."""

import json
from pathlib import Path

import numpy as np
import pytest

from lab.field_views.farm import UPSTREAM
from lab.world_pairs import stats, study, worlds


@pytest.fixture(scope="module")
def bench():
    if not UPSTREAM.is_dir():
        pytest.skip("optional pinned benchmark missing")
    return worlds.planner()[1].FarmBenchmark([0])


def tiny(tmp_path: Path, crops: dict, difficulty: int = 0, seed: int = 1):
    fp, _ = worlds.planner()
    path = tmp_path / "crops.json"
    path.write_text(json.dumps(crops))
    return fp.generate_task(difficulty, path, seed, "fixture")


A = {"name": "A", "seed_price": 10, "maturity_days": 2, "yield_per_harvest": 1, "fruit_price": 25}
B = {"name": "B", "seed_price": 20, "maturity_days": 3, "yield_per_harvest": 1, "fruit_price": 80}


def test_hand_computed_profits_through_official_executor(tmp_path, bench):
    # 4 plots, 4 days. Cash 20: A plants 2 (cash 0), harvest day 3 gives 50 -> profit 30; B plants 1, +80 -> 60.
    # Cash 100: A plants 4 -> +100 = 60; B plants 4 (cost 80) -> day 4 +320 = 240. Cash 10: only A, 1 plant -> 15.
    task = tiny(tmp_path, {"a": A, "b": B})
    assert (task["farmland_count"], task["duration_days"]) == (4, 4)
    expected = {20: {"a": 30, "b": 60}, 100: {"a": 60, "b": 240}, 10: {"a": 15}}
    for cash, want in expected.items():
        w = worlds.world(task, cash, f"c{cash}")
        assert w["initial_money"] == cash
        assert worlds.eligible(w) == sorted(want)
        for crop, profit in want.items():
            r = study.play_fork(bench, w, crop, 1)
            assert r["profit"] == profit and r["initial"] == cash and r["final"] == cash + profit


@pytest.mark.skipif(not UPSTREAM.is_dir(), reason="optional pinned benchmark missing")
def test_world_changes_only_cash_id_and_reference(tmp_path):
    task = tiny(tmp_path, {"a": A, "b": B})
    w = worlds.world(task, 20, "lo")
    keep = {k for k in task if k not in ("initial_money", "task_id", "reference_profit")}
    assert all(w[k] == task[k] for k in keep)
    fp, _ = worlds.planner()
    assert w["reference_profit"] == fp.calculate_reference_profit(w) != task["reference_profit"]
    assert task["initial_money"] == 200  # the source family is untouched
    with pytest.raises(ValueError):
        worlds.world(task, 0, "bad")


def test_prompt_shows_altered_cash_and_executor_rejects_stale_plan(tmp_path, bench):
    task = tiny(tmp_path, {"a": A, "b": B})
    w = worlds.world(task, 20, "lo")
    plan, predicted = worlds.fork_plan(w, "a", 1)
    other = worlds.world(task, 100, "hi")
    with pytest.raises(ValueError):  # a plan built for cash 20 must not be accepted as the cash-100 forecast
        worlds.play(bench, other, plan, predicted)


def test_reversal_exists_and_flips_with_cash_only(bench):
    junk = {
        f"j{i}": {"name": f"J{i}", "seed_price": 50, "maturity_days": 5, "yield_per_harvest": 1, "fruit_price": 20}
        for i in range(6)
    }
    fast = {"name": "F", "seed_price": 10, "maturity_days": 2, "yield_per_harvest": 1, "fruit_price": 25}
    big = {"name": "G", "seed_price": 100, "maturity_days": 2, "yield_per_harvest": 1, "fruit_price": 170}
    task = worlds.synthetic_task("small", {"f": fast, "g": big, **junk}, "rev", 3)
    lo, hi = worlds.world(task, 100, "lo"), worlds.world(task, 1600, "hi")
    assert (lo["farmland_count"], hi["duration_days"]) == (16, 16)
    prof = {k: [study.play_fork(bench, w, c, 1)["profit"] for c in ("f", "g")] for k, w in (("lo", lo), ("hi", hi))}
    assert stats.win(prof["lo"]) == 0 and stats.win(prof["hi"]) == 1, prof


@pytest.mark.skipif(not UPSTREAM.is_dir(), reason="optional pinned benchmark missing")
def test_draw_catalog_is_fresh_numeric_and_positive():
    rng = worlds.rng_for("practice", 0, 0)
    taken = set(worlds.official_triples())
    crops = worlds.draw_catalog(rng, 8, taken)
    triples = [worlds.triple(c) for c in crops.values()]
    assert len(set(triples)) == 8 and not set(triples) & worlds.official_triples()
    assert all(g > s > 0 and 4 <= d <= 13 for s, d, g in triples)
    again = worlds.draw_catalog(worlds.rng_for("practice", 0, 0), 8, set(worlds.official_triples()))
    assert again == crops  # deterministic


@pytest.mark.skipif(not UPSTREAM.is_dir(), reason="optional pinned benchmark missing")
def test_draw_pairs_eligible_in_every_richer_world_and_deterministic():
    rng = worlds.rng_for("practice", 1, 1)
    crops = worlds.draw_catalog(rng, 8, set(worlds.official_triples()))
    task = worlds.synthetic_task("small", crops, "p", 5)
    lo, hi = worlds.world(task, 100, "lo"), worlds.world(task, 600, "hi")
    pairs = worlds.draw_pairs(lo, np.random.default_rng(0), 4)
    assert pairs == worlds.draw_pairs(lo, np.random.default_rng(0), 4)
    assert len({frozenset(p) for p in pairs}) == len(pairs)
    for a, b in pairs:
        assert a != b and {a, b} <= set(worlds.eligible(lo)) <= set(worlds.eligible(hi))
    assert (
        len(worlds.draw_pairs(lo, np.random.default_rng(0), 10**6))
        == len(worlds.eligible(lo)) * (len(worlds.eligible(lo)) - 1) // 2
    )


DESIGN = {"per_plot": {"lo": 6.25, "hi": 37.5, "hip": 46.875}, "head": 1}
CFG = {
    "streams": 2,
    "practice_pool": 4,
    "test_synthetic": 3,
    "test_large": 1,
    "test_official": 2,
    "pairs_per_family": 2,
}


@pytest.fixture(scope="module")
def built():
    if not UPSTREAM.is_dir():
        pytest.skip("optional pinned benchmark missing")
    return study.build(CFG, DESIGN, smoke=True)


def catalog_key(task):
    return json.dumps(sorted(worlds.triple(c) for c in task["crop_catalog"].values()))


def test_roles_matched_and_independent_use_same_actions_different_worlds(built):
    for s in built:
        practice = {
            worlds.triple(x) for p in s["practice"] for w in p["worlds"].values() for x in w["crop_catalog"].values()
        }
        tests = {
            worlds.triple(x)
            for t in s["tests"]
            if t["stratum"] != "official"
            for x in t["worlds"]["lo"]["crop_catalog"].values()
        }
        assert not practice & tests
        for p in s["practice"]:
            lo, hi, ind = (p["worlds"][k] for k in ("lo", "hi", "hi_independent"))
            assert [worlds.triple(lo["crop_catalog"][c]) for c in p["pair"]] == [
                worlds.triple(ind["crop_catalog"][c]) for c in p["pair_independent"]
            ]
            assert hi["crop_catalog"] == lo["crop_catalog"] and hi["initial_money"] != lo["initial_money"]
            assert catalog_key(ind) != catalog_key(lo)
            assert ind["initial_money"] == hi["initial_money"]


def test_independent_and_matched_cost_the_same(bench, built):
    out = study.run_practice(bench, built[0], 1)
    count = {w: sum(r["world"] == w for r in out) for w in ("lo", "hi", "hi_independent")}
    assert count == dict.fromkeys(count, 2 * CFG["practice_pool"])
    # matched draws lo+hi, independent draws lo+hi_independent: four plays per slot either way
    assert count["lo"] + count["hi"] == count["lo"] + count["hi_independent"]


def test_smoke_and_trial_families_are_disjoint(built):
    trial = study.build({**CFG, "streams": 1}, DESIGN, smoke=False)
    smoke_keys = {catalog_key(w) for s in built for p in s["practice"] for w in [p["worlds"]["lo"]]}
    trial_keys = {catalog_key(w) for s in trial for p in s["practice"] for w in [p["worlds"]["lo"]]}
    assert not smoke_keys & trial_keys


def test_build_is_deterministic_and_strata_present(built):
    again = study.build(CFG, DESIGN, smoke=True)
    assert json.dumps(again, sort_keys=True) == json.dumps(built, sort_keys=True)
    assert {t["stratum"] for t in built[0]["tests"]} == {"synthetic", "large", "official"}
    large = next(t for t in built[0]["tests"] if t["stratum"] == "large")
    assert large["worlds"]["lo"]["farmland_count"] == 24 and large["worlds"]["lo"]["initial_money"] == 150
    hip, hi = (large["worlds"][k]["initial_money"] for k in ("hip", "hi"))
    assert hip == round(1.25 * hi)


def test_prediction_sees_only_public_fields(built):
    t = built[0]["tests"][0]
    pub = study.public(t["worlds"]["lo"])
    assert not set(pub) & set(study.HIDDEN) and "reference_profit" in t["worlds"]["lo"]


def test_followup_fit_predict_and_namespaces(bench, built):
    from lab.world_pairs import followup, readers

    far = study.build({**CFG, "streams": 1}, DESIGN, smoke=True, offset=followup.OFFSET)
    assert catalog_key(far[0]["practice"][0]["worlds"]["lo"]) not in {
        catalog_key(p["worlds"]["lo"]) for s in built for p in s["practice"]
    }
    s = built[0]
    outcomes = study.run_practice(bench, s, 1)
    fit = followup.fit_followup(s, outcomes, 3, worlds.NAMESPACE)
    assert fit["head"] in followup.EXPERTS
    assert set(fit["readers"]) == {followup.arm(n, 3) for n in followup.FOLLOW_ARMS}
    rows = followup.predict_stream(s, fit, 3)
    assert rows and all(len(v) == 3 for r in rows for v in r["preds"].values())
    assert followup.arm("script_best_expert", 3) in rows[0]["preds"]
    # a corrected reader is the expert score plus its fitted correction
    t = s["tests"][0]
    pub = study.public(t["worlds"]["lo"])
    pair = t["pairs"][0]
    reader = study.reader_from(fit["readers"][followup.arm("matched_corrected", 3)])
    a, z = study.option_rows(pub, pair)
    want = reader.score(a, z) + followup.expert_scores(pub, pair, fit["head"])
    assert rows[0]["preds"][followup.arm("matched_corrected", 3)][0] == str(readers.choose(want))


def test_random_context_is_a_fixed_number_per_world_id():
    from lab.world_pairs import followup

    assert followup.random_z("w-1") == followup.random_z("w-1") != followup.random_z("w-2")


def test_shuffled_arm_uses_another_slots_outcomes(bench, built):
    from lab.world_pairs import followup

    s = built[0]
    outcomes = study.run_practice(bench, s, 1)
    perm = np.array([1, 2, 0])
    _, _, y0, _, _, _, _ = followup.arrays(s, outcomes, 3, "matched", "expert0")
    _, _, y1, _, _, _, _ = followup.arrays(s, outcomes, 3, "matched", "expert0", perm=perm)
    assert y0.shape == y1.shape and not np.array_equal(y0, y1)
    np.testing.assert_array_equal(y1[:4], y0[4:8])  # slot 0 now carries slot 1's four outcomes


@pytest.mark.parametrize(
    "study,a,b,total",
    [
        ("world-paired-learning", "matched_centered_P24", "independent_centered_P24", 939),
        ("supervision-versus-context-features", "matched_corrected_P24", "script_best_expert_P24", 1002),
    ],
)
def test_portable_reversal_counts(study, a, b, total):
    import gzip

    folder = Path(__file__).resolve().parents[2] / "lab/experiments/results" / ("2026-12-16-" + study)
    counts = [0, 0]
    n = 0
    streams = set()
    with gzip.open(folder / "rows.jsonl.gz") as f:
        for line in f:
            t = json.loads(line)
            if t["stratum"] != "synthetic":
                continue
            pair = [t["profits"][k] for k in ("lo", "hi")]
            if (pair[0][0] - pair[0][1]) * (pair[1][0] - pair[1][1]) >= 0:
                continue
            n += 1
            streams.add(t["stream"])
            target = "".join(str(int(v > u)) for u, v in pair)
            for j, k in enumerate((a, b)):
                counts[j] += t["preds"][k][:2] == target
    data = json.loads((folder / "result.json").read_text())["primary"]
    assert (n, len(streams)) == (total, 32)
    assert [v / n for v in counts] == [data["a"], data["b"]]
