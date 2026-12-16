import numpy as np
import pytest
import yaml

from lab.tool_worlds import corpus, policies, run
from tests.unit.test_tool_worlds import constructed


def rows_and_picks(D, picks_by_name):
    rows = [
        {"id": f"f{i}", "family": "a" if i % 2 else "b", "group": D.groups[i], "n": int(D.n[i]), "b": D.B[i].tolist(), "m": D.M[i].tolist()}
        for i in range(len(D))
    ]
    prices = list(policies.TEST_PRICES) + [0.0]
    picks = {}
    for name, ch in picks_by_name.items():
        picks[f"{name}|full"] = {repr(r): ch.pick(D.X, D.n, r).tolist() for r in prices}
    return rows, picks


def test_analyze_matches_independent_pure_python():
    D = constructed(80)
    built = policies.build(D, 0)
    rows, picks = rows_and_picks(D, built)
    res = run.analyze(rows, picks)
    assert res["files"] == 80 and res["units"] == 12 and res["gates"]["reversal_files_exist"]
    assert all(res["gates"].values())
    for c in res["comparisons"]:
        full = [{**r, "picks": {n: {p: v[i] for p, v in picks[n + "|full"].items()} for n in built}} for i, r in enumerate(rows)]
        assert run.slow_saving(full, c["treatment"], c["control"]) == pytest.approx(c["mean"], abs=1e-12)
        assert c["wins"] + c["losses"] + c["ties"] == 80 * 5
    assert res["policies"]["oracle"]["mean_norm"] <= min(r["mean_norm"] for r in res["policies"].values())
    rev = res["reversals"]
    assert rev["reversal_files"] > 0
    assert rev["policies"]["decomposed"]["both_correct_on_reversals"] >= rev["policies"]["price_only"]["both_correct_on_reversals"]
    assert all(len(set(v)) == 1 for v in picks["price_only|full"].values())  # one action per world for every file
    assert "full" in res["budgets"]


def test_analyze_rejects_a_store_that_is_not_the_length():
    D = constructed(10)
    rows, picks = rows_and_picks(D, {"fixed_store": policies.Fixed(0)})
    rows[0]["b"][0] += 5
    with pytest.raises(ValueError):
        run.analyze(rows, picks)


def test_config_is_consistent_with_code():
    cfg = yaml.safe_load((run.HERE / "configs/tool_worlds.yaml").read_text())
    for mode, fams in corpus.FAMILIES.items():
        assert set(cfg["caps"][mode]) == set(fams)
    assert all(isinstance(k, int) for k in cfg["budgets"])
    assert run.load_config(["mode=trial", "seed=1"])["seed"] == 1
    with pytest.raises(SystemExit):
        run.load_config(["nope=1"])
    with pytest.raises(SystemExit):
        run.load_config(["stage=fly"])
    roles = corpus.FAMILIES["trial"]
    assert {"calibrate", "test"} == set(roles.values())
    # nothing calibrated on a family that is tested
    assert not [f for f, r in roles.items() if r == "test" and f in {g for g, q in roles.items() if q == "calibrate"}]


def test_serialisation_is_stable(tmp_path):
    p = tmp_path / "x.json.gz"
    run.write_gz(p, {"b": 1, "a": [1.5]})
    first = p.read_bytes()
    run.write_gz(p, {"a": [1.5], "b": 1})
    assert p.read_bytes() == first and run.read_gz(p) == {"a": [1.5], "b": 1}
    with pytest.raises(ValueError):
        run.jdump({"x": float("nan")})
    assert np.isclose(run.slow_saving([{"n": 99, "b": [100, 10, 10, 10, 10, 10], "m": [0, 1, 1, 1, 1, 1],
        "picks": {"c": {repr(r): 0 for r in policies.TEST_PRICES}, "t": {repr(r): 1 for r in policies.TEST_PRICES}}}], "t", "c"),
        np.mean([(100 - 10 - r) / 100 for r in policies.TEST_PRICES]))


def test_analyze_handles_other_price_grids_and_extra_policies():
    D = constructed(60)
    built = policies.build(D, 0, extra=True)
    grid = policies.FOLLOWUP_PRICES
    rows = [
        {"id": f"f{i}", "family": "a", "group": D.groups[i], "n": int(D.n[i]), "b": D.B[i].tolist(), "m": D.M[i].tolist()}
        for i in range(len(D))
    ]
    picks = {f"{k}|full": {repr(r): v.pick(D.X, D.n, r).tolist() for r in list(grid) + [0.0]} for k, v in built.items()}
    res = run.analyze(rows, picks, grid)
    assert res["prices"] == list(grid) and any(c["treatment"] == "gap_world_scaled" for c in res["comparisons"])
    full = [{**r, "picks": {n: {p: v[i] for p, v in picks[n + "|full"].items()} for n in built}} for i, r in enumerate(rows)]
    for c in res["comparisons"]:
        assert run.slow_saving(full, c["treatment"], c["control"], grid) == pytest.approx(c["mean"], abs=1e-12)
    # the trial's smaller policy set silently skips pairs that need the extra chooser
    small = {k: v for k, v in picks.items() if "scaled" not in k}
    assert not any("scaled" in c["treatment"] + c["control"] for c in run.analyze(rows, small, grid)["comparisons"])
