import itertools
import json
import random

import pytest

from lab.revision import world as W
from lab.revision.spec import Offer, World

if not W.planner_path().is_file():
    pytest.skip("pinned Farm planner is absent", allow_module_level=True)

E = (-2, -1, 0, 1, 2)


def test_stage_sizes_and_seed_starts():
    assert [len(W.worlds(s)) for s in ("smoke", "calibrate", "audit")] == [8, 32, 128]
    assert W.worlds("smoke")[0].seed == 51000
    assert W.worlds("calibrate")[0].seed == 52000
    assert W.worlds("audit")[0].seed == 53000


def test_deterministic():
    assert W.worlds("smoke") == W.worlds("smoke")
    assert json.dumps(W.build("smoke")) == json.dumps(W.build("smoke"))


@pytest.mark.parametrize("stage", ["smoke", "calibrate", "audit"])
def test_constraints(stage):
    seeds = set()
    for world in W.worlds(stage):
        assert isinstance(world, World) and world.horizon == 16
        assert world.seed not in seeds
        seeds.add(world.seed)
        task = W._task(world.seed)
        assert len(world.offers) == len({o.crop for o in world.offers}) == 3
        assert sum(o.cost for o in world.offers) <= task["initial_money"]
        assert len({o.estimate - o.actual for o in world.offers}) == 3
        for o in world.offers:
            assert isinstance(o, Offer) and o.crop in task["available_crops"]
            assert o.revenue > o.cost
            assert 4 <= o.actual <= 13 and o.estimate - o.actual in E
            assert 1 <= o.day <= 16 and 1 <= o.future <= 16 and o.day != o.future
            cutoff = 16 - o.actual
            assert o.day - cutoff in E and o.future - cutoff in E


def test_matches_recipe():
    """Re-derive one world from the documented draws and compare."""
    seed = 51000
    task = W._task(seed)
    cat = task["crop_catalog"]
    good = sorted(
        c for c in task["available_crops"] if cat[c]["yield_per_harvest"] * cat[c]["fruit_price"] > cat[c]["seed_price"]
    )
    combos = [t for t in itertools.combinations(good, 3) if sum(cat[c]["seed_price"] for c in t) <= 200]
    rng = random.Random(repr((0, seed)))
    crops = list(rng.choice(combos))
    rng.shuffle(crops)
    errs = rng.sample(E, 3)
    world = W.make_world(seed)
    assert [o.crop for o in world.offers] == crops
    assert [o.estimate - o.actual for o in world.offers] == errs


def test_payoff_matches_independent_arithmetic():
    for stage in ("smoke", "calibrate"):
        for world in W.worlds(stage):
            for bits in itertools.product((0, 1), repeat=3):
                for fut in (False, True):
                    assert W.payoff(world, bits, fut) == W.arithmetic(world, bits, fut)


def test_hand_checked_world():
    task = W._task(51000)
    crop = task["available_crops"][0]
    rec = task["crop_catalog"][crop]
    m = rec["maturity_days"]
    offer = Offer(crop, rec["seed_price"], rec["yield_per_harvest"] * rec["fruit_price"], m, m, 16 - m, 17 - m)
    world = World(51000, 16, (offer,))
    gain = offer.revenue - offer.cost
    assert W.payoff(world, (0,)) == gain  # matures exactly on day 16
    assert W.payoff(world, (0,), future=True) == -offer.cost  # one day late
    assert W.payoff(world, (1,)) == 0


def test_build_format():
    rows = W.build("smoke")
    assert len(rows) == 8
    for row in rows:
        assert set(row) == {"world", "current", "future"}
        assert len(row["current"]) == len(row["future"]) == 8
        assert all(type(x) is int for x in row["current"] + row["future"])
        assert row["current"][7] == row["future"][7] == 0  # 111 = skip all
        assert row["world"]["seed"] >= 51000 and len(row["world"]["offers"]) == 3
    world = W.worlds("smoke")[0]
    assert rows[0]["current"][0b001] == W.payoff(world, (0, 0, 1))
    json.dumps(rows)


def test_provenance_pin():
    info = W.provenance()
    assert info["pin"] == "569438708d3de1989ba9cbcd0667bf79d2cc5d30"
    assert info["planner_vs_pin"] == info["crop_data_vs_pin"] == "verified"


def test_unknown_stage_and_fail_closed(monkeypatch):
    with pytest.raises(ValueError):
        W.worlds("Smoke")
    monkeypatch.setattr(W, "_git_blob_check", lambda path: "MISMATCH")
    W.farm.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            W.farm()
    finally:
        monkeypatch.undo()
        W.farm.cache_clear()
