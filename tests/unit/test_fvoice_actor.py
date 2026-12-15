"""Tests for lab.farm_voice.actor on manufactured tasks only (no benchmark, real case, model, network or GPU)."""

from __future__ import annotations

import copy
import json
import re

import numpy as np
import pytest

from lab.farm_search import engine, policy
from lab.farm_voice import actor
from lab.field_views import farm


def _task(catalog, *, plots=4, money=100, days=10, task_id="invented-task"):
    """catalog: name -> (seed_price, maturity_days, yield_per_harvest, fruit_price)."""
    crops = {
        name: {
            "id": f"id-{name}",
            "name": f"Name {name}",
            "seed_price": s,
            "maturity_days": m,
            "yield_per_harvest": y,
            "fruit_price": p,
        }
        for name, (s, m, y, p) in catalog.items()
    }
    return {
        "task_id": task_id,
        "difficulty": 1,
        "initial_money": money,
        "farmland_count": plots,
        "duration_days": days,
        "available_crops": sorted(crops),
        "crop_catalog": crops,
        "rules": {"day_numbering": "1-based", "harvest_day": "plant_day + maturity_days"},
    }


MULTI = {"apple": (10, 2, 1, 25), "berry": (20, 3, 1, 60), "cherry": (5, 4, 2, 12)}


def _multi_indices(task):
    _, _, path = engine.rollout(task, 1)
    return [i for i, t in enumerate(path) if len(t["crops"]) >= 2], path


def _random_task(rng, n):
    catalog = {
        f"c{i}": (
            int(rng.integers(1, 80)),
            int(rng.integers(1, 9)),
            int(rng.integers(1, 5)),
            int(rng.integers(1, 90)),
        )
        for i in range(int(rng.integers(1, 6)))
    }
    return _task(
        catalog,
        plots=int(rng.integers(0, 12)),
        money=int(rng.integers(0, 600)),
        days=int(rng.integers(1, 25)),
        task_id=f"random-{n}",
    )


def test_fork_schema_and_ids():
    forks = actor.build(_task(MULTI), True)
    assert forks
    for fork in forks:
        assert list(fork) == ["id", "task", "ix", "options"]
        assert re.fullmatch(r"[0-9a-f]{64}", fork["id"])
        assert fork["task"] == "invented-task" and isinstance(fork["ix"], int)
        assert len({f["id"] for f in forks}) == len(forks)
        for option in fork["options"]:
            assert list(option) == ["id", "prompt", "crop", "raw", "features", "prior"]
            assert option["id"] == actor.sha(option["prompt"])
            assert len(option["raw"]) == 7 and len(option["features"]) == 17
            assert all(type(x) is float for x in option["raw"] + option["features"] + [option["prior"]])
    json.dumps(forks, allow_nan=False)


def test_decision_selection_training_and_test():
    task = _task(MULTI, plots=6, money=200, days=20)
    multi, path = _multi_indices(task)
    assert len(multi) >= 3
    train = actor.build(task, True)
    assert [f["ix"] for f in train] == sorted({multi[0], multi[len(multi) // 2], multi[-1]})
    test = actor.build(task, False)
    assert [f["ix"] for f in test] == [multi[len(multi) // 2]]
    for fork in train + test:
        step = path[fork["ix"]]
        assert [o["crop"] for o in fork["options"]] == step["crops"]  # alphabetical engine order is kept
        assert len(fork["options"]) >= 2
        assert [o["prior"] for o in fork["options"]] == list(map(float, step["prior"]))
        for k, o in enumerate(fork["options"]):
            assert o["features"] == step["features"][k].tolist()
    assert train[0]["ix"] == multi[0] and train[-1]["ix"] == multi[-1]


def test_two_multi_decisions_dedupe_indices():
    task = _task({"a": (10, 2, 1, 25), "b": (20, 3, 1, 60)}, plots=1, money=25, days=4)
    multi, _ = _multi_indices(task)
    assert len(multi) == 1
    assert [f["ix"] for f in actor.build(task, True)] == multi == [f["ix"] for f in actor.build(task, False)]


def test_raw_hand_values_first_decision():
    task = _task(MULTI, plots=4, money=100, days=10)
    fork = actor.build(task, True)[0]
    assert fork["ix"] == 0
    raw = {o["crop"]: o["raw"] for o in fork["options"]}
    assert raw == {
        "apple": [10.0, 2.0, 25.0, 9.0, 100.0, 4.0, 0.0],
        "berry": [20.0, 3.0, 60.0, 9.0, 100.0, 4.0, 0.0],
        "cherry": [5.0, 4.0, 24.0, 9.0, 100.0, 4.0, 0.0],
    }


def test_raw_reproduces_engine_features_everywhere():
    rng = np.random.default_rng(7)
    seen_later = 0
    for n in range(300):
        task = _random_task(rng, n)
        for training in (True, False):
            for fork in actor.build(task, training):
                seen_later += fork["ix"] > 0
                if fork["options"][0]["crop"] == actor.NOOP:
                    continue
                for o in fork["options"]:
                    seed, days, gross, remaining, cash, free, pending = (int(x) for x in o["raw"])
                    row = farm._crop_table(task)[o["crop"]]
                    assert (seed, days, gross) == (row["seed"], row["days"], row["gross"])
                    again = engine._features([row], remaining, free, cash, pending)[0]
                    assert again.tolist() == o["features"]
                    assert cash >= 0 and 1 <= free and pending >= 0
    assert seen_later > 20  # later decisions (nonzero cash/pending state) were exercised


def test_prompt_exact_four_lines_and_no_leaks():
    task = _task(MULTI)
    for fork in actor.build(task, True):
        for o in fork["options"]:
            lines = o["prompt"].split("\n")
            assert len(lines) == 4
            assert lines[0].startswith("Crop: ") and lines[1].startswith("Situation: ")
            assert lines[2] == f"Question: {actor.QUESTION}" and lines[3] == "Assessment:"
            assert all(line.strip() == line and "\r" not in line for line in lines)
            low = (
                o["prompt"].lower().replace("seed cost", "").replace("gross minus", "").replace("best return rate", "")
            )
            for word in ("apple", "berry", "cherry", "id-", "name ", "invented", "seed 0", "profit", "reward"):
                assert word not in low
            assert not re.search(r"\bnet\b|priorit|reference|label|chosen|river|stone", low)
            assert "(5, 4, 24), (10, 2, 25), (20, 3, 60)" in o["prompt"]  # sorted numeric triples
    first = actor.build(_task(MULTI, plots=4, money=100, days=10), True)[0]["options"][0]["prompt"]
    assert (
        first.splitlines()[0]
        == "Crop: seed cost 10 per plot, matures 2 days after planting, gross 25 per plot at harvest."
    )
    assert "9 days remain after today, cash is 100, 4 plots are free" in first
    assert "pending harvest already planted is expected to sell for 0 in total" in first


def test_prompt_does_not_depend_on_names_ids_or_other_options():
    base = _task(MULTI, plots=6, money=200, days=20)
    renamed = _task({f"zz_{k}": v for k, v in MULTI.items()}, plots=6, money=200, days=20, task_id="other-task")
    a, b = actor.build(base, True), actor.build(renamed, True)
    assert [[o["prompt"] for o in f["options"]] for f in a] == [[o["prompt"] for o in f["options"]] for f in b]
    assert [[o["id"] for o in f["options"]] for f in a] == [[o["id"] for o in f["options"]] for f in b]
    assert [f["id"] for f in a] != [f["id"] for f in b] and {f["task"] for f in b} == {"other-task"}
    # An option's prompt is the same whichever other crops were eligible at that decision.
    solo = actor.prompt_for(a[0]["options"][0]["raw"], actor._catalog(farm._crop_table(base)))
    assert solo == a[0]["options"][0]["prompt"]


def test_repeated_triples_allowed_and_alphabetical_tie_order():
    task = _task({"a": (10, 2, 1, 25), "b": (10, 2, 1, 25), "c": (30, 2, 1, 40)}, days=3, plots=2, money=40)
    fork = actor.build(task, True)[0]
    assert [o["crop"] for o in fork["options"]] == ["a", "b", "c"]
    assert fork["options"][0]["prompt"] == fork["options"][1]["prompt"]
    assert fork["options"][0]["id"] == fork["options"][1]["id"] != fork["options"][2]["id"]
    assert fork["options"][0]["prompt"].count("(10, 2, 25), (10, 2, 25)") == 1
    assert len(actor.questions([fork])) == 2  # identical prompts are deduplicated


def test_body_matches_forced_rollout_and_default_choice():
    task = _task(MULTI, plots=6, money=200, days=20)
    for training in (True, False):
        for fork in actor.build(task, training):
            _, default_profit, path = engine.rollout(task, 1)
            chosen = path[fork["ix"]]["chosen"]
            for j, o in enumerate(fork["options"]):
                text, profit = actor.body(task, fork, j)
                plan, want, _ = engine.rollout(task, 1, force=(fork["ix"], o["crop"]))
                assert text == policy.encode(plan) == actor.encode(plan) and profit == want
                assert json.loads(text)["task_id"] == "invented-task" and isinstance(profit, int)
                if j == chosen:
                    assert profit == default_profit
    train = actor.build(task, True)
    profits = {actor.body(task, f, j)[1] for f in train for j in range(len(f["options"]))}
    assert len(profits) > 1  # forcing a different crop changes the outcome somewhere


def test_no_choice_keeps_single_option_fork():
    task = _task({"a": (10, 2, 1, 25)}, plots=2, money=30, days=4)
    for training in (True, False):
        forks = actor.build(task, training)
        assert len(forks) == 1 and forks[0]["ix"] == 0 and len(forks[0]["options"]) == 1
        assert forks[0]["options"][0]["crop"] == "a"
        text, profit = actor.body(task, forks[0], 0)
        plan, want, _ = engine.rollout(task, 1)
        assert (text, profit) == (actor.encode(plan), want)
    report = actor.summary(actor.build(task, True), actor.build(task, False))
    assert report["practice"]["no_choice_forks"] == 1 and report["test"]["dummy_forks"] == 0


@pytest.mark.parametrize(
    "task",
    [
        _task({"a": (10, 2, 1, 25)}, money=5),
        _task({"a": (10, 2, 1, 25)}, plots=0),
        _task({"a": (10, 2, 1, 5)}),
        _task({"a": (10, 5, 1, 25)}, days=5),
    ],
)
def test_dummy_when_no_decision_exists(task):
    for training in (True, False):
        forks = actor.build(task, training)
        assert len(forks) == 1 and forks[0]["ix"] == 0 and len(forks[0]["options"]) == 1
        option = forks[0]["options"][0]
        assert option["raw"] == [0.0] * 7 and option["features"] == [0.0] * 17 and option["prior"] == 0.0
        assert option["id"] == actor.sha(option["prompt"]) and option["prompt"].count("\n") == 3
        text, profit = actor.body(task, forks[0], 0)
        assert json.loads(text) == {"task_id": "invented-task", "days": []} and profit == 0
    summary = actor.summary(actor.build(task, True), actor.build(task, False))
    assert summary["practice"]["dummy_forks"] == summary["test"]["dummy_forks"] == 1


def test_questions_rows_dedupe_and_summary_overlap():
    task_a = _task(MULTI, plots=6, money=200, days=20)
    task_b = _task({"x": (7, 2, 1, 30), "y": (9, 3, 1, 40)}, plots=3, money=80, days=9, task_id="other")
    practice = actor.build(task_a, True) + actor.build(task_a, True)  # the same task twice: identical prompts
    test = actor.build(task_a, False) + actor.build(task_b, False)
    rows = actor.questions(practice)
    assert all(list(r) == ["id", "prompt"] and r["id"] == actor.sha(r["prompt"]) for r in rows)
    assert len({r["id"] for r in rows}) == len(rows) == len(actor.questions(actor.build(task_a, True)))
    assert [r["id"] for r in rows] == [
        r["id"] for r in actor.questions(actor.build(task_a, True))
    ]  # first-occurrence order
    report = actor.summary(practice, test)
    ids_p = {r["id"] for r in rows}
    ids_t = [o["id"] for f in test for o in f["options"]]
    assert report["practice"]["forks"] == len(practice) and report["test"]["forks"] == len(test)
    assert report["overlap_unique_prompts"] == len(ids_p & set(ids_t))
    assert report["test_options_seen_in_practice"] + report["test_options_unseen"] == len(ids_t)
    assert report["test_options_unseen"] == sum(i not in ids_p for i in ids_t) > 0


def test_build_is_pure_and_deterministic():
    task = _task(MULTI, plots=6, money=200, days=20)
    before = copy.deepcopy(task)
    first = actor.build(task, True)
    assert task == before
    assert actor.build(task, True) == first
    assert actor.build(copy.deepcopy(task), True) == first
    with pytest.raises(TypeError):
        actor.build(task, 1)


def test_body_rejects_bad_inputs():
    task = _task(MULTI)
    fork = actor.build(task, True)[0]
    for bad in (-1, len(fork["options"]), True):
        with pytest.raises(ValueError, match="option index"):
            actor.body(task, fork, bad)
    with pytest.raises(ValueError, match="belongs to task"):
        actor.body(_task(MULTI, task_id="elsewhere"), fork, 0)
    drift = copy.deepcopy(fork)
    drift["options"][0]["features"][0] += 1e-3
    with pytest.raises(ValueError, match="drift"):
        actor.body(task, drift, 0)
    dummy = actor.build(_task({"a": (10, 2, 1, 25)}, money=5), True)[0]
    with pytest.raises(ValueError, match="no-op"):
        actor.body(task, {**dummy, "task": "invented-task"}, 0)


def test_prompts_fit_the_token_cap():
    tokenizer = farm.QWEN_TOKENIZER
    if not tokenizer.exists():
        pytest.skip("pinned local tokenizer absent")
    catalog = {f"c{i:02d}": (5 + 3 * i, 2 + i % 5, 1 + i % 3, 20 + 7 * i) for i in range(12)}
    task = _task(catalog, plots=20, money=5000, days=30)
    rows = actor.questions(actor.build(task, True))
    assert rows and max(farm.token_lengths(rows)) <= actor.MAX_TOKENS
