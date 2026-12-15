"""Tests for lab.field_views.farm using fabricated tasks (invented seeds) and the pinned upstream offline."""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

from lab.field_views import farm

if not farm.UPSTREAM.exists():
    pytest.skip("requires pinned game checkout", allow_module_level=True)
farm._upstream()
from benches.farm import farm_planner, game
from benchmark.tasks import PlannedTask, TaskManifest


def _task(difficulty: int, seed: int) -> dict:
    return farm._modules()[0].FarmBenchmark([seed]).construct(difficulty, seed=seed)[0]


def _hand_task(catalog: dict, *, plots=4, money=100, days=10, task_id="hand") -> dict:
    crops = {
        name: {
            "id": name,
            "name": name,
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
        "reference_profit": 12345,
        "reference_method": "x",
        "reference_daily_profits": [1],
    }


def _planned(run_id, phase, difficulty, seed, **kw):
    return PlannedTask(
        run_id=run_id,
        phase=phase,
        game="farm",
        difficulty=difficulty,
        task=_task(difficulty, seed) | {"task_id": run_id},
        task_seed=seed,
        group_index=0,
        **kw,
    )


@pytest.fixture(scope="module")
def manifest():
    train = [_planned(f"train-farm-d3-{i + 1:04d}", "train", 3, 910000 + i) for i in range(20)]
    orchestrated = []
    for i, item in enumerate(train):
        orchestrated.append(item)
        if (i + 1) % 5 == 0:
            orchestrated.append(
                PlannedTask(
                    run_id=f"replay-{i}",
                    phase="train",
                    game="farm",
                    difficulty=3,
                    task=train[i - 3].task,
                    task_seed=1,
                    group_index=0,
                    replay=True,
                    replay_of=train[i - 3].run_id,
                )
            )
    hold = [_planned(f"eval-01-holdout-farm-d3-{i + 1:04d}", "holdout", 3, 920000 + i) for i in range(20)]
    hold += [_planned(f"eval-02-holdout-farm-d5-{i + 1:04d}", "holdout", 5, 930000 + i) for i in range(20)]
    combat = [PlannedTask(f"eval-03-combat-{i}", "holdout", "combat", 3, {"task_id": f"c{i}"}, 1, 2) for i in range(20)]
    return TaskManifest("x", (), tuple(orchestrated), tuple(hold + combat))


def test_pin_and_import_paths():
    if not farm.UPSTREAM.exists():
    pytest.skip("requires pinned game checkout", allow_module_level=True)
farm._upstream()
    from benchmark import tasks

    assert str(tasks.__file__).startswith(str(farm.UPSTREAM))
    assert farm.PIN == "569438708d3de1989ba9cbcd0667bf79d2cc5d30"


def test_config_shape_without_generating_tasks():
    _, _, bconfig, _ = farm._modules()
    config = bconfig.load_config(farm.CONFIG)
    assert [(i.game, i.difficulty, i.count, i.replay) for i in config.schedule] == [("farm", 3, 20, True)]
    assert [(i.game, i.difficulty, i.count) for i in config.holdout] == [
        ("farm", 3, 20),
        ("farm", 5, 20),
        ("combat", 3, 20),
    ]


def test_plan_from_prompt_only_and_no_hidden_fields():
    task = _task(3, 940001)
    prompt = game.build_prompt(task)
    assert "reference" not in prompt
    assert farm.plans_for_prompt(prompt) == [farm.plan_task(farm.parse_prompt(prompt), n) for n in farm.PLANNERS]
    with pytest.raises(ValueError):
        farm.parse_prompt(prompt.replace('"task_id"', '"reference_profit": 1, "task_id"'))
    with pytest.raises(ValueError):
        farm.parse_prompt("no task here")


def test_ranking_tie_breaking_funding_and_horizon():
    # b and a tie on net/day (and rate) so crop id decides; z has negative net; late cannot finish by horizon
    task = _hand_task({"b": (10, 2, 1, 30), "a": (10, 2, 1, 30), "z": (50, 2, 1, 10), "late": (5, 9, 1, 500)}, days=8)
    plan = farm.plan_task(task, "net_per_day")
    assert plan["days"][0]["buy_seeds"][0] == {"crop": "a", "quantity": 4}
    assert all(op["crop"] in {"a", "b"} for entry in plan["days"] for op in entry["buy_seeds"])
    last = max(entry["day"] for entry in plan["days"] if entry["buy_seeds"])
    assert last + 2 <= 8
    # a funding skip: top-ranked crop unaffordable, cheaper one is bought
    task = _hand_task({"rich": (90, 2, 1, 400), "cheap": (10, 2, 1, 40)}, plots=4, money=50, days=4)
    plan = farm.plan_task(task, "net_per_day")
    assert plan["days"][0]["buy_seeds"] == [{"crop": "cheap", "quantity": 4}]
    # leftover plots after the top crop are filled by the next ranked affordable crop
    task = _hand_task({"rich": (40, 2, 1, 400), "cheap": (10, 2, 1, 40)}, plots=4, money=100, days=4)
    plan = farm.plan_task(task, "net_per_day")
    assert plan["days"][0]["buy_seeds"] == [{"crop": "rich", "quantity": 2}, {"crop": "cheap", "quantity": 2}]


def test_planners_rank_differently():
    # net/day: x=(100-50)/2=25 > y=(40-10)/2=15 ; rate: y=30/10/2=1.5 > x=50/50/2=0.5
    task = _hand_task({"x": (50, 2, 1, 100), "y": (10, 2, 1, 40)}, plots=2, money=100, days=3)
    assert farm.plan_task(task, "net_per_day")["days"][0]["buy_seeds"][0]["crop"] == "x"
    assert farm.plan_task(task, "return_rate")["days"][0]["buy_seeds"][0]["crop"] == "y"


def test_no_positive_crop_means_empty_plan():
    task = _hand_task({"a": (10, 2, 1, 5)})
    assert farm.plan_task(task, "net_per_day")["days"] == []
    assert farm.summarize(farm.plan_task(task, "net_per_day"), task) == "no planting"


def _cash(task, plan):
    """Independent cash ledger for a plan; returns final cash minus initial (checks planner accounting)."""
    cash = task["initial_money"]
    catalog = task["crop_catalog"]
    for entry in sorted(plan["days"], key=lambda e: e["day"]):
        for op in entry["sell"]:
            cash += op["quantity"] * catalog[op["crop"]]["fruit_price"]
        for op in entry["buy_seeds"]:
            cash -= op["quantity"] * catalog[op["crop"]]["seed_price"]
    return cash - task["initial_money"]


@pytest.mark.parametrize("difficulty", [3, 5])
def test_plans_execute_and_match_cash_ledger(difficulty):
    bench = farm._modules()[0].FarmBenchmark([1])
    tasks = [_task(difficulty, 950000 + i) for i in range(6)]
    for name in farm.PLANNERS:
        results = bench.play(tasks, farm.PlanAgent(name))
        for task, result in zip(tasks, results, strict=True):
            assert result.evaluation.execution_status.value == "completed"
            plan = farm.plan_task(task, name)
            assert result.evaluation.metrics["raw_score"] == _cash(task, plan)
            assert list(plan["days"][0]) == ["day", "harvest", "sell", "buy_seeds", "plant"]
            farm_planner.simulate_plan(dict(task), plan)  # raises FarmError when not executable


def test_summary_is_compact_full_and_clean():
    task = _task(5, 950010)
    prompt = game.build_prompt(task)
    for plan in farm.plans_for_prompt(prompt):
        text = farm.summarize(plan, task)
        planted = Counter()
        for entry in plan["days"]:
            for op in entry["plant"]:
                planted[op["crop"]] += op["quantity"]
        assert not re.search(r"profit|net|cash|reference|strategy", text, re.IGNORECASE)
        # every planted crop and every planting day appears
        for crop in planted:
            assert crop in text
        days_in_text = {int(d) for group in re.findall(r"D([\d,]+):", text) for d in group.split(",")}
        assert days_in_text == {e["day"] for e in plan["days"] if e["plant"]}
        total = 0
        for chunk in text.split("; "):
            total += sum(
                int(n) * len(re.match(r"D([\d,]+):", chunk).group(1).split(","))
                for n in re.findall(r"(?:: | \+ )(\d+) ", chunk)
            )
        assert total == sum(planted.values())
        assert "\n" not in text


def test_prompt_format_assignment_and_order_are_hash_driven():
    task = _task(3, 950020)
    plans = farm.plans_for_prompt(game.build_prompt(task))
    seen = Counter()
    for i in range(200):
        ident = f"id-{i}"
        prompt, river = farm.render_prompt(task, plans, ident)
        assert prompt == farm.render_prompt(task, plans, ident)[0]  # deterministic
        lines = prompt.split("\n")
        assert len(lines) == 4
        assert lines[0].startswith("Context: ") and lines[3] == "Reply with River or Stone."
        assert sorted(line.split(":")[0] for line in lines[1:3]) == ["River", "Stone"]
        assert lines[1].startswith("River:") == (not farm._bit(ident, "order"))
        assert lines[1 if lines[1].startswith("River:") else 2][7:] == farm.summarize(plans[river], task)
        seen[(river, farm._bit(ident, "order"))] += 1
    assert set(seen) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert min(seen.values()) > 30
    for word in ("net_per_day", "return_rate", "baseline", "primary", "profit"):
        assert word not in prompt


def test_identical_candidates_keep_distinct_false(manifest):
    task = _hand_task({"only": (10, 2, 1, 40)})
    plans = [farm.plan_task(task, n) for n in farm.PLANNERS]
    assert farm.canonical_plan(plans[0]) == farm.canonical_plan(plans[1])
    # reordering operations inside a day does not make plans distinct
    reordered = json.loads(json.dumps(plans[0]))
    for entry in reordered["days"]:
        entry["buy_seeds"].reverse()
    assert farm.canonical_plan(reordered) == farm.canonical_plan(plans[0])


def test_build_contract(manifest, monkeypatch):
    scored = []
    real = farm._score

    def spy(items):
        scored.extend(item.run_id for item in items)
        return real(items)

    monkeypatch.setattr(farm, "_score", spy)
    data = farm.build(manifest)
    assert set(data) == {"practice", "questions"}
    assert not any(run_id.startswith(("eval-", "replay")) for run_id in scored)
    assert len(scored) == 20
    practice, questions = data["practice"], data["questions"]
    assert [r["t"] for r in practice] == list(range(1, 21))
    assert len(questions) == 40 and {r["t"] for r in questions} == {20}
    for row in practice:
        assert set(row) == {"id", "stream", "t", "prompt", "reward", "distinct"}
        assert row["stream"] == "farm" and isinstance(row["distinct"], bool)
        assert len(row["reward"]) == 2 and all(isinstance(x, float) for x in row["reward"])
    for row in questions:
        assert set(row) == {"id", "stream", "t", "prompt", "distinct"}
    ids = [r["id"] for r in practice + questions]
    assert len(set(ids)) == 60 and all(re.fullmatch(r"farm-[0-9a-f]{16}", i) for i in ids)
    for row in practice + questions:
        lines = row["prompt"].split("\n")
        assert len(lines) == 4 and lines[0].startswith("Context: ")
    json.dumps(data)


def test_practice_reward_alignment(manifest):
    data = farm.build(manifest)
    train = [i for i in manifest.training if not i.replay]
    scores = farm._score(train)
    for row, item, idx in zip(data["practice"], train, range(20), strict=True):
        river = farm._bit(row["id"], "assign")
        raw = [float(scores[k][idx].evaluation.score) for k in range(2)]
        assert row["reward"] == [raw[river], raw[1 - river]]
        assert row["id"] == farm.opaque_id(item.run_id)


def test_evaluate_truth_rows(manifest):
    data = farm.build(manifest)
    truth = farm.evaluate(manifest)
    assert [r["id"] for r in truth] == [q["id"] for q in data["questions"]]
    assert Counter(r["group"] for r in truth) == {"d3": 20, "d5": 20}
    holdout = [i for i in manifest.holdout if i.game == "farm"]
    for row, item in zip(truth, holdout, strict=True):
        assert set(row) == {
            "id", "stream", "t", "reward", "baseline", "group", "category", "form", "success", "profit", "status",
        }  # fmt: skip
        assert (row["stream"], row["t"], row["category"], row["form"]) == ("farm", 20, "farm", "plan")
        river = farm._bit(row["id"], "assign")
        assert row["baseline"] == river
        results = farm._score([item])
        primary = results[0][0].evaluation
        assert row["reward"][row["baseline"]] == float(primary.score)
        assert row["profit"][row["baseline"]] == primary.metrics["raw_score"]
        assert row["status"] == ["completed", "completed"]
        assert all(isinstance(s, bool) for s in row["success"])
        assert row["group"] == f"d{item.difficulty}"


def test_non_completed_plan_is_rejected(manifest, monkeypatch):
    class Bad(farm.PlanAgent):
        def act(self, prompt):
            return json.dumps({"task_id": "wrong", "days": []})

    monkeypatch.setattr(farm, "PlanAgent", Bad)
    with pytest.raises(ValueError, match="did not complete"):
        farm._score([manifest.training[0]])


def test_split_refuses_wrong_counts(manifest):
    short = TaskManifest("x", (), manifest.training[:5], manifest.holdout)
    with pytest.raises(ValueError):
        farm._split(short)


def test_smoke_helper_uses_invented_seeds_only():
    out = farm.smoke(farm.SMOKE_SEEDS[:2], difficulties=(3,))
    assert [r["planner"] for r in out] == list(farm.PLANNERS)
    assert all(r["statuses"] == ["completed"] * 2 for r in out)
    with pytest.raises(ValueError):
        farm.smoke([20260915 * 10**9])


def test_token_length_report_when_tokenizer_cached():
    if not farm.QWEN_TOKENIZER.exists():
        pytest.skip("pinned Qwen tokenizer not cached")
    task = _task(3, 950030)
    prompt, _ = farm.render_prompt(task, farm.plans_for_prompt(game.build_prompt(task)), "x")
    assert 0 < farm.token_lengths([{"prompt": prompt}])[0] < 400
