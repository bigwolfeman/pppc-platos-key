"""Controlled Farm worlds that differ in starting cash only, with fixed first-action forks.

Experiment: [World-paired decision learning](../experiments/planned/2026-12-16-world-paired-learning.md).
Protocol: [PROTOCOL.md](PROTOCOL.md).

Pseudocode:
    family(seed, shape, forced)  : draw 2d+2 fresh numeric crops (seed price, maturity, yield, price) with new
                                   (seed, days, gross) triples; official ``generate_task`` builds the task from them
    world(task, cash)            : copy the task, set ``initial_money = cash`` and recompute the official reference
                                   profit. Nothing else changes: same plots, horizon, catalog, rules
    eligible(task)               : crops the engine can plant at decision 0 (net > 0, 1 + days <= D, seed <= cash)
    draw_pairs(task_lo, rng, k)  : k distinct uniform 2-subsets of ``eligible(task_lo)`` with a random order, before any
                                   outcome. All of them are also eligible in every richer world
    fork_plan(task, crop, head)  : engine rollout whose first planting is forced to ``crop`` and continues with ``head``
    play(bench, task, plan)      : the official ``FarmBenchmark.play`` result; profit must equal the engine's forecast
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from lab.farm_search import engine
from lab.field_views import farm

ROLES = {
    "practice": 1,
    "independent_high": 2,
    "test_synthetic": 3,
    "test_official": 4,
    "test_large": 5,
    "smoke": 8,
    "calibration": 9,
}
YIELDS = (1, 2, 3, 5, 8, 10, 13, 20)
SHAPES = {"small": 3, "large": 5}  # official difficulty: 16 plots / 16 days / 8 crops, 24 / 24 / 12
BASE_PLOTS = 16
NAMESPACE = 20261216


def rng_for(role: str, *index: int, namespace: int = NAMESPACE) -> np.random.Generator:
    """Independent stream per role and index, never derived from outcomes."""
    return np.random.default_rng(np.random.SeedSequence([namespace, ROLES[role], *index]))


def triple(crop: Mapping[str, Any]) -> tuple[int, int, int]:
    """Action identity: public numbers (cost, maturity, gross)."""
    return (
        int(crop["seed_price"]),
        int(crop["maturity_days"]),
        int(crop["yield_per_harvest"]) * int(crop["fruit_price"]),
    )


def official_triples() -> set[tuple[int, int, int]]:
    farm._upstream()
    import benches.farm.farm_planner as fp

    return {triple(c.__dict__) for c in fp.load_crops().values()}


def draw_crop(rng: np.random.Generator) -> dict[str, int]:
    """One fresh crop: log-uniform seed price, ROI 1.25..4, maturity 4..13, positive net."""
    while True:
        seed = int(5 * round(math.exp(rng.uniform(math.log(10), math.log(450))) / 5))
        seed = max(10, seed)
        days = int(rng.integers(4, 14))
        roi = math.exp(rng.uniform(math.log(1.25), math.log(4.0)))
        yld = int(YIELDS[int(rng.integers(len(YIELDS)))])
        price = max(1, round(roi * seed / yld))
        if yld * price > seed:
            return {"seed_price": seed, "maturity_days": days, "yield_per_harvest": yld, "fruit_price": int(price)}


def draw_catalog(
    rng: np.random.Generator,
    n: int,
    taken: set[tuple[int, int, int]],
    forced: list[dict[str, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    """``n`` crops with distinct numeric triples not in ``taken`` (``forced`` crops keep theirs). ``taken`` is updated."""
    crops = [dict(c) for c in (forced or [])]
    local = {triple(c) for c in crops}
    require(len(local) == len(crops), "forced crops repeat a triple")
    while len(crops) < n:
        c = draw_crop(rng)
        t = triple(c)
        if t in taken or t in local:
            continue
        local.add(t)
        crops.append(c)
    taken |= local
    out = {}
    for c in crops:
        cid = f"x{int(rng.integers(10**6)):06d}"
        while cid in out:
            cid = f"x{int(rng.integers(10**6)):06d}"
        out[cid] = {"name": cid.upper(), **c}
    return out


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def planner():
    farm._upstream()
    import benches.farm.benchmark as fb
    import benches.farm.farm_planner as fp

    return fp, fb


def synthetic_task(shape: str, crops: Mapping[str, Mapping[str, Any]], task_id: str, seed: int) -> dict[str, Any]:
    """Official ``generate_task`` over a numeric crop file holding exactly the family's crops."""
    fp, _ = planner()
    difficulty = SHAPES[shape]
    require(len(crops) == 2 * difficulty + 2, "catalog size does not match shape")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "crops.json"
        path.write_text(json.dumps(crops))
        return fp.generate_task(difficulty, path, seed, task_id)


def official_task(shape: str, seed: int, index: int) -> dict[str, Any]:
    _, fb = planner()
    (task,) = fb.FarmBenchmark([seed]).construct(SHAPES[shape])
    task["task_id"] = f"{task['task_id']}-i{index}"
    return task


def world(task: Mapping[str, Any], cash: int, label: str) -> dict[str, Any]:
    """Same family with a different starting cash. The only edit besides the id and the reference profit."""
    fp, _ = planner()
    require(isinstance(cash, int) and cash > 0, "cash must be a positive int")
    new = json.loads(json.dumps(task))
    new["initial_money"] = int(cash)
    new["task_id"] = f"{task['task_id']}-{label}"
    new["reference_profit"] = fp.calculate_reference_profit(new)
    return new


def cash_for(task: Mapping[str, Any], per_plot: float) -> int:
    return round(per_plot * task["farmland_count"])


def eligible(task: Mapping[str, Any]) -> list[str]:
    """Crops the engine can plant at its first decision: ``trace[0]['crops']``."""
    table = farm._crop_table(task)
    horizon, cash = int(task["duration_days"]), int(task["initial_money"])
    return [
        c for c in sorted(table) if table[c]["net"] > 0 and 1 + table[c]["days"] <= horizon and table[c]["seed"] <= cash
    ]


def draw_pairs(task_lo: Mapping[str, Any], rng: np.random.Generator, k: int) -> list[tuple[str, str]]:
    """``k`` distinct uniform unordered pairs (random order) from the low-cash eligible set. Fewer if not enough exist."""
    names = eligible(task_lo)
    all_pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    take = min(k, len(all_pairs))
    idx = rng.permutation(len(all_pairs))[:take]
    out = []
    for i in sorted(idx.tolist()):
        a, b = all_pairs[i]
        out.append((a, b) if rng.integers(2) == 0 else (b, a))
    return out


def fork_plan(task: Mapping[str, Any], crop: str, head: int) -> tuple[dict[str, Any], int]:
    plan, predicted, _ = engine.rollout(task, head, force=(0, crop))
    return plan, int(predicted)


def first_decision(task: Mapping[str, Any], head: int) -> dict[str, Any]:
    """Unforced engine trace at decision 0: eligible crops, the 17 public features and the head's log prior."""
    _, _, trace = engine.rollout(task, head)
    return trace[0]


class Replay:
    """Return one fixed official plan body; confirm the rendered prompt shows the same task."""

    def __init__(self, body: str, task: Mapping[str, Any]):
        self.body, self.task, self.calls = body, task, 0

    def act(self, prompt: str) -> str:
        self.calls += 1
        shown = farm.parse_prompt(prompt)
        require(shown["task_id"] == self.task["task_id"], "prompt shows another task")
        require(shown["initial_money"] == self.task["initial_money"], "prompt shows another starting cash")
        return self.body


def play(bench: Any, task: Mapping[str, Any], plan: Mapping[str, Any], predicted: int) -> dict[str, Any]:
    """Execute through the unmodified official benchmark. Fail loud if the engine forecast and executor disagree."""
    actor = Replay(json.dumps(plan), task)
    (result,) = bench.play([task], actor)
    e = result.evaluation
    sim = result.trajectory[0].environment_response
    require(actor.calls == 1 and e.execution_status.value == "completed", "official execution did not complete")
    profit = e.metrics["raw_score"]
    require(profit == predicted, f"engine forecast {predicted} != executor profit {profit}")
    require(
        sim["initial_money"] == task["initial_money"] and sim["final_money"] - sim["initial_money"] == profit,
        "executor did not see the altered starting cash",
    )
    return {"profit": int(profit), "final": int(sim["final_money"]), "initial": int(sim["initial_money"])}
