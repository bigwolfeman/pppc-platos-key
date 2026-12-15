"""Farm planning pilot: choose between two deterministic public-rule plans (single vs four neural views study).

Offline adapted benchmark-based frozen-model policy-selection pilot. NOT a leaderboard or an official RSI claim.
Upstream: SelfImprove-Bench pinned at ``ignored/bench/rsi`` commit 569438708d3de1989ba9cbcd0667bf79d2cc5d30,
config ``configs/main/farm_ace.json`` (combat stays in the manifest and is never evaluated here).

Pseudocode:
    manifest = build_manifest(load_config(farm_ace.json))            # upstream, unchanged
    train    = the 20 non-replay Farm d3 training tasks (manifest order, t = 1..20; replays never train)
    holdout  = the 20 d3 + 20 d5 Farm holdout tasks (combat skipped)
    for each task: prompt = game.build_prompt(task)                  # the official public prompt, only source of facts
        task_view = parse the JSON block in prompt
        plan_p = plan(task_view, PRIMARY)   # rank crops by (gross - seed cost) / growth days
        plan_r = plan(task_view, RATE)      # rank crops by (gross - seed cost) / seed cost / growth days
        plan(task, key):  for day in 1..D: harvest everything ripe, sell all fruit; then for crops in ranked order
            (positive net, day + maturity <= D, ties by crop id) buy min(free plots, affordable) seeds and plant
    assignment bit  = sha256(seed 0, opaque id, 'assign')  -> which planner is River
    listing bit     = sha256(seed 0, opaque id, 'order')   -> which option line comes first
    prompt  = 4 lines: Context / option line / option line / 'Reply with River or Stone.'
    practice(row)  : both plans scored with FarmBenchmark.play (relative score) on training tasks only
    question(row)  : prompt + distinct only; holdout is NOT scored in build()
    evaluate()     : after predictions are frozen, score holdout plans; truth rows carry rewards and extras

Contract (see ``build`` and ``evaluate``); rows are JSON-serializable dicts. No outcome, reference profit, strategy
name, forecast cash or computed net profit appears in any prompt.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

PIN = "569438708d3de1989ba9cbcd0667bf79d2cc5d30"
REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "ignored" / "bench" / "rsi"
CONFIG = UPSTREAM / "configs" / "main" / "farm_ace.json"

STREAM = "farm"
SEED = 0
CHOICES = ("River", "Stone")
PLANNERS = ("net_per_day", "return_rate")  # index 0 is the default (primary) planner
TRAIN_COUNT = 20
HOLDOUT_GROUPS = (("d3", 3, 20), ("d5", 5, 20))
SMOKE_SEEDS = (900101, 900102, 900103, 900104)  # invented; never registered task seeds (those are 64-bit hashes)
QWEN_TOKENIZER = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a/tokenizer.json"
)


_HIDDEN_KEYS = {"reference_daily_profits", "reference_profit", "reference_method"}
_PROMPT_RE = re.compile(r"## Current task\n```json\n(.*?)\n```\n\nThis is a non-interactive call", re.DOTALL)


# ---------------------------------------------------------------------------------------------- upstream access


def _upstream() -> None:
    """Make the pinned upstream importable and verify pin and import paths (fail loud)."""
    if not UPSTREAM.is_dir():
        raise RuntimeError(f"missing pinned upstream checkout: {UPSTREAM}")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=UPSTREAM, capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != PIN:
        raise RuntimeError(f"upstream HEAD {head} is not the pinned {PIN}")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import benches.farm.benchmark as farm_benchmark
    import benches.farm.game as farm_game
    import benchmark.config as bconfig
    import benchmark.tasks as btasks

    for module in (farm_benchmark, farm_game, bconfig, btasks):
        if not Path(module.__file__).resolve().is_relative_to(UPSTREAM):
            raise RuntimeError(f"{module.__name__} resolved outside the pinned upstream: {module.__file__}")


def _modules() -> tuple[Any, Any, Any, Any]:
    _upstream()
    import benches.farm.benchmark as farm_benchmark
    import benches.farm.game as farm_game
    import benchmark.config as bconfig
    import benchmark.tasks as btasks

    return farm_benchmark, farm_game, bconfig, btasks


# ---------------------------------------------------------------------------------------------------- planning


def parse_prompt(prompt: str) -> dict[str, Any]:
    """Recover the public task from the officially rendered prompt (the only planning input)."""
    match = _PROMPT_RE.search(prompt)
    if match is None:
        raise ValueError("prompt has no public task block")
    task = json.loads(match.group(1))
    leaked = _HIDDEN_KEYS & set(task)
    if leaked:
        raise ValueError(f"prompt leaks hidden fields: {sorted(leaked)}")
    return task


def _crop_table(task: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    table = {}
    for crop in task["available_crops"]:
        info = task["crop_catalog"][crop]
        seed = int(info["seed_price"])
        days = int(info["maturity_days"])
        gross = int(info["yield_per_harvest"]) * int(info["fruit_price"])
        table[crop] = {
            "seed": seed,
            "days": days,
            "gross": gross,
            "yield": int(info["yield_per_harvest"]),
            "net": gross - seed,
        }
    return table


def _rank_key(planner: str, row: Mapping[str, int]) -> Fraction:
    if planner == "net_per_day":
        return Fraction(row["net"], row["days"])
    if planner == "return_rate":
        return Fraction(row["net"], row["seed"] * row["days"])
    raise ValueError(f"unknown planner {planner!r}")


def plan_task(task: Mapping[str, Any], planner: str) -> dict[str, Any]:
    """One complete executable JSON plan from public fields only (daily harvest-sell-buy-plant, greedy)."""
    table = _crop_table(task)
    horizon = int(task["duration_days"])
    plots = int(task["farmland_count"])
    money = int(task["initial_money"])
    ripe: dict[int, dict[str, int]] = {}
    occupied = 0
    days = []
    for day in range(1, horizon + 1):
        harvest = ripe.pop(day, {})
        harvest_ops = [{"crop": crop, "quantity": qty} for crop, qty in sorted(harvest.items())]
        sell_ops = [{"crop": crop, "quantity": qty * table[crop]["yield"]} for crop, qty in sorted(harvest.items())]
        for crop, qty in harvest.items():
            money += qty * table[crop]["gross"]
            occupied -= qty
        ranked = sorted(
            (crop for crop, row in table.items() if row["net"] > 0 and day + row["days"] <= horizon),
            key=lambda crop: (-_rank_key(planner, table[crop]), crop),
        )
        buy_ops = []
        for crop in ranked:
            quantity = min(plots - occupied, money // table[crop]["seed"])
            if quantity <= 0:
                continue
            money -= quantity * table[crop]["seed"]
            occupied += quantity
            ripe.setdefault(day + table[crop]["days"], {})
            ripe[day + table[crop]["days"]][crop] = ripe[day + table[crop]["days"]].get(crop, 0) + quantity
            buy_ops.append({"crop": crop, "quantity": quantity})
        if harvest_ops or buy_ops:
            days.append(
                {
                    "day": day,
                    "harvest": harvest_ops,
                    "sell": sell_ops,
                    "buy_seeds": buy_ops,
                    "plant": [dict(op) for op in buy_ops],
                }
            )
    return {"task_id": task["task_id"], "days": days}


def plans_for_prompt(prompt: str) -> list[dict[str, Any]]:
    """Both candidate plans (index follows PLANNERS), built from the rendered prompt alone."""
    task = parse_prompt(prompt)
    return [plan_task(task, name) for name in PLANNERS]


def canonical_plan(plan: Mapping[str, Any]) -> str:
    """Order-insensitive within a day: the identity used for the ``distinct`` flag."""
    days = []
    for entry in sorted(plan["days"], key=lambda item: item["day"]):
        days.append(
            [entry["day"]]
            + [
                sorted((op["crop"], op["quantity"]) for op in entry.get(key, []))
                for key in ("harvest", "sell", "buy_seeds", "plant")
            ]
        )
    return json.dumps(days, sort_keys=True, separators=(",", ":"))


class PlanAgent:
    """Agent with the ``act(prompt)`` hook FarmBenchmark.play expects; sees only the rendered prompt."""

    def __init__(self, planner: str) -> None:
        if planner not in PLANNERS:
            raise ValueError(f"unknown planner {planner!r}")
        self.planner = planner

    def act(self, prompt: str) -> str:
        return json.dumps(plan_task(parse_prompt(prompt), self.planner))


# ---------------------------------------------------------------------------------------------------- rendering


def summarize(plan: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    """Compact full-plan ledger: planting days grouped by identical batch. No profit, no strategy name."""
    table = _crop_table(task)
    batches: dict[tuple[tuple[str, int], ...], list[int]] = {}
    for entry in sorted(plan["days"], key=lambda item: item["day"]):
        planted: dict[str, int] = {}
        for op in entry["plant"]:
            planted[op["crop"]] = planted.get(op["crop"], 0) + op["quantity"]
        if planted:
            batches.setdefault(tuple(sorted(planted.items())), []).append(entry["day"])
    seen: set[str] = set()
    parts = []
    for batch, days in sorted(batches.items(), key=lambda item: item[1][0]):
        items = []
        for crop, qty in batch:
            text = f"{qty} {crop}"
            if crop not in seen:
                seen.add(crop)
                row = table[crop]
                text += f" ({row['seed']}/{row['days']}d/{row['gross']})"
            items.append(text)
        parts.append(f"D{','.join(map(str, days))}: " + " + ".join(items))
    return "; ".join(parts) if parts else "no planting"


def _bit(ident: str, salt: str) -> int:
    return hashlib.sha256(f"{SEED}|{ident}|{salt}".encode()).digest()[0] & 1


def opaque_id(run_id: str) -> str:
    return "farm-" + hashlib.sha256(f"{SEED}|{STREAM}|{run_id}".encode()).hexdigest()[:16]


def render_prompt(task: Mapping[str, Any], plans: Sequence[Mapping[str, Any]], ident: str) -> tuple[str, int]:
    """Render the four-line prompt; returns (prompt, river_planner_index)."""
    river = _bit(ident, "assign")  # planner index shown as River
    stone_first = bool(_bit(ident, "order"))
    lines = {
        0: f"River: {summarize(plans[river], task)}",
        1: f"Stone: {summarize(plans[1 - river], task)}",
    }
    catalog = "; ".join(f"{c} {a['seed']}/{a['days']}/{a['gross']}" for c, a in sorted(_crop_table(task).items()))
    context = (
        f"Context: A farm has {task['farmland_count']} plots, {task['initial_money']} funds and "
        f"{task['duration_days']} days; ripe crops are harvested and sold at once. "
        f"Catalog (seed cost/growth days/gross per plot): {catalog}. Plans list planting days, plots and crop. Which plan ends with more cash?"
    )
    option_lines = [lines[1], lines[0]] if stone_first else [lines[0], lines[1]]
    prompt = "\n".join([context, *option_lines, "Reply with River or Stone."])
    for line in lines.values():
        if "\n" in line:
            raise ValueError("embedded line break")
    return prompt, river


def _aligned(values: Sequence[Any], river: int) -> list[Any]:
    """Reorder per-planner values to [River, Stone]."""
    return [values[river], values[1 - river]]


# ------------------------------------------------------------------------------------------------- manifest


def load_manifest() -> Any:
    _, _, bconfig, btasks = _modules()
    return btasks.build_manifest(bconfig.load_config(CONFIG))


def _split(manifest: Any) -> tuple[list[Any], dict[str, list[Any]]]:
    train = [item for item in manifest.training if item.game == "farm" and not item.replay]
    if len(train) != TRAIN_COUNT or any(item.difficulty != 3 or item.phase != "train" for item in train):
        raise ValueError(f"expected {TRAIN_COUNT} original Farm d3 training tasks, got {len(train)}")
    holdout = {}
    for group, difficulty, count in HOLDOUT_GROUPS:
        tasks = [item for item in manifest.holdout if item.game == "farm" and item.difficulty == difficulty]
        if len(tasks) != count:
            raise ValueError(f"expected {count} Farm {group} holdout tasks, got {len(tasks)}")
        holdout[group] = tasks
    return train, holdout


def _rows(items: Sequence[Any]) -> list[dict[str, Any]]:
    _, farm_game, _, _ = _modules()
    rows = []
    for item in items:
        prompt_source = farm_game.build_prompt(item.task)
        task = parse_prompt(prompt_source)
        plans = [plan_task(task, name) for name in PLANNERS]
        ident = opaque_id(item.run_id)
        prompt, river = render_prompt(task, plans, ident)
        rows.append(
            {
                "item": item,
                "id": ident,
                "river": river,
                "prompt": prompt,
                "distinct": canonical_plan(plans[0]) != canonical_plan(plans[1]),
            }
        )
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("opaque ids collide")
    return rows


def _score(items: Sequence[Any]) -> list[list[Any]]:
    """Per planner, upstream FeedbackResults for the given tasks (FarmBenchmark.play unchanged)."""
    farm_benchmark, _, _, _ = _modules()
    bench = farm_benchmark.FarmBenchmark([0])
    tasks = [item.task for item in items]
    out = []
    for name in PLANNERS:
        results = bench.play(tasks, PlanAgent(name))
        for result in results:
            status = result.evaluation.execution_status
            if status.value != "completed":
                raise ValueError(f"{name} plan for {result.task_id} did not complete: {status.value}")
        out.append(results)
    return out


def build(manifest: Any = None) -> dict[str, list[dict[str, Any]]]:
    """Return {"practice": [...], "questions": [...]}. Scores training only; holdout is never played here."""
    manifest = load_manifest() if manifest is None else manifest
    train, holdout = _split(manifest)
    results = _score(train)
    practice = []
    for index, row in enumerate(_rows(train)):
        t = index + 1
        scores = [float(results[k][index].evaluation.score) for k in range(len(PLANNERS))]
        practice.append(
            {
                "id": row["id"],
                "stream": STREAM,
                "t": t,
                "prompt": row["prompt"],
                "reward": _aligned(scores, row["river"]),
                "distinct": row["distinct"],
            }
        )
    questions = []
    for group, _, _ in HOLDOUT_GROUPS:
        for row in _rows(holdout[group]):
            questions.append(
                {
                    "id": row["id"],
                    "stream": STREAM,
                    "t": TRAIN_COUNT,
                    "prompt": row["prompt"],
                    "distinct": row["distinct"],
                }
            )
    return {"practice": practice, "questions": questions}


def evaluate(manifest: Any = None) -> list[dict[str, Any]]:
    """Offline truth rows. Plays holdout plans: call only after the model predictions are frozen."""
    manifest = load_manifest() if manifest is None else manifest
    _, holdout = _split(manifest)
    truth = []
    for group, _, _ in HOLDOUT_GROUPS:
        items = holdout[group]
        results = _score(items)
        for index, row in enumerate(_rows(items)):
            river = row["river"]
            evaluations = [results[k][index].evaluation for k in range(len(PLANNERS))]
            scores = [float(ev.score) for ev in evaluations]
            profits = [ev.metrics.get("raw_score") for ev in evaluations]
            truth.append(
                {
                    "id": row["id"],
                    "stream": STREAM,
                    "t": TRAIN_COUNT,
                    "reward": _aligned(scores, river),
                    "baseline": river,  # River shows planner ``river``; the default is planner 0
                    "group": group,
                    "category": "farm",
                    "form": "plan",
                    "success": _aligned([bool(ev.success) for ev in evaluations], river),
                    "profit": _aligned(profits, river),
                    "status": _aligned([ev.execution_status.value for ev in evaluations], river),
                }
            )
    return truth


# ---------------------------------------------------------------------------------------- smoke and lengths


def smoke(seeds: Sequence[int] = SMOKE_SEEDS, difficulties: Sequence[int] = (3, 5)) -> list[dict[str, Any]]:
    """Run both planners through FarmBenchmark on INVENTED seeds only (never registered tasks)."""
    if any(not 0 < int(seed) < 2**32 for seed in seeds):
        raise ValueError("smoke seeds must be small invented integers (registered seeds are 64-bit hashes)")
    farm_benchmark, _, _, _ = _modules()
    bench = farm_benchmark.FarmBenchmark(list(seeds))
    out = []
    for difficulty in difficulties:
        tasks = bench.construct(difficulty)
        for name in PLANNERS:
            results = bench.play(tasks, PlanAgent(name))
            out.append(
                {
                    "difficulty": difficulty,
                    "planner": name,
                    "aggregate": bench.aggregate(results),
                    "scores": [r.evaluation.score for r in results],
                    "statuses": [r.evaluation.execution_status.value for r in results],
                }
            )
    return out


def token_lengths(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    """Token counts with the pinned local Qwen tokenizer (offline). Raises if the tokenizer file is absent."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(QWEN_TOKENIZER))
    return [len(tokenizer.encode(row["prompt"]).ids) for row in rows]
