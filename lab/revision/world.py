"""Controlled Farm worlds for the one-slot revision instrument.

This is a controlled instrument built on the SelfImprove-Bench Farm generator and simulator. It is NOT an official
leaderboard score. Farm code is used unmodified from ``ignored/bench/rsi/benches/farm/farm_planner.py`` (git commit
``569438708d3de1989ba9cbcd0667bf79d2cc5d30`` of the bench checkout), loaded lazily by explicit file path, so importing
this module does not need the generator and a rental machine can use the pre-built tables from ``build`` instead.

World construction, per stage seed (``random.Random(repr((0, seed)))``; no model outcome is ever consulted):

1. ``generate_task(3, seed=seed, task_id="farm-<seed>")`` gives the difficulty-3 task (8 available crops, 16 plots,
   16 days, 200 starting cash). The seed is the task identity; repeated crop sets are not removed.
2. Candidate triples: all 3-subsets of the available crops, each crop with positive net return
   (``yield * fruit_price - seed_price > 0``) and total seed price <= starting cash. One triple is drawn with
   ``rng.choice`` over the lexicographically sorted candidates, then shuffled with ``rng.shuffle`` (offer order).
   A seed with no candidate is skipped (the next seed is used, so a stage always has its full count; this is the only skip rule).
3. Hidden true maturity ``m`` (actual) comes from the catalog. The shown estimate is ``m + e`` with three distinct
   ``e`` from ``rng.sample([-2, -1, 0, 1, 2], 3)`` (drawn unconditionally).
4. The cutoff is ``horizon - m``, the last planting day that still matures inside the horizon. Per crop, two
   offsets from ``rng.sample([-2, -1, 0, 1, 2], 2)`` (without replacement, so the days differ) give the first
   planting day ``day = cutoff + o1`` and the future planting day ``future = cutoff + o2``.

Choices: tuple of three bits in offer order, 0 = plant one seed on that day, 1 = skip. The seed is bought and planted on
that day; the fruit is harvested and sold automatically on ``day + m`` if that is <= horizon; otherwise the seed
cost is lost. Payoff is the profit of the real Farm ``simulate_plan``. Table index is ``4*b0 + 2*b1 + b2`` (binary
string ``b0 b1 b2`` = ``000``..``111``).

Limitations: only 3 crops from the 8 available are shown; a crop name can recur across worlds with different
dates and estimates; there is no sampling for balance across crops or cutoff offsets beyond what uniform draws give.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import os
import random
import subprocess
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from lab.revision.spec import Offer, World

PIN = "569438708d3de1989ba9cbcd0667bf79d2cc5d30"
REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / "ignored" / "bench" / "rsi"
FARM_REL = Path("benches/farm")
DIFFICULTY = 3
HORIZON = 16
OFFSETS = (-2, -1, 0, 1, 2)
STAGES = {"smoke": (8, 51000), "calibrate": (32, 52000), "audit": (128, 53000)}
_MODULE_NAME = "_pinned_farm_planner"


def planner_path() -> Path:
    """Explicit path of the pinned planner; override the file with REVISION_FARM_PLANNER."""
    override = os.environ.get("REVISION_FARM_PLANNER")
    return Path(override) if override else BENCH_ROOT / FARM_REL / "farm_planner.py"


def _git_blob_check(path: Path) -> str:
    """Compare a file to the blob at the pin. Returns 'verified', or a reason it was not verified."""
    rel = (FARM_REL / path.name).as_posix()
    try:
        head = subprocess.run(
            ["git", "-C", str(BENCH_ROOT), "rev-parse", f"{PIN}:{rel}"], capture_output=True, text=True, check=True
        ).stdout.strip()
        actual = subprocess.run(
            ["git", "hash-object", str(path)], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unverified ({type(exc).__name__})"
    return "verified" if head == actual else f"MISMATCH (pin {head}, file {actual})"


def provenance() -> dict[str, Any]:
    path = planner_path()
    crop = path.with_name("crop_data.json")
    return {
        "instrument": "controlled Farm instrument, not an official SelfImprove-Bench leaderboard",
        "upstream": "SelfImprove-Bench benches/farm/farm_planner.py, unmodified",
        "pin": PIN,
        "difficulty": DIFFICULTY,
        "horizon": HORIZON,
        "stages": {k: {"n": n, "first_seed": s} for k, (n, s) in STAGES.items()},
        "rng": "random.Random(repr((0, seed)))",
        "planner_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "crop_data_sha256": hashlib.sha256(crop.read_bytes()).hexdigest(),
        "planner_vs_pin": _git_blob_check(path),
        "crop_data_vs_pin": _git_blob_check(crop),
    }


@lru_cache(maxsize=1)
def farm() -> ModuleType:
    """Lazily import the pinned planner by explicit path (registered so its dataclasses work)."""
    path = planner_path()
    if not path.is_file():
        raise FileNotFoundError(f"pinned Farm planner not found: {path}")
    for f in (path, path.with_name("crop_data.json")):
        status = _git_blob_check(f)
        if status != "verified":  # fail closed: anything but an exact match to the pin is refused
            raise RuntimeError(f"{f.name} does not match pin {PIN}: {status}")
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def _task(seed: int) -> dict[str, Any]:
    return farm().generate_task(DIFFICULTY, seed=seed, task_id=f"farm-{seed}")


def make_world(seed: int) -> World | None:
    """Build the world for one seed, or None if no affordable positive-return triple exists."""
    task = _task(seed)
    catalog = task["crop_catalog"]
    good = [
        c
        for c in sorted(task["available_crops"])
        if catalog[c]["yield_per_harvest"] * catalog[c]["fruit_price"] - catalog[c]["seed_price"] > 0
    ]
    combos = [
        t for t in itertools.combinations(good, 3) if sum(catalog[c]["seed_price"] for c in t) <= task["initial_money"]
    ]
    if not combos:
        return None
    rng = random.Random(repr((0, seed)))
    crops = list(rng.choice(combos))
    rng.shuffle(crops)
    errors = rng.sample(OFFSETS, 3)
    offers = []
    for crop, err in zip(crops, errors, strict=True):
        rec = catalog[crop]
        m = rec["maturity_days"]
        assert 4 <= m <= 13, (crop, m)
        cutoff = task["duration_days"] - m
        first, later = rng.sample(OFFSETS, 2)
        day, future = cutoff + first, cutoff + later
        assert 1 <= day <= HORIZON and 1 <= future <= HORIZON and day != future
        offers.append(
            Offer(
                crop=crop,
                cost=rec["seed_price"],
                revenue=rec["yield_per_harvest"] * rec["fruit_price"],
                estimate=m + err,
                actual=m,
                day=day,
                future=future,
            )
        )
    return World(seed=seed, horizon=task["duration_days"], offers=tuple(offers))


def worlds(stage: str) -> list[World]:
    """Deterministic worlds for a stage; a seed is skipped only if it has no affordable positive-return triple."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {tuple(STAGES)}: {stage!r}")
    n, seed = STAGES[stage]
    out: list[World] = []
    while len(out) < n:
        world = make_world(seed)
        if world is not None:
            out.append(world)
        seed += 1
    return out


def plan(world: World, choices: tuple[int, ...], future: bool = False) -> dict[str, Any]:
    """Real Farm plan: buy and plant one seed per chosen offer, harvest and sell at maturity if within horizon."""
    days: dict[int, dict[str, list[dict[str, Any]]]] = {}

    catalog = _task(world.seed)["crop_catalog"]

    def at(day: int, op: str, crop: str, quantity: int = 1) -> None:
        days.setdefault(day, {}).setdefault(op, []).append({"crop": crop, "quantity": quantity})

    for offer, bit in zip(world.offers, choices, strict=True):
        if bit == 0:
            start = offer.future if future else offer.day
            at(start, "buy_seeds", offer.crop)
            at(start, "plant", offer.crop)
            if start + offer.actual <= world.horizon:
                at(start + offer.actual, "harvest", offer.crop)
                at(start + offer.actual, "sell", offer.crop, catalog[offer.crop]["yield_per_harvest"])  # all fruit
    order = ("harvest", "sell", "buy_seeds", "plant")
    return {
        "task_id": f"farm-{world.seed}",
        "days": [{"day": d, **{k: days[d][k] for k in order if k in days[d]}} for d in sorted(days)],
    }


def payoff(world: World, choices: tuple[int, ...], future: bool = False) -> int:
    """Profit of the real Farm simulator for choices (bit 0 = plant one seed, 1 = skip)."""
    if len(choices) != len(world.offers) or any(b not in (0, 1) for b in choices):
        raise ValueError(f"choices must be {len(world.offers)} bits in (0, 1): {choices!r}")
    task = _task(world.seed)
    for offer in world.offers:  # the world must be the one the seed regenerates
        rec = task["crop_catalog"][offer.crop]
        assert (offer.cost, offer.revenue, offer.actual) == (
            rec["seed_price"],
            rec["yield_per_harvest"] * rec["fruit_price"],
            rec["maturity_days"],
        )
    result = farm().simulate_plan(task, plan(world, choices, future))
    profit = result["profit"]
    assert isinstance(profit, int)
    return profit


def arithmetic(world: World, choices: tuple[int, ...], future: bool = False) -> int:
    """Independent closed-form payoff: revenue - cost if planted in time, -cost if planted too late, 0 if skipped."""
    total = 0
    for offer, bit in zip(world.offers, choices, strict=True):
        if bit == 0:
            start = offer.future if future else offer.day
            total += (offer.revenue if start + offer.actual <= world.horizon else 0) - offer.cost
    return total


def table(world: World, future: bool = False) -> list[int]:
    """Eight rewards for choices 000..111 (index 4*b0 + 2*b1 + b2)."""
    rows = [payoff(world, bits, future) for bits in itertools.product((0, 1), repeat=3)]
    assert rows == [arithmetic(world, bits, future) for bits in itertools.product((0, 1), repeat=3)]
    return rows


def build(stage: str) -> list[dict[str, Any]]:
    """Examiner tables for a stage (CPU only, never shown to the actor)."""
    return [{"world": asdict(w), "current": table(w), "future": table(w, True)} for w in worlds(stage)]
