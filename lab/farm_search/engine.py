"""Deterministic Farm event simulator and proposal engine (offline, public rules only).

Planned experiment: [Farm proposal construction](../experiments/planned/2026-12-15-farm-proposal-construction.md).
Task schema and crop table come from ``lab.field_views.farm`` (``parse_prompt`` schema, ``_crop_table``). The engine
reads public fields only (``task_id``, ``duration_days``, ``farmland_count``, ``initial_money``, crop catalog), never
mutates the task, makes no game, model, network or GPU call, and holds no randomness.

Pseudocode:
    table = crop_table(task); D = duration; cash = initial money; free = plots; pending = {ripe_day: {crop: qty}}
    for day in 1..D:
        harvest everything with ripe_day == day; sell all fruit; cash += qty * gross; free += qty
        loop:                                              # one decision per pass
            crops = alphabetical crops with net > 0, day + maturity <= D, free >= 1, cash >= seed
            if none: break                                 # next day
            features[i] = 7 action-only values + 10 context values (see ``features_for``)
            prior[i]    = log utility of the policy head   # heads 0..3, see ``HEADS``
            score       = prior + adjust(features)         # adjust optional, learned additive term
            chosen      = argmax score (first index wins ties = alphabetical), or the forced crop on one decision
            qty = min(free, cash // seed); cash -= qty * seed; free -= qty; pending[day + maturity][crop] += qty
    profit = cash after the horizon - initial money; every planting ripens by D, so nothing is left unsold

Policy heads (utility u > 0; the prior is ``log u`` with cost = seed price, days = maturity):
    0: net / days            1: net / (cost * days)
    2: log(gross / cost) / days          3: net * floor(remaining / days) / cost,   remaining = D - day

Features (D = 17 columns, float64). First 7 are action-only:
    log(seed/50), log(days/5), log(gross/100), log(net/50), log(gross/seed), log(net/days), log(net/(days*seed))
Then 10 context columns (remaining = D - day, free = free plots, maxqty = min(free, cash // seed)):
    remaining/24, free/24, log(cash/(free*50)), days/remaining, floor(remaining/days)/6, (remaining % days)/days,
    maxqty/free, maxqty*seed/cash, log(1 + cash/(free*seed)), log(1 + pending_gross/(cash + 1))
No crop identity and no task id is a feature.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from lab.field_views import farm

DIM = 17
HEADS = (0, 1, 2, 3)
ACTION_DIM = 7

Adjust = Callable[[np.ndarray], "np.ndarray | None"]


def _check_head(head: Any) -> int:
    if isinstance(head, bool) or not isinstance(head, (int, np.integer)) or int(head) not in HEADS:
        raise ValueError(f"head must be an int in {HEADS}, got {head!r}")
    return int(head)


def _check_force(force: Any) -> tuple[int, str] | None:
    if force is None:
        return None
    if not isinstance(force, tuple) or len(force) != 2:
        raise ValueError(f"force must be a (decision_idx, crop) tuple, got {force!r}")
    idx, crop = force
    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or idx < 0:
        raise ValueError(f"force decision index must be a non-negative int, got {idx!r}")
    if not isinstance(crop, str):
        raise TypeError(f"force crop must be a str, got {crop!r}")
    return int(idx), crop


def _check_table(table: Mapping[str, Mapping[str, int]]) -> None:
    for crop, row in table.items():
        if row["seed"] <= 0 or row["days"] <= 0 or row["yield"] < 0:
            raise ValueError(f"crop {crop!r} has non-positive seed price or maturity: {dict(row)}")


def _log_prior(head: int, rows: Sequence[Mapping[str, int]], remaining: int) -> np.ndarray:
    values = []
    for row in rows:
        net, days, cost, gross = row["net"], row["days"], row["seed"], row["gross"]
        if head == 0:
            utility = net / days
        elif head == 1:
            utility = net / (cost * days)
        elif head == 2:
            utility = math.log(gross / cost) / days
        else:
            utility = net * (remaining // days) / cost
        values.append(math.log(utility))
    return np.array(values, dtype=np.float64)


def _features(
    rows: Sequence[Mapping[str, int]], remaining: int, free: int, cash: int, pending_gross: int
) -> np.ndarray:
    out = np.empty((len(rows), DIM), dtype=np.float64)
    for i, row in enumerate(rows):
        seed, days, gross, net = row["seed"], row["days"], row["gross"], row["net"]
        maxqty = min(free, cash // seed)
        out[i] = (
            math.log(seed / 50),
            math.log(days / 5),
            math.log(gross / 100),
            math.log(net / 50),
            math.log(gross / seed),
            math.log(net / days),
            math.log(net / (days * seed)),
            remaining / 24,
            free / 24,
            math.log(cash / (free * 50)),
            days / remaining,
            (remaining // days) / 6,
            (remaining % days) / days,
            maxqty / free,
            maxqty * seed / cash,
            math.log(1 + cash / (free * seed)),
            math.log(1 + pending_gross / (cash + 1)),
        )
    return out


def rollout(
    task: Mapping[str, Any],
    head: int,
    adjust: Adjust | None = None,
    force: tuple[int, str] | None = None,
) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    """Simulate one deterministic plan; return ``(plan, predicted_profit, trace)``.

    ``plan`` has the ``farm.plan_task`` shape (``task_id``, ``days`` with harvest/sell/buy_seeds/plant per active day).
    ``adjust(features)`` gets a fresh float64 ``(n, DIM)`` array and returns ``(n,)`` finite scores, or None for no
    adjustment; it is called for every nonempty decision, forced or not. ``force=(i, crop)`` makes the ``i``-th
    (zero based, counted over nonempty decisions) decision plant ``crop``; it must occur and ``crop`` must be eligible
    there, else ``ValueError``. ``trace`` has one dict per nonempty decision with ``crops``, ``features``, ``prior``,
    ``chosen`` (index into ``crops``) and ``day``.
    """
    head = _check_head(head)
    force = _check_force(force)
    table = farm._crop_table(task)
    _check_table(table)
    horizon = int(task["duration_days"])
    plots = int(task["farmland_count"])
    initial = int(task["initial_money"])
    if horizon < 1 or plots < 0 or initial < 0:
        raise ValueError(f"invalid horizon/plots/money: {horizon}, {plots}, {initial}")
    names = sorted(table)
    cash, free, pending_gross = initial, plots, 0
    ripe: dict[int, dict[str, int]] = {}
    days_out: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    decision = 0
    for day in range(1, horizon + 1):
        harvest = ripe.pop(day, {})
        harvest_ops = [{"crop": crop, "quantity": qty} for crop, qty in sorted(harvest.items())]
        sell_ops = [{"crop": crop, "quantity": qty * table[crop]["yield"]} for crop, qty in sorted(harvest.items())]
        for crop, qty in harvest.items():
            cash += qty * table[crop]["gross"]
            free += qty
            pending_gross -= qty * table[crop]["gross"]
        bought: dict[str, int] = {}
        while True:
            crops = [
                c
                for c in names
                if table[c]["net"] > 0 and day + table[c]["days"] <= horizon and free >= 1 and cash >= table[c]["seed"]
            ]
            if not crops:
                break
            rows = [table[c] for c in crops]
            remaining = horizon - day
            features = _features(rows, remaining, free, cash, pending_gross)
            prior = _log_prior(head, rows, remaining)
            score = prior
            if adjust is not None:
                delta = adjust(features.copy())
                if delta is not None:
                    delta = np.asarray(delta, dtype=np.float64)
                    if delta.shape != (len(crops),) or not np.all(np.isfinite(delta)):
                        raise ValueError(f"adjust must return finite shape ({len(crops)},), got {delta.shape}")
                    score = prior + delta
            if force is not None and force[0] == decision:
                if force[1] not in crops:
                    raise ValueError(f"forced crop {force[1]!r} is not eligible at decision {decision}: {crops}")
                chosen = crops.index(force[1])
            else:
                chosen = int(np.argmax(score))
            trace.append({"crops": crops, "features": features, "prior": prior, "chosen": chosen, "day": day})
            crop = crops[chosen]
            qty = min(free, cash // table[crop]["seed"])
            cash -= qty * table[crop]["seed"]
            free -= qty
            pending_gross += qty * table[crop]["gross"]
            at = day + table[crop]["days"]
            ripe.setdefault(at, {})
            ripe[at][crop] = ripe[at].get(crop, 0) + qty
            bought[crop] = bought.get(crop, 0) + qty
            decision += 1
        buy_ops = [{"crop": crop, "quantity": qty} for crop, qty in bought.items()]
        if harvest_ops or buy_ops:
            days_out.append(
                {
                    "day": day,
                    "harvest": harvest_ops,
                    "sell": sell_ops,
                    "buy_seeds": buy_ops,
                    "plant": [dict(op) for op in buy_ops],
                }
            )
    if force is not None and force[0] >= decision:
        raise ValueError(f"forced decision {force[0]} never occurs ({decision} decisions)")
    return {"task_id": task["task_id"], "days": days_out}, cash - initial, trace
