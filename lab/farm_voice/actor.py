"""Farm actor forks: one frozen-extractor prompt per possible planting at chosen decisions (offline, CPU only).

Home: ``lab/farm_voice``. Engine: ``lab/farm_search/engine.py`` (head 1 = return rate). Task schema:
``lab.field_views.farm.parse_prompt``. The module makes no model, game, network or GPU call, holds no randomness and
never mutates the task. It reads public task fields only.

Pseudocode:
    path = rollout(v, head=1).trace                     # the default continuation, no adjustment, no forcing
    multi = [i for i, t in enumerate(path) if len(t.crops) >= 2]
    practice: ix in sorted({multi[0], multi[len//2], multi[-1]})     test: ix in [multi[len//2]]
    none multi: ix = 0 (first decision, one option; "no choice"); no decision at all: one dummy no-op option
    for each ix: one option per eligible crop, alphabetical (the engine order):
        raw      = [seed, maturity, gross, remaining, cash, free, pending_gross]   # inverted from the 17 features
        prompt   = 4 lines (Crop / Situation / Question / Assessment:); no names, ids, seed, label or reward
        id       = sha256(prompt)
    body(v, fork, j) = rollout(v, head=1, force=(ix, crop_j)) -> (compact JSON plan, predicted profit)

The prompt of one option never names the other options, the engine's choice, any computed net, ranking or profit.
Forks are independent; nothing in one fork reads another fork, a label or a reward.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lab.farm_search import engine
from lab.field_views import farm

HEAD = 1
RAW_DIM = 7
MAX_TOKENS = 768
NOOP = ""  # crop name of the dummy option used when a task has no decision at all
QUESTION = "How promising is planting the largest affordable batch of this crop now for final cash?"
_RAW_NAMES = ("seed_cost", "maturity_days", "gross_per_plot", "remaining_days", "cash", "free_plots", "pending_gross")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def encode(plan: Mapping[str, Any]) -> str:
    """Same compact plan encoding as ``lab.farm_search.policy.encode``."""
    return json.dumps(plan, separators=(",", ":"), allow_nan=False)


def _whole(x: float, what: str) -> int:
    n = round(x)
    if not math.isfinite(x) or abs(x - n) > 1e-6 * max(1.0, abs(n)):
        raise ValueError(f"{what} is not an integer after exp/round: {x!r}")
    return int(n)


def _raw(row: Mapping[str, int], f: np.ndarray, remaining: int) -> list[float]:
    """Invert one 17-feature row to the seven raw numbers; fail loud unless the engine features replay exactly."""
    seed = _whole(50 * math.exp(f[0]), "seed cost")
    days = _whole(5 * math.exp(f[1]), "maturity")
    gross = _whole(100 * math.exp(f[2]), "gross")
    if (seed, days, gross) != (row["seed"], row["days"], row["gross"]) or round(float(f[7]) * 24) != remaining:
        raise ValueError(f"features disagree with the public catalog: {(seed, days, gross)} vs {dict(row)}")
    free = _whole(float(f[8]) * 24, "free plots")
    cash = _whole(free * 50 * math.exp(f[9]), "cash")
    pending = _whole(math.expm1(f[16]) * (cash + 1), "pending gross")
    again = engine._features([row], remaining, free, cash, pending)[0]
    if not np.array_equal(again, f):
        raise ValueError("raw values do not reproduce the engine features")
    return [float(x) for x in (seed, days, gross, remaining, cash, free, pending)]


def _catalog(table: Mapping[str, Mapping[str, int]]) -> str:
    triples = sorted((row["seed"], row["days"], row["gross"]) for row in table.values())
    return ", ".join(f"({a}, {b}, {c})" for a, b, c in triples)


def prompt_for(raw: Sequence[float], catalog: str) -> str:
    """Four exact lines. Public facts only: no crop name, id, seed, choice, computed net, ranking or outcome."""
    seed, days, gross, remaining, cash, free, pending = (int(x) for x in raw)
    crop = f"seed cost {seed} per plot, matures {days} days after planting, gross {gross} per plot at harvest."
    situation = (
        f"{remaining} days remain after today, cash is {cash}, {free} plots are free, and the pending harvest "
        f"already planted is expected to sell for {pending} in total. The crop catalog lists "
        f"(seed cost, maturity days, gross per plot) for every crop: {catalog}. Planting one crop on one free plot "
        f"costs its seed cost, ripens on day planted plus maturity, and sells for its gross; a crop can only be "
        f"planted if it ripens by the last day, and a batch fills as many free plots as cash allows. Each later "
        f"planting follows one fixed routine: whenever a plot and cash are free, it plants the eligible crop with the "
        f"best return rate (gross minus seed cost, per seed cost, per maturity day), and every harvest is sold at once."
    )
    return f"Crop: {crop}\nSituation: {situation}\nQuestion: {QUESTION}\nAssessment:"


def _option(crop: str, raw: Sequence[float], features: Sequence[float], prior: float, catalog: str) -> dict[str, Any]:
    prompt = prompt_for(raw, catalog)
    return {
        "id": sha(prompt),
        "prompt": prompt,
        "crop": crop,
        "raw": [float(x) for x in raw],
        "features": [float(x) for x in features],
        "prior": float(prior),
    }


def _indices(path: Sequence[Mapping[str, Any]], training: bool) -> list[int]:
    multi = [i for i, t in enumerate(path) if len(t["crops"]) >= 2]
    if multi:
        return sorted({multi[0], multi[len(multi) // 2], multi[-1]}) if training else [multi[len(multi) // 2]]
    return [0] if path else []


def build(v: Mapping[str, Any], training: bool) -> list[dict[str, Any]]:
    """Forks for one public task, in decision order (exactly one at test). Uses the default head-1 rollout only."""
    if not isinstance(training, bool):
        raise TypeError(f"training must be a bool, got {training!r}")
    table = farm._crop_table(v)
    catalog = _catalog(table)
    horizon = int(v["duration_days"])
    task = str(v["task_id"])
    _, _, path = engine.rollout(v, HEAD)
    indices = _indices(path, training)
    if not indices:
        zero = _option(NOOP, [0.0] * RAW_DIM, [0.0] * engine.DIM, 0.0, catalog)
        return [{"id": sha(f"{task}\n0\nnoop"), "task": task, "ix": 0, "options": [zero]}]
    forks = []
    for ix in indices:
        step = path[ix]
        remaining = horizon - int(step["day"])
        options = []
        for k, crop in enumerate(step["crops"]):
            raw = _raw(table[crop], step["features"][k], remaining)
            options.append(_option(crop, raw, step["features"][k], step["prior"][k], catalog))
        forks.append({"id": sha(f"{task}\n{ix}"), "task": task, "ix": ix, "options": options})
    return forks


def body(v: Mapping[str, Any], fork: Mapping[str, Any], j: int) -> tuple[str, int]:
    """Plan JSON and predicted profit when option ``j`` is forced at ``fork['ix']`` and the head-1 routine continues."""
    if isinstance(j, bool) or not isinstance(j, (int, np.integer)) or not 0 <= j < len(fork["options"]):
        raise ValueError(f"option index {j!r} outside 0..{len(fork['options']) - 1}")
    if str(v["task_id"]) != fork["task"]:
        raise ValueError(f"fork belongs to task {fork['task']!r}, not {v['task_id']!r}")
    option = fork["options"][int(j)]
    if option["crop"] == NOOP:
        plan, profit, path = engine.rollout(v, HEAD)
        if path:
            raise ValueError("no-op option used on a task that has decisions")
        return encode(plan), int(profit)
    ix = int(fork["ix"])
    plan, profit, path = engine.rollout(v, HEAD, force=(ix, option["crop"]))
    step = path[ix]
    k = step["crops"].index(option["crop"])
    if not np.array_equal(step["features"][k], np.asarray(option["features"], dtype=np.float64)):
        raise ValueError("fork features no longer match the rollout (task or engine drift)")
    return encode(plan), int(profit)


def questions(forks: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Extractor rows ``{id, prompt}`` in first-occurrence order; identical prompts are deduplicated (same id)."""
    seen: dict[str, str] = {}
    for fork in forks:
        for option in fork["options"]:
            if seen.setdefault(option["id"], option["prompt"]) != option["prompt"]:
                raise ValueError(f"sha256 collision for {option['id']}")
    return [{"id": k, "prompt": p} for k, p in seen.items()]


def summary(practice: Sequence[Mapping[str, Any]], test: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts per role plus exact cross-role prompt overlap, and no-choice / dummy forks. Inputs are fork lists."""
    q = {"practice": questions(practice), "test": questions(test)}
    ids = {k: {r["id"] for r in rows} for k, rows in q.items()}
    out: dict[str, Any] = {}
    for role, forks in (("practice", practice), ("test", test)):
        out[role] = {
            "forks": len(forks),
            "options": sum(len(f["options"]) for f in forks),
            "unique_prompts": len(q[role]),
            "no_choice_forks": sum(len(f["options"]) == 1 for f in forks),
            "dummy_forks": sum(f["options"][0]["crop"] == NOOP for f in forks),
        }
    test_ids = [o["id"] for f in test for o in f["options"]]
    out["overlap_unique_prompts"] = len(ids["practice"] & ids["test"])
    out["test_options_seen_in_practice"] = sum(i in ids["practice"] for i in test_ids)
    out["test_options_unseen"] = sum(i not in ids["practice"] for i in test_ids)
    return out
