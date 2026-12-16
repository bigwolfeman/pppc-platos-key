"""Build streams of worlds, run practice, fit readers, predict, grade. No Hydra here (see run.py).

Experiment: [World-paired decision learning](../experiments/refuted/2026-12-16-world-paired-learning.md).
Protocol: [PROTOCOL.md](PROTOCOL.md).

Pseudocode:
    build(cfg, design):                                   # before any outcome; deterministic from SeedSequence
        taken = official triples
        for stream, slot in practice: family f (fresh numeric crops), low world, high world (same family),
                                      fork pair (A, B) uniform among crops eligible at low cash,
                                      independent high world = NEW family containing the same A, B triples
        for stream: test families: synthetic small, synthetic large, official-generator small (fresh seeds);
                    triples never seen in any practice slot; each has low/high/high+25% worlds and <= K uniform pairs
    practice(stream): play A and B in every practice world through the official executor with the fixed continuation
    fit(stream, P): for sampling in (matched, independent) and kind in (centered, ordinary, action_only) fit on first P slots
    read(stream)  : for every test world and pair, each reader and script scores A and B from public numbers alone
    grade(stream) : play A and B in every test world, store profits; compare with the sealed predictions
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lab.farm_challenge import expert
from lab.field_views import farm

from . import readers, worlds

HIDDEN = ("reference_daily_profits", "reference_profit", "reference_method")
SAMPLINGS = ("matched", "independent")
WORLD_NAMES = ("lo", "hi", "hip")


def public(task: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in task.items() if k not in HIDDEN}


def crop_numbers(task: Mapping[str, Any], crop: str) -> tuple[int, int, int]:
    return worlds.triple(task["crop_catalog"][crop])


def option_rows(task: Mapping[str, Any], options: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    a = np.stack([readers.action_numbers(*crop_numbers(task, c)) for c in options])
    z = np.full(len(options), readers.context(int(task["initial_money"]), int(task["farmland_count"])))
    return a, z


# ------------------------------------------------------------------------------------------------- build
def _valid_family(task_lo: Mapping[str, Any]) -> bool:
    return len(worlds.eligible(task_lo)) >= 2


def _three(task: Mapping[str, Any], design: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    cash = {k: worlds.cash_for(task, design["per_plot"][k]) for k in WORLD_NAMES}
    return {k: worlds.world(task, cash[k], k) for k in WORLD_NAMES}


def _synthetic_family(
    role: str, index: tuple[int, ...], shape: str, taken: set, design: Mapping[str, Any], tag: str, ns: int
):
    rng = worlds.rng_for(role, *index, namespace=ns)
    n = 2 * worlds.SHAPES[shape] + 2
    while True:
        crops = worlds.draw_catalog(rng, n, taken)
        task = worlds.synthetic_task(shape, crops, tag, int(rng.integers(2**31)))
        w = _three(task, design)
        if _valid_family(w["lo"]):
            return task, w, rng


def build(
    cfg: Mapping[str, Any], design: Mapping[str, Any], smoke: bool = False, offset: int = 0
) -> list[dict[str, Any]]:
    """All streams, outcome-free. ``cfg`` supplies counts; ``smoke`` selects the disjoint smoke seed namespace; ``offset`` moves to another fresh one (follow-up)."""
    ns = worlds.NAMESPACE + (7 if smoke else 0) + offset
    official = worlds.official_triples()
    streams: list[dict[str, Any]] = []
    for s in range(cfg["streams"]):
        taken = set(official)  # action triples already used by this stream; never shared between its roles
        practice = []
        for i in range(cfg["practice_pool"]):
            task, w, rng = _synthetic_family("practice", (s, i), "small", taken, design, f"p{s}-{i}", ns)
            (pair,) = worlds.draw_pairs(w["lo"], rng, 1)
            forced = [{k: v for k, v in task["crop_catalog"][c].items() if k not in ("id", "name")} for c in pair]
            rng2 = worlds.rng_for("independent_high", s, i, namespace=ns)
            crops = worlds.draw_catalog(rng2, 2 * worlds.SHAPES["small"] + 2, taken, forced=forced)
            task_i = worlds.synthetic_task("small", crops, f"q{s}-{i}", int(rng2.integers(2**31)))
            hi_i = worlds.world(task_i, worlds.cash_for(task_i, design["per_plot"]["hi"]), "hi")
            ids = {worlds.triple(c): cid for cid, c in task_i["crop_catalog"].items()}
            practice.append(
                {
                    "slot": i,
                    "pair": list(pair),
                    "pair_independent": [ids[worlds.triple(task["crop_catalog"][c])] for c in pair],
                    "family": task["task_id"],
                    "worlds": {"lo": w["lo"], "hi": w["hi"], "hi_independent": hi_i},
                }
            )
        stream = {"stream": s, "practice": practice, "tests": []}
        streams.append(stream)
        for j in range(cfg["test_synthetic"]):
            tag = f"ts{s}-{j}"
            task, w, rng = _synthetic_family("test_synthetic", (s, j), "small", taken, design, tag, ns)
            pairs = worlds.draw_pairs(w["lo"], rng, cfg["pairs_per_family"])
            stream["tests"].append({"stratum": "synthetic", "family": task["task_id"], "pairs": pairs, "worlds": w})
        for j in range(cfg["test_large"]):
            task, w, rng = _synthetic_family("test_large", (s, j), "large", taken, design, f"tl{s}-{j}", ns)
            pairs = worlds.draw_pairs(w["lo"], rng, cfg["pairs_per_family"])
            stream["tests"].append({"stratum": "large", "family": task["task_id"], "pairs": pairs, "worlds": w})
        rng = worlds.rng_for("test_official", s, namespace=ns)
        j = 0
        while j < cfg["test_official"]:
            task = worlds.official_task("small", int(rng.integers(2_000_000_000, 4_000_000_000)), j)
            w = _three(task, design)
            if not _valid_family(w["lo"]):
                continue
            pairs = worlds.draw_pairs(w["lo"], rng, cfg["pairs_per_family"])
            stream["tests"].append({"stratum": "official", "family": task["task_id"], "pairs": pairs, "worlds": w})
            j += 1
    return streams


# ---------------------------------------------------------------------------------------------- execution
def play_fork(bench: Any, task: Mapping[str, Any], crop: str, head: int) -> dict[str, Any]:
    plan, predicted = worlds.fork_plan(task, crop, head)
    return worlds.play(bench, task, plan, predicted)


def run_practice(bench: Any, stream: Mapping[str, Any], head: int) -> list[dict[str, Any]]:
    """Official outcomes of both fork options in the low, high and independent high practice worlds."""
    rows = []
    for p in stream["practice"]:
        for wname, crops in (("lo", p["pair"]), ("hi", p["pair"]), ("hi_independent", p["pair_independent"])):
            task = p["worlds"][wname]
            for pos, crop in enumerate(crops):
                r = play_fork(bench, task, crop, head)
                rows.append({"slot": p["slot"], "world": wname, "pos": pos, "crop": crop, **r})
    return rows


def _y(row: Mapping[str, Any]) -> float:
    return math.log(row["final"])


def fit_stream(
    stream: Mapping[str, Any], outcomes: Sequence[Mapping[str, Any]], size: int, sampling: str, kind: str
) -> readers.Reader:
    """Fit on the first ``size`` slots. matched: lo + hi of one family. independent: lo + a different family's hi."""
    hi_name = "hi" if sampling == "matched" else "hi_independent"
    by = {(r["slot"], r["world"], r["pos"]): r for r in outcomes}
    a_rows, z_rows, y_rows, groups, folds, pairs = [], [], [], [], [], []
    for p in stream["practice"][:size]:
        i = p["slot"]
        for wname in ("lo", hi_name):
            task = p["worlds"][wname]
            crops = p["pair"] if wname != "hi_independent" else p["pair_independent"]
            first = len(a_rows)
            a, z = option_rows(task, crops)
            for pos in (0, 1):
                a_rows.append(a[pos])
                z_rows.append(z[pos])
                y_rows.append(_y(by[(i, wname, pos)]))
                groups.append(i * 2 + pos)
                folds.append(i)
            pairs.append((first, first + 1, i))
    return readers.fit(
        kind,
        np.array(a_rows),
        np.array(z_rows),
        np.array(y_rows),
        np.array(groups),
        np.array(folds),
        pairs,
    )


def script_trace(task: Mapping[str, Any]) -> dict[str, Any]:
    """Decision-0 features once and the log prior of each head, from the public task."""
    out = None
    priors = {}
    for h in expert.HEADS:
        t = worlds.first_decision(task, h)
        priors[h] = t["prior"]
        out = t
    return {"crops": out["crops"], "features": out["features"], "priors": priors}


def script_choices(task: Mapping[str, Any], options: Sequence[str], trace: Mapping[str, Any] | None = None):
    scores = readers.script_scores(trace or script_trace(task), options)
    return {name: readers.choose(s) for name, s in scores.items()}


def winner(pa: int, pb: int) -> int | None:
    """0 if the first option has strictly higher profit, 1 if the second, None for a tie."""
    return None if pa == pb else (0 if pa > pb else 1)


def best_script(stream: Mapping[str, Any], outcomes: Sequence[Mapping[str, Any]], size: int) -> str:
    """The scripted head with the most correct practice forks (matched worlds). Ties go to the first name."""
    by = {(r["slot"], r["world"], r["pos"]): r for r in outcomes}
    right = dict.fromkeys(readers.SCRIPT_NAMES, 0)
    for p in stream["practice"][:size]:
        for wname in ("lo", "hi"):
            win = winner(by[(p["slot"], wname, 0)]["profit"], by[(p["slot"], wname, 1)]["profit"])
            if win is None:
                continue
            for name, pick in script_choices(p["worlds"][wname], p["pair"]).items():
                right[name] += int(pick == win)
    return max(readers.SCRIPT_NAMES, key=lambda n: (right[n], -readers.SCRIPT_NAMES.index(n)))


def arm_name(sampling: str, kind: str, size: int) -> str:
    return f"{sampling}_{kind}_P{size}"


def fit_all(stream, outcomes, sizes: Sequence[int]) -> dict[str, readers.Reader]:
    out = {}
    for size in sizes:
        for sampling in SAMPLINGS:
            for kind in readers.KINDS:
                out[arm_name(sampling, kind, size)] = fit_stream(stream, outcomes, size, sampling, kind)
    return out


def read_pair(
    task_by_world: Mapping[str, Mapping[str, Any]],
    pair: Sequence[str],
    fitted: Mapping[str, readers.Reader],
    best: Mapping[int, str],
    primary: int,
    traces: Mapping[str, Any],
) -> dict[str, str]:
    """One prediction bit (0 first option, 1 second) per world and arm, from public fields only.

    ``swap_*`` arms rank the low and high worlds with the partner world's cash context. A prediction never sees the
    other option's outcome or the paired world's decision.
    """
    preds: dict[str, list[int]] = {}
    scripts = {w: script_choices(task_by_world[w], pair, traces[w]) for w in WORLD_NAMES}
    for name in readers.SCRIPT_NAMES:
        preds[name] = [scripts[w][name] for w in WORLD_NAMES]
    for size, name in best.items():
        preds[f"script_best_P{size}"] = [scripts[w][name] for w in WORLD_NAMES]
    for arm, reader in fitted.items():
        bits = []
        for w in WORLD_NAMES:
            a, z = option_rows(task_by_world[w], pair)
            bits.append(readers.choose(reader.score(a, z)))
        preds[arm] = bits
        if arm == arm_name("matched", "centered", primary):
            a, z_lo = option_rows(task_by_world["lo"], pair)
            _, z_hi = option_rows(task_by_world["hi"], pair)
            preds["swap_" + arm] = [
                readers.choose(reader.score(a, z_hi)),
                readers.choose(reader.score(a, z_lo)),
                2,
            ]
    return {k: "".join(map(str, v)) for k, v in preds.items()}


def grade_stream(bench: Any, stream: Mapping[str, Any], head: int) -> list[dict[str, Any]]:
    """Play both options in all three worlds of every test pair. Returns one row per pair."""
    rows = []
    for t in stream["tests"]:
        for k, (a, b) in enumerate(t["pairs"]):
            profits = {}
            for w in WORLD_NAMES:
                task = t["worlds"][w]
                ra, rb = play_fork(bench, task, a, head), play_fork(bench, task, b, head)
                profits[w] = [ra["profit"], rb["profit"]]
            rows.append(
                {
                    "stream": stream["stream"],
                    "stratum": t["stratum"],
                    "family": t["family"],
                    "k": k,
                    "options": [a, b],
                    "triples": [list(crop_numbers(t["worlds"]["lo"], a)), list(crop_numbers(t["worlds"]["lo"], b))],
                    "profits": profits,
                    "cash": [t["worlds"][w]["initial_money"] for w in WORLD_NAMES],
                }
            )
    return rows


def predict_stream(stream, fitted, best, primary) -> list[dict[str, Any]]:
    rows = []
    for t in stream["tests"]:
        pub = {w: public(t["worlds"][w]) for w in WORLD_NAMES}
        traces = {w: script_trace(pub[w]) for w in WORLD_NAMES}
        for k, pair in enumerate(t["pairs"]):
            rows.append(
                {
                    "stream": stream["stream"],
                    "stratum": t["stratum"],
                    "family": t["family"],
                    "k": k,
                    "options": list(pair),
                    "preds": read_pair(pub, pair, fitted, best, primary, traces),
                }
            )
    return rows


def reader_dict(r: readers.Reader) -> dict[str, Any]:
    return {
        "kind": r.kind,
        "lam": r.lam,
        "ordinary": r.ordinary,
        "mean_w": r.mean_w.tolist(),
        "mean_b": r.mean_b,
        "ctx_w": r.ctx_w.tolist(),
    }


def reader_from(d: Mapping[str, Any]) -> readers.Reader:
    return readers.Reader(d["kind"], d["lam"], np.array(d["mean_w"]), d["mean_b"], np.array(d["ctx_w"]), d["ordinary"])


__all__ = ["build", "farm"]
