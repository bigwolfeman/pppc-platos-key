"""Full replay of the committed paired-route scores. NumPy and the standard library only; no model, no states.

This part reads the ARCHIVED per-family score margins, gate decisions and true SQLite plan costs. It recomputes the
published counts, checks them against the committed ``result.json`` files and derives fixes, losses and the
forced-opposite-branch arm. It does not touch activations: see ``demo.py`` part 2 for true-state intervention.

Conventions (same as ``lab/near_scope/score.py``): cost array ``(family, meaning, plan)``; meaning 0 positive, 1
inverted; plan 0 scan (North), 1 index (East); a margin > 0 chooses index. Bootstrap intervals are NOT replayed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import INVERTED, STYLES

RESULTS = "lab/experiments/results"
ADDRESSING = "2026-12-17-activation-addressing"
NEARBY = "2026-12-16-nearby-semantic-changes"
REGRET_TOL = 1e-12
#: Committed files the kit reads, relative to the directory holding ``lab/``. Used by ``export_kit``.
REQUIRED_RESULTS = (
    f"{RESULTS}/{ADDRESSING}/compiled.npz",
    f"{RESULTS}/{ADDRESSING}/scores.npz",
    f"{RESULTS}/{ADDRESSING}/routes.npz",
    f"{RESULTS}/{ADDRESSING}/result.json",
    f"{RESULTS}/{NEARBY}/cost.npz",
    f"{RESULTS}/{NEARBY}/gate.npz",
    f"{RESULTS}/{NEARBY}/scores.npz",
    f"{RESULTS}/{NEARBY}/result.json",
    f"{RESULTS}/{NEARBY}/tasks.json",
)


def default_root() -> Path:
    """Directory holding ``lab/``: two levels above this package (a checkout or an extracted export)."""
    return Path(__file__).resolve().parents[2]


def load_npz(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_committed(root=None) -> dict:
    """Committed arrays and JSON for both studies. Raises if a file is missing."""
    base = Path(root or default_root()) / RESULTS
    a, b = base / ADDRESSING, base / NEARBY
    return {
        "scores": load_npz(a / "scores.npz"),
        "routes": load_npz(a / "routes.npz"),
        "result": json.loads((a / "result.json").read_text()),
        "cost": load_npz(b / "cost.npz")["observations"],
        "gate": load_npz(b / "gate.npz"),
        "nearby_scores": load_npz(b / "scores.npz"),
        "nearby_result": json.loads((b / "result.json").read_text()),
        "tasks": json.loads((b / "tasks.json").read_text()),
        "compiled": a / "compiled.npz",
    }


def plan_costs(cost) -> np.ndarray:
    """(family, meaning, plan) tick counts: the first two columns of the committed observations."""
    c = np.asarray(cost)[:, :, :2].astype(np.float64)
    if c.ndim != 3 or c.shape[1:] != (2, 2) or not np.all(c > 0):
        raise ValueError("costs must be positive with shape (n, 2, 2)")
    return c


def eligibility(c) -> dict:
    best_plan = c.argmin(2)
    tied = (c[:, :, 0] == c[:, :, 1]).any(1)
    reversal = ~tied & (best_plan[:, 0] != best_plan[:, 1])
    stable = ~tied & (best_plan[:, 0] == best_plan[:, 1])
    return {"tied": tied, "reversal": reversal, "stable": stable}


def optimal_mask(c, margins) -> np.ndarray:
    """(family, style) boolean: the plan chosen by margin > 0 has the lowest true cost for that style's meaning."""
    meaning = np.array(INVERTED, dtype=int)
    plan = (np.asarray(margins) > 0).astype(int)
    chosen = c[np.arange(len(c))[:, None], meaning[None, :], plan]
    return chosen == c.min(2)[:, meaning]


def regret(c, margins) -> np.ndarray:
    meaning = np.array(INVERTED, dtype=int)
    plan = (np.asarray(margins) > 0).astype(int)
    chosen = c[np.arange(len(c))[:, None], meaning[None, :], plan]
    best = c.min(2)[:, meaning]
    return (chosen - best) / best


def forced_margins(scores, routes) -> dict[str, np.ndarray]:
    """Margins if every family were read with a forced branch.

    ``always`` is the positive branch everywhere. The negative branch equals ``switch`` where the gate fired and
    ``inverted`` (the opposite of the gate's choice) where it did not; the original run asserted this parity.
    """
    return {
        "positive": scores["always"],
        "negative": np.where(routes["switch"], scores["switch"], scores["inverted"]),
    }


def summarize(cost, scores, routes=None, accepted=None) -> dict:
    """Per-arm optimal counts, mean excess, reversal counts, eligibility, and gate accuracy when routes are given."""
    c = plan_costs(cost)
    el = eligibility(c)
    out = {
        "n": len(c),
        "eligible": {
            "strict_reversal": int(el["reversal"].sum()),
            "stable": int(el["stable"].sum()),
            "tied": int(el["tied"].sum()),
        },
        "arms": {},
    }
    for arm, m in scores.items():
        opt, reg = optimal_mask(c, m), regret(c, m)
        plan = (np.asarray(m) > 0).astype(int)
        rev = {}
        for j, st in enumerate(STYLES):
            if INVERTED[j]:
                moved = plan[:, j] != plan[:, 0]
                rev[st] = {
                    "reversal_n": int(el["reversal"].sum()),
                    "both_correct": int((opt[:, 0] & opt[:, j] & el["reversal"]).sum()),
                    "stable_n": int(el["stable"].sum()),
                    "false_switch": int((moved & el["stable"]).sum()),
                }
        out["arms"][arm] = {
            "optimal": {st: int(opt[:, j].sum()) for j, st in enumerate(STYLES)},
            "regret": {st: float(reg[:, j].mean()) for j, st in enumerate(STYLES)},
            "reversals": rev,
        }
    if routes is not None:
        out["gate_correct"] = {
            k: [int(v) for v in (routes[k] == routes["labels"]).sum(0)] for k in ("switch", "random")
        }
    if accepted is not None:
        out["accepted"] = {st: int(accepted[:, j].sum()) for j, st in enumerate(STYLES)}
    return out


def fixes_and_losses(cost, scores, routes) -> dict:
    """Per style: families where the switch beats / loses to always-positive, and the forced-negative arm."""
    c = plan_costs(cost)
    sw, al = optimal_mask(c, scores["switch"]), optimal_mask(c, scores["always"])
    neg = optimal_mask(c, forced_margins(scores, routes)["negative"])
    return {
        st: {
            "switch_fixes": int((sw[:, j] & ~al[:, j]).sum()),
            "switch_losses": int((al[:, j] & ~sw[:, j]).sum()),
            "switch_optimal": int(sw[:, j].sum()),
            "always_optimal": int(al[:, j].sum()),
            "forced_negative_optimal": int(neg[:, j].sum()),
        }
        for j, st in enumerate(STYLES)
    }


def check_against_committed(summary, committed: dict, arms=None) -> list[str]:
    """Compare a summary with a committed result.json block. Returns an empty list when everything agrees."""
    problems = []
    if summary["eligible"] != committed["eligible"]:
        problems.append(f"eligible {summary['eligible']} != {committed['eligible']}")
    names = arms if arms is not None else list(committed["arms"])
    for arm in names:
        mine, theirs = summary["arms"][arm], committed["arms"][arm]
        if mine["optimal"] != theirs["optimal"]:
            problems.append(f"{arm}: optimal counts differ")
        for st, v in theirs["regret"].items():
            if abs(mine["regret"][st] - v) > REGRET_TOL:
                problems.append(f"{arm}: regret differs for {st}")
        rev = theirs.get("reversals")
        if rev is not None and mine["reversals"] != rev:
            problems.append(f"{arm}: reversal counts differ")
    if "gate_correct" in committed and summary.get("gate_correct") != committed["gate_correct"]:
        problems.append("gate_correct differs")
    return problems


def replay_addressing(data: dict) -> tuple[dict, list[str]]:
    """Replay the gate-and-values study from its committed scores, routes and costs."""
    s = summarize(data["cost"], data["scores"], data["routes"])
    return s, check_against_committed(s, data["result"])


def replay_nearby(data: dict) -> tuple[dict, list[str]]:
    """Replay the sibling study (nearest-reader, gated and typed arms) from its committed scores and costs."""
    gate = data["gate"]
    s = summarize(data["cost"], data["nearby_scores"], accepted=gate["accepted"])
    committed = data["nearby_result"]
    problems = check_against_committed(
        {**s, "eligible": s["eligible"]}, {"arms": committed["by_arm"], "eligible": committed["eligible"]}
    )
    if s["accepted"] != committed["accepted"]["counts"]:
        problems.append("accepted counts differ")
    for arm, per in committed["switch"].items():
        for st, v in per.items():
            if s["arms"][arm]["reversals"][st] != v:
                problems.append(f"{arm}: reversal counts differ for {st}")
    return s, problems


RULES = (
    (
        "gate success",
        "near",
        "strict reversal; gate fires; switch optimal; always-positive not optimal",
    ),
    ("regression", "benign", "gate fires wrongly; always-positive optimal; switch not optimal"),
    ("miss repaired by forcing", "far", "strict reversal; gate silent; forced negative optimal; switch not optimal"),
    ("forcing hurts", "far", "strict reversal; gate silent; forced negative not optimal; switch optimal"),
    ("false switch", "near", "stable family; gate fires; always-positive optimal; switch not optimal"),
)


def select_examples(cost, scores, routes) -> list[dict]:
    """Fixed rule: for each predicate in ``RULES`` take the lowest family index not already chosen."""
    c = plan_costs(cost)
    el = eligibility(c)
    sw, al = optimal_mask(c, scores["switch"]), optimal_mask(c, scores["always"])
    neg = optimal_mask(c, forced_margins(scores, routes)["negative"])
    fire = routes["switch"]
    j = {st: i for i, st in enumerate(STYLES)}
    rev, stable = el["reversal"], el["stable"]
    masks = [
        rev & fire[:, j["near"]] & sw[:, j["near"]] & ~al[:, j["near"]],
        fire[:, j["benign"]] & al[:, j["benign"]] & ~sw[:, j["benign"]],
        rev & ~fire[:, j["far"]] & neg[:, j["far"]] & ~sw[:, j["far"]],
        rev & ~fire[:, j["far"]] & ~neg[:, j["far"]] & sw[:, j["far"]],
        stable & fire[:, j["near"]] & al[:, j["near"]] & ~sw[:, j["near"]],
    ]
    chosen = []
    for (name, style, text), mask in zip(RULES, masks, strict=True):
        family = next(int(i) for i in np.flatnonzero(mask) if int(i) not in {e["family"] for e in chosen})
        chosen.append({"name": name, "style": style, "rule": text, "family": family})
    return chosen
