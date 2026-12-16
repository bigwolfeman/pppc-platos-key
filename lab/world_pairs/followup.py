"""Follow-up arms: does outcome supervision add to a scripted estimate, or does a cash feature carry the effect?

Experiment: [Supervision versus context features](../experiments/planned/2026-12-16-supervision-versus-context-features.md).
Same worlds, forks, executor and stream builder as [the first study](PROTOCOL.md), fresh seed namespace.

Pseudocode (per stream, primary size P):
    best_expert = expert head with most correct practice forks (lo and hi of the matched rows), ties to the lower index
    e(option, world) = prior + adjust of that head (log of its final-cash estimate), from public numbers
    matched_corrected      : centered ridge on matched rows with target  log(final) - e(option, world); score = e + fit
    independent_corrected  : the same on independent-world rows
    matched_centered       : the first study's reader (no script)
    shuffled_centered      : matched_centered with every slot's four outcomes taken from another slot (random permutation)
    random_context         : matched_centered with z replaced by a fixed N(0, 1) number per world id (hash of task id)
    predict test worlds from public numbers; seal; grade as in the first study
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from lab.farm_challenge import expert

from . import readers, stats, study

EXPERTS = tuple(f"expert{h}" for h in expert.HEADS)
OFFSET = 13
SMOKE_OFFSET = 20
FOLLOW_ARMS = (
    "matched_centered",
    "matched_corrected",
    "independent_corrected",
    "shuffled_centered",
    "random_context",
)


def arm(name: str, size: int) -> str:
    return f"{name}_P{size}"


def random_z(task_id: str) -> float:
    """A fixed standard-normal number per world id, independent of every public number and outcome."""
    h = int.from_bytes(hashlib.sha256(("ctx|" + task_id).encode()).digest()[:8], "big")
    return float(np.random.default_rng(h).normal())


def best_expert(stream: Mapping[str, Any], outcomes: Sequence[Mapping[str, Any]], size: int) -> str:
    by = {(r["slot"], r["world"], r["pos"]): r for r in outcomes}
    right = dict.fromkeys(EXPERTS, 0)
    for p in stream["practice"][:size]:
        for wname in ("lo", "hi"):
            win = study.winner(by[(p["slot"], wname, 0)]["profit"], by[(p["slot"], wname, 1)]["profit"])
            if win is None:
                continue
            for name, pick in study.script_choices(p["worlds"][wname], p["pair"]).items():
                if name in right:
                    right[name] += int(pick == win)
    return max(EXPERTS, key=lambda n: (right[n], -EXPERTS.index(n)))


def expert_scores(task: Mapping[str, Any], options: Sequence[str], head: str, trace=None) -> np.ndarray:
    return readers.script_scores(trace or study.script_trace(task), options)[head]


def arrays(stream, outcomes, size: int, sampling: str, head: str, perm=None, zfun=None):
    """Practice rows as in ``study.fit_stream`` plus the expert score of every row. ``perm`` takes targets from
    another slot; ``zfun`` replaces the cash context."""
    hi_name = "hi" if sampling == "matched" else "hi_independent"
    by = {(r["slot"], r["world"], r["pos"]): r for r in outcomes}
    a_rows, z_rows, y_rows, e_rows, groups, folds, pairs = [], [], [], [], [], [], []
    for p in stream["practice"][:size]:
        i = p["slot"]
        src = i if perm is None else int(perm[i])
        for wname in ("lo", hi_name):
            task = p["worlds"][wname]
            crops = p["pair"] if wname != "hi_independent" else p["pair_independent"]
            a, z = study.option_rows(task, crops)
            if zfun is not None:
                z = np.full(2, zfun(task["task_id"]))
            e = expert_scores(task, crops, head)
            first = len(a_rows)
            for pos in (0, 1):
                a_rows.append(a[pos])
                z_rows.append(z[pos])
                y_rows.append(study._y(by[(src, wname, pos)]))
                e_rows.append(e[pos])
                groups.append(i * 2 + pos)
                folds.append(i)
            pairs.append((first, first + 1, i))
    return tuple(np.array(x) for x in (a_rows, z_rows, y_rows, e_rows, groups, folds)) + (pairs,)


def fit_followup(stream, outcomes, size: int, rng_seed: int) -> dict[str, Any]:
    head = best_expert(stream, outcomes, size)
    out: dict[str, Any] = {"head": head}
    perm = np.random.default_rng(np.random.SeedSequence([rng_seed, 99, stream["stream"]])).permutation(size)

    def fit(sampling, perm=None, zfun=None, residual=False):
        a, z, y, e, g, f, pairs = arrays(stream, outcomes, size, sampling, head, perm, zfun)
        return readers.fit("centered", a, z, y - e if residual else y, g, f, pairs)

    readers_ = {
        arm("matched_centered", size): fit("matched"),
        arm("matched_corrected", size): fit("matched", residual=True),
        arm("independent_corrected", size): fit("independent", residual=True),
        arm("shuffled_centered", size): fit("matched", perm=perm),
        arm("random_context", size): fit("matched", zfun=random_z),
    }
    out["readers"] = {k: study.reader_dict(v) for k, v in readers_.items()}
    return out


def predict_stream(stream, fit: Mapping[str, Any], size: int) -> list[dict[str, Any]]:
    head = fit["head"]
    rd = {k: study.reader_from(v) for k, v in fit["readers"].items()}
    rows = []
    for t in stream["tests"]:
        pub = {w: study.public(t["worlds"][w]) for w in study.WORLD_NAMES}
        traces = {w: study.script_trace(pub[w]) for w in study.WORLD_NAMES}
        for k, pair in enumerate(t["pairs"]):
            preds: dict[str, list[int]] = {}
            scripts = {w: study.script_choices(pub[w], pair, traces[w]) for w in study.WORLD_NAMES}
            for name in readers.SCRIPT_NAMES:
                preds[name] = [scripts[w][name] for w in study.WORLD_NAMES]
            preds[arm("script_best_expert", size)] = [scripts[w][head] for w in study.WORLD_NAMES]
            for name, reader in rd.items():
                bits = []
                for w in study.WORLD_NAMES:
                    a, z = study.option_rows(pub[w], pair)
                    if name.startswith("random_context"):
                        z = np.full(2, random_z(pub[w]["task_id"]))
                    s = reader.score(a, z)
                    if "corrected" in name:
                        s = s + expert_scores(pub[w], pair, head, traces[w])
                    bits.append(readers.choose(s))
                preds[name] = bits
            rows.append(
                {
                    "stream": stream["stream"],
                    "stratum": t["stratum"],
                    "family": t["family"],
                    "k": k,
                    "options": list(pair),
                    "preds": {a: "".join(map(str, v)) for a, v in preds.items()},
                }
            )
    return rows


def summarize(rows, arms, counts, size: int, n: int, draws: int) -> dict[str, Any]:
    c = {name: arm(name, size) for name in FOLLOW_ARMS}
    best = arm("script_best_expert", size)
    pairs = {
        "main_corrected_vs_best_expert": (c["matched_corrected"], best),
        "matched_centered_vs_shuffled": (c["matched_centered"], c["shuffled_centered"]),
        "matched_centered_vs_random_context": (c["matched_centered"], c["random_context"]),
        "matched_vs_independent_corrected": (c["matched_corrected"], c["independent_corrected"]),
        "corrected_vs_uncorrected_learned": (c["matched_corrected"], c["matched_centered"]),
        "independent_corrected_vs_best_expert": (c["independent_corrected"], best),
        "matched_centered_vs_best_expert": (c["matched_centered"], best),
    }
    out: dict[str, Any] = {"streams": n, "primary_size": size, "arms": arms, "strata": {}}
    for stratum, per in counts.items():
        tab = {a: {k: float(per[a][:, i].sum()) for i, k in enumerate(stats.COUNTS)} for a in arms}
        contrasts = {
            label: {
                "arms": [a, b],
                "both_correct_on_reversals": stats.bootstrap_diff(
                    per[a], per[b], "both_correct_reversals", "reversals", draws
                ),
            }
            for label, (a, b) in pairs.items()
        }
        out["strata"][stratum] = {"counts": tab, "contrasts": contrasts}
    sub = [r for r in rows if r["stratum"] == "synthetic"]
    out["tally_main_synthetic"] = stats.pairwise_tally(sub, c["matched_corrected"], best)
    out["primary"] = out["strata"]["synthetic"]["contrasts"]["main_corrected_vs_best_expert"][
        "both_correct_on_reversals"
    ]
    return out
