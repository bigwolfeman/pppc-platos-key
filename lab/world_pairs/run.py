"""Hydra stages: calibrate | prepare -> practice -> read -> grade. Hydra and W&B are waived: `wandb.mode` stays disabled.

Experiment: [World-paired decision learning](../experiments/refuted/2026-12-16-world-paired-learning.md).
Protocol: [PROTOCOL.md](PROTOCOL.md). One process per stage; each stage checks the previous receipt.

Pseudocode:
    calibrate : outcome-free draw of calibration families (own seed namespace); for each named design candidate
                play low/high forks with the official executor; choose by the rule in PROTOCOL.md; write design.json
    prepare   : build all streams from design.json (no executor); digest must equal the one committed in split.json
    practice  : play practice forks, fit every reader on nested practice prefixes, save weights (no test data exists here)
    read      : every reader and script predicts every test world from the public view; digest seals the predictions
    grade     : play test forks, check the seal, write rows, counts and bootstrap intervals
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json

from . import followup, readers, stats, study, worlds

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
STAGES = ("calibrate", "prepare", "practice", "read", "grade")
ORDER = STAGES[1:]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sizes_for(cfg: Any) -> dict[str, Any]:
    c = OmegaConf.to_container(cfg, resolve=True)
    return c["smoke"] | {k: c[k] for k in ("bootstrap_draws", "calibration_families")} if cfg.mode == "smoke" else c


# ----------------------------------------------------------------------------------------------- calibrate
def calibrate(cfg: Any, out: Path) -> dict[str, Any]:
    """Pick the design from outcome-bearing calibration forks on seeds no later stage uses."""
    _, fb = worlds.planner()
    bench = fb.FarmBenchmark([0])
    n = int(cfg.calibration_families)
    table = []
    taken = set(worlds.official_triples())
    fams = []
    for j in range(n):
        rng = worlds.rng_for("calibration", j)
        crops = worlds.draw_catalog(rng, 2 * worlds.SHAPES["small"] + 2, taken)
        fams.append((worlds.synthetic_task("small", crops, f"c{j}", int(rng.integers(2**31))), rng))
    for ci, cand in enumerate(OmegaConf.to_container(cfg.candidates, resolve=True)):
        per = {"lo": cand["lo"], "hi": cand["hi"], "hip": round(cand["hi"] * 1.25, 6)}
        design = {"per_plot": per}
        head = int(cand["head"])
        counts = {"verified": 0, "reversals": 0, "pairs": 0}
        scripts = dict.fromkeys(readers.SCRIPT_NAMES, 0)
        for task, rng in fams:
            w = study._three(task, design)
            if len(worlds.eligible(w["lo"])) < 2:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([worlds.NAMESPACE, ci, int(task["task_id"][1:])]))
            for pair in worlds.draw_pairs(w["lo"], rng, int(cfg.pairs_per_family)):
                counts["pairs"] += 1
                res = {k: [study.play_fork(bench, w[k], c, head)["profit"] for c in pair] for k in ("lo", "hi")}
                wl, wh = (stats.win(res[k]) for k in ("lo", "hi"))
                if wl is None or wh is None:
                    continue
                counts["verified"] += 1
                if wl == wh:
                    continue
                counts["reversals"] += 1
                ch = {k: study.script_choices(w[k], pair) for k in ("lo", "hi")}
                for name in scripts:
                    scripts[name] += int(ch["lo"][name] == wl and ch["hi"][name] == wh)
        rate = counts["reversals"] / max(counts["verified"], 1)
        best = max(scripts.values()) / max(counts["reversals"], 1)
        table.append(
            {
                "name": cand["name"],
                "per_plot": per,
                "head": head,
                **counts,
                "reversal_rate": rate,
                "best_script": max(scripts, key=lambda s: scripts[s]),
                "best_script_both_correct": best,
                "scripts": scripts,
            }
        )
    eligible = [i for i, t in enumerate(table) if t["reversal_rate"] >= float(cfg.min_reversal_rate)]
    if eligible:
        pick = min(eligible, key=lambda i: (abs(table[i]["best_script_both_correct"] - 0.5), i))
    else:
        pick = max(range(len(table)), key=lambda i: (table[i]["reversal_rate"], -i))
    chosen = table[pick]
    design = {
        "name": chosen["name"],
        "per_plot": chosen["per_plot"],
        "head": chosen["head"],
        "rule": "reversal rate >= min; then best scripted both-correct closest to 0.5; else max reversal rate",
        "eligible": eligible,
        "table": table,
    }
    write_json(Path(cfg.design_file) if Path(cfg.design_file).is_absolute() else ROOT / cfg.design_file, design)
    return {"chosen": chosen["name"], "eligible": eligible, "design": digest(design)}


# --------------------------------------------------------------------------------------------- other stages
def load_design(cfg: Any) -> dict[str, Any]:
    path = ROOT / cfg.design_file
    require(path.is_file(), "missing design.json: run the calibrate stage first")
    return read_json(path)


def prepare(cfg: Any, out: Path, c: dict[str, Any]) -> dict[str, Any]:
    design = load_design(cfg)
    follow = cfg.experiment == "followup"
    streams = study.build(
        c,
        design,
        smoke=cfg.mode == "smoke",
        offset=(followup.SMOKE_OFFSET if cfg.mode == "smoke" else followup.OFFSET) if follow else 0,
    )
    for s in streams:
        practice = {
            worlds.triple(x) for p in s["practice"] for w in p["worlds"].values() for x in w["crop_catalog"].values()
        }
        tests = {
            worlds.triple(x)
            for t in s["tests"]
            if t["stratum"] != "official"
            for x in t["worlds"]["lo"]["crop_catalog"].values()
        }
        official_tests = {
            worlds.triple(x)
            for t in s["tests"]
            if t["stratum"] == "official"
            for x in t["worlds"]["lo"]["crop_catalog"].values()
        }
        require(not practice & tests, "a test action triple appeared in practice")
        require(not practice & worlds.official_triples(), "practice reuses an official triple")
        require(not practice & official_tests, "an official-catalog test triple appeared in practice")
    write_json(out / "streams.json", streams)
    split = {"design": digest(design), "streams": digest(streams)}
    sealed = read_json(HERE / "split.json")
    key = f"followup_{cfg.mode}" if follow else cfg.mode
    if cfg.seal:
        sealed[key] = split
        write_json(HERE / "split.json", sealed)
    else:
        require(sealed.get(key) == split, f"streams differ from the sealed split for {key}: {split}")
    return {"streams": len(streams), "digest": split}


def practice(cfg: Any, out: Path, c: dict[str, Any]) -> dict[str, Any]:
    design = load_design(cfg)
    streams = read_json(out.parent / "prepare/streams.json")
    _, fb = worlds.planner()
    bench = fb.FarmBenchmark([0])
    fits, plays = {}, 0
    for s in streams:
        outcomes = study.run_practice(bench, s, design["head"])
        plays += len(outcomes)
        require(len(outcomes) == 6 * len(s["practice"]), "practice forks")
        if cfg.experiment == "followup":
            fits[str(s["stream"])] = followup.fit_followup(s, outcomes, int(c["primary_size"]), worlds.NAMESPACE)
            write_json(out / f"practice_{s['stream']}.json", outcomes)
            continue
        fitted = study.fit_all(s, outcomes, c["practice_sizes"])
        best = {int(n): study.best_script(s, outcomes, int(n)) for n in c["practice_sizes"]}
        fits[str(s["stream"])] = {
            "readers": {k: study.reader_dict(v) for k, v in fitted.items()},
            "best_script": best,
        }
        write_json(out / f"practice_{s['stream']}.json", outcomes)
    write_json(out / "readers.json", fits)
    return {"plays": plays, "readers": digest(fits)}


def read(cfg: Any, out: Path, c: dict[str, Any]) -> dict[str, Any]:
    streams = read_json(out.parent / "prepare/streams.json")
    fits = read_json(out.parent / "practice/readers.json")
    preds = []
    for s in streams:
        f = fits[str(s["stream"])]
        if cfg.experiment == "followup":
            preds += followup.predict_stream(s, f, int(c["primary_size"]))
            continue
        fitted = {k: study.reader_from(v) for k, v in f["readers"].items()}
        best = {int(k): v for k, v in f["best_script"].items()}
        preds += study.predict_stream(s, fitted, best, int(c["primary_size"]))
    write_json(out / "predictions.json", preds)
    return {"pairs": len(preds), "seal": digest(preds)}


def grade(cfg: Any, out: Path, c: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    design = load_design(cfg)
    streams = read_json(out.parent / "prepare/streams.json")
    preds = read_json(out.parent / "read/predictions.json")
    require(digest(preds) == prior["read"]["seal"], "predictions changed after the seal")
    _, fb = worlds.planner()
    bench = fb.FarmBenchmark([0])
    rows = []
    for s in streams:
        rows += study.grade_stream(bench, s, design["head"])
    require(len(rows) == len(preds), "pair count")
    key = {(p["stream"], p["family"], p["k"]): p for p in preds}
    for r in rows:
        p = key[(r["stream"], r["family"], r["k"])]
        require(p["options"] == r["options"], "pair mismatch")
        r["preds"] = p["preds"]
    arms = sorted(a for a in rows[0]["preds"] if not a.startswith("swap_"))
    n = len(streams)
    counts = stats.per_stream(rows, arms, n)
    primary = int(c["primary_size"])
    if cfg.experiment == "followup":
        result = followup.summarize(rows, arms, counts, primary, n, int(c["bootstrap_draws"]))
    else:
        result = summarize(c, rows, arms, counts, primary, n)
    rows_path = out / "rows.jsonl.gz"
    with gzip.open(rows_path, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    write_json(out / "result.json", result)
    return {"pairs": len(rows), "primary": result["primary"], "result": digest(result)}


def summarize(c, rows, arms, counts, primary, n) -> dict[str, Any]:
    mc, ic = (study.arm_name(s, "centered", primary) for s in ("matched", "independent"))
    names = {
        "main": (mc, ic),
        "ordinary_fit_matched_vs_independent": (
            study.arm_name("matched", "ordinary", primary),
            study.arm_name("independent", "ordinary", primary),
        ),
        "centered_vs_ordinary_matched": (mc, study.arm_name("matched", "ordinary", primary)),
        "centered_vs_ordinary_independent": (ic, study.arm_name("independent", "ordinary", primary)),
        "matched_centered_vs_best_script": (mc, f"script_best_P{primary}"),
        "matched_centered_vs_expert_balanced": (mc, "expert0"),
        "matched_centered_vs_action_only": (mc, study.arm_name("matched", "action_only", primary)),
    }
    out: dict[str, Any] = {"streams": n, "primary_size": primary, "arms": arms, "strata": {}}
    for stratum, per in counts.items():
        tab = {}
        for a in arms:
            arr = per[a]
            tab[a] = {k: float(arr[:, i].sum()) for i, k in enumerate(stats.COUNTS)}
        entry = {"counts": tab, "contrasts": {}}
        for label, (a, b) in names.items():
            entry["contrasts"][label] = {
                "arms": [a, b],
                "both_correct_on_reversals": stats.bootstrap_diff(
                    per[a], per[b], "both_correct_reversals", "reversals", int(c["bootstrap_draws"])
                ),
            }
        entry["curve"] = {
            str(size): stats.bootstrap_diff(
                per[study.arm_name("matched", "centered", size)],
                per[study.arm_name("independent", "centered", size)],
                "both_correct_reversals",
                "reversals",
                int(c["bootstrap_draws"]),
            )
            for size in c["practice_sizes"]
        }
        out["strata"][stratum] = entry
    sub = [r for r in rows if r["stratum"] == "synthetic"]
    out["tally_main_synthetic"] = stats.pairwise_tally(sub, mc, ic)
    out["swap"] = {
        s: stats.swap_report([r for r in rows if r["stratum"] == s], mc) for s in ("synthetic", "official", "large")
    }
    out["primary"] = out["strata"]["synthetic"]["contrasts"]["main"]["both_correct_on_reversals"]
    return out


def run(cfg: Any) -> None:
    started = time.monotonic()
    stage, mode = cfg.stage, cfg.mode
    require(stage in STAGES and mode in ("smoke", "trial"), "invalid stage or mode")
    require(os.environ.get("OMP_NUM_THREADS") == "1" and cfg.wandb.mode == "disabled", "config")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if stage == "calibrate":
        require(mode == "trial", "calibration uses the trial config")
        require(not (ROOT / cfg.design_file).exists(), "design.json exists; calibration is a one-shot choice")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    require(not dirty or stage in ("calibrate",) or cfg.seal, "dirty code")
    base = Path(cfg.root).resolve() / mode
    out = base / stage
    out.mkdir(parents=True, exist_ok=False)
    c = sizes_for(cfg)
    prior, prev = {}, None
    if stage != "calibrate":
        for k in ORDER[: ORDER.index(stage)]:
            r = read_json(base / k / "receipt.json")
            require(r["passed"] and r["git"] == git and r["previous"] == prev, f"receipt chain at {k}")
            prior[k] = r["result"]
            prev = digest(r)
    if stage == "calibrate":
        result = calibrate(cfg, out)
    elif stage == "prepare":
        result = prepare(cfg, out, c)
    elif stage == "practice":
        result = practice(cfg, out, c)
    elif stage == "read":
        result = read(cfg, out, c)
    else:
        result = grade(cfg, out, c, prior)
    receipt = {
        "passed": True,
        "git": git,
        "previous": prev,
        "seconds": time.monotonic() - started,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "result": result,
        "files": {
            str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(out.rglob("*"))
            if f.is_file()
        },
    }
    write_json(out / "receipt.json", receipt)
    print(mode, stage, json.dumps(result)[:600], round(receipt["seconds"], 1), flush=True)


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="world_pairs")
def main(cfg: Any) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
