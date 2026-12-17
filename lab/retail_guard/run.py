"""Hydra entry: pinned public ServeLearnBench Retail L2, scripted actor, four arms. CPU only.

``mode=check``    parse coverage of the serving instructions, the real tool loop on a serving prefix with no reward,
                  and a one-window serving rehearsal of the conservative arm (counts only).
``mode=measure``  the frozen 16 cells through the unmodified upstream Runner (all windows, serving then held-out tests).
``mode=verify``   recompute the compact report from its rows.

No API key, server, GPU, W&B or network is used. See PROTOCOL.md.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import hydra

from lab.retail_signal.bridge import dump, fingerprint, hist_from_trace
from lab.retail_signal.run import check, read, revision, write

from . import analysis
from .actor import DECISIONS, GuardActor, observe
from .bridge import GuardMethod
from .reader import ARMS, LEARNERS

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "ignored/bench/serve"
PIN = "57aa919b5ae71d60c38a7ed559262447406f1e8b"
SCENARIO = "retail_l2"
COUNTS = (810, 765)
MODEL = "retail-guard-actor-v1"
FIELDS = ["arm", "seed", "id", "window", "category", "reward", "supported", "changed", "op", "chosen"]


def source_digest():
    paths = [
        *sorted(Path(__file__).parent.glob("*.py")),
        Path(__file__).with_name("PROTOCOL.md"),
        ROOT / "configs/retail_guard.yaml",
        *sorted((ROOT / "lab/retail_signal").glob("*.py")),
        ROOT / "lab/introspection/serve.py",
    ]
    return fingerprint({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def upstream():
    import servelearnbench

    check(revision(UP) == PIN and Path(servelearnbench.__file__).resolve().parent == UP / "servelearnbench", "incorrect upstream")


def cells(seeds):
    return [("docs", 0)] + [(a, s) for a in LEARNERS for s in seeds]


# ------------------------------------------------------------------------------------------------- check
def exercise(prefix: int, rehearse: bool = False):
    """Real tool loop on a serving prefix without any reward; instruction-only parse coverage of the serving stream."""
    from servelearnbench import protocol
    from servelearnbench.agent import new_env, run_turns, tool_specs
    from servelearnbench.engine.types import FINISH_ACTION_NAME, Action
    from servelearnbench.scenarios import get_bundle

    from lab.retail_signal.parse import parse_request

    b = get_bundle(SCENARIO, fresh=True)
    serving = list(b["serving"])
    protocol.stamp_serving(serving)
    ops = {}
    for t in serving:
        r = parse_request(t.instruction)
        ops[r.op if r else "unparsed"] = ops.get(r.op if r else "unparsed", 0) + 1
    out = {"serving_instructions": len(serving), "parse_ops": dict(sorted(ops.items()))}
    meta = b["meta"]
    errs = invalid = steps = 0
    kinds = {}
    for arm in ("docs", "local_optimistic", "local_conservative", "typed_conservative"):
        m = GuardMethod(arm, 0)
        for t in serving[:prefix]:
            env = new_env(b)
            env.reset(t)
            messages = [{"role": "system", "content": meta["system_prompt"] + "\n\n" + m.context(None, None, None)}, {"role": "user", "content": t.instruction}]
            specs = tool_specs(env.tools_info, meta["domain"])
            trace = run_turns(GuardActor(), messages, specs, lambda n, a, env=env: env.step(Action(name=n, kwargs=a)).observation, lambda a, env=env: env.step(Action(name=FINISH_ACTION_NAME, kwargs=a)))  # no compute_reward
            steps += len(trace)
            invalid += sum(s["kind"] not in ("tool", "finish") for s in trace)
            errs += sum(str(s.get("obs", "")).startswith("Error") for s in trace)
            check(trace[-1]["kind"] == "finish" and sum(s["kind"] == "finish" for s in trace) == 1, "bad finish")
            today_s, hist = hist_from_trace(trace)
            p, chosen = observe(t.instruction, today_s, hist)
            if p.status == "ready":
                check(chosen == p.case.d0, "an untrained arm must follow the documented decision")
                kinds[f"{p.case.op}:{chosen}"] = kinds.get(f"{p.case.op}:{chosen}", 0) + 1
            else:
                kinds[p.status] = kinds.get(p.status, 0) + 1
    out.update(prefix=prefix, arms=4, trace_steps=steps, invalid_steps=invalid, tool_error_observations=errs, decisions=dict(sorted(kinds.items())))
    check(invalid == 0, "invalid steps in scripted episodes")
    if rehearse:
        out["rehearsal"] = rehearsal()
    return out


def rehearsal():
    """The real Runner and the conservative learner on window 0's SERVING blocks only (held-out tests emptied, so no test
    task runs). Only counts are returned; the output file, which holds serving scores, is deleted unread."""
    import shutil

    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner

    tmp = ROOT / "ignored/retail-guard/rehearsal"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    m = GuardMethod("local_conservative", 0, archive=tmp / "views.jsonl")
    r = Runner(SCENARIO, m, ModelConfig(model=MODEL), str(tmp / "ep.jsonl"), model=GuardActor(), workers=1, windows=[0], log=lambda _: None)
    r.bundle["test_set"] = lambda w: []
    t0 = time.monotonic()
    r.run()
    arch = tmp / "views.jsonl"
    out = {"serving_seen": m.seen, "untrained": m.untrained, "blocks": len(m.blocks), "state_bytes": len(m.state), "archive_lines": len(arch.read_text().splitlines()) if arch.exists() else 0, "seconds": round(time.monotonic() - t0, 1)}
    shutil.rmtree(tmp)
    return out


def process(r: dict, arm: str, seed: int):
    """One episode record -> (phase, compact row, test view or None, steps, tool errors). Run only after the cell is frozen."""
    check(r["reward"] in (0, 1), "non-binary reward")
    tr = [s for s in r["trace"] if s.get("kind") in ("tool", "finish")]
    check(len(tr) == len(r["trace"]) and sum(s["kind"] == "finish" for s in tr) == 1 and tr[-1]["kind"] == "finish", "invalid step or finish")
    errs = sum(str(s.get("obs", "")).startswith("Error") for s in tr)
    today_s, hist = hist_from_trace(r["trace"])
    p, chosen = observe(r["instruction"], today_s, hist)
    sup = int(p.status == "ready" and chosen is not None)
    if sup:  # G3: the action rebuilt from the public record is a decision the actor issued; docs follow d0
        check(chosen in DECISIONS.get(r["instruction"], ()), "rebuilt action differs from the actor's decision")
        if arm == "docs":
            check(chosen == p.case.d0, "docs must follow the documented decision")
    chg = int(bool(sup) and chosen != p.case.d0)
    if r["phase"] == "serving":
        return "serving", {"reward": int(r["reward"]), "supported": sup, "changed": chg}, None, len(tr), errs
    check(r["phase"] == "test", "phase")
    row = {"arm": arm, "seed": seed, "id": hashlib.sha256(r["task_id"].encode()).hexdigest()[:16], "window": r["window"], "category": r["category"], "reward": int(r["reward"]), "supported": sup, "changed": chg, "op": p.case.op if sup else None, "chosen": chosen if sup else None, "documented": p.case.d0 if sup else None}
    view = None
    if sup:  # view and action only: no reward in the held-out archive
        from lab.retail_signal.bridge import view_of

        view = view_of(r["instruction"], hist, p)
        view.update(chosen=chosen, split="test")
    return "test", row, view, len(tr), errs


# ------------------------------------------------------------------------------------------------- measure
def cell(root: Path, arm: str, seed: int):
    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner

    upstream()
    contract = read(root / "manifest.json")
    check(revision(ROOT) == contract["git"] and source_digest() == contract["source"], "measurement mismatch")
    loc = root / f"{arm}_s{seed}"
    loc.mkdir()
    m = GuardMethod(arm, seed, archive=loc / "serving_views.jsonl")
    out = loc / "episodes.jsonl"
    t0 = time.monotonic()
    Runner(SCENARIO, m, ModelConfig(model=MODEL), str(out), model=GuardActor(), workers=1, log=lambda _: None).run()
    secs = time.monotonic() - t0
    # The run is over and its decisions are frozen. Only now read the outcome fields of the output file.
    test_rows, serving_rows, views = [], [], []
    steps = errs = 0
    with out.open() as f:
        cfg = json.loads(next(f))["config"]
        check(cfg["scenario"] == SCENARIO and cfg["block_size"] == 12 and cfg["arm"] == arm, "config mismatch")
        for line in f:
            r = json.loads(line)
            kind, row, view, nsteps, nerrs = process(r, arm, seed)
            steps += nsteps
            errs += nerrs
            if kind == "serving":
                serving_rows.append(row)
            else:
                test_rows.append(row)
                if view:
                    views.append(view)
    ns = len(serving_rows)
    check(len(test_rows) == COUNTS[1] and ns == (COUNTS[0] if m.learns else 0), "incomplete stream")
    with (loc / "test_views.jsonl").open("w") as f:
        f.write("".join(dump(v) + "\n" for v in views))
    write(loc / "rows.json", test_rows)
    write(loc / "serving.json", serving_rows)
    sv = [r for r in serving_rows if r["supported"]]
    write(loc / "summary.json", {"arm": arm, "seed": seed, "serving": ns, "test": len(test_rows), "seconds": round(secs, 1), "trace_steps": steps, "tool_error_observations": errs, "serving_supported": len(sv), "serving_changed": sum(r["changed"] for r in sv), "serving_reward_supported": sum(r["reward"] for r in sv), "serving_reward_all": sum(r["reward"] for r in serving_rows), "untrained_serving": m.untrained, "raw_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "final_state": fingerprint(m.state), "row_hash": fingerprint(test_rows)})
    print("complete", arm, seed, ns, len(test_rows), round(secs, 1), "s", flush=True)


def encode(rows):
    arms, ops, codes = list(ARMS), sorted({r["op"] for r in rows if r["op"]}), sorted({r["chosen"] for r in rows if r["chosen"]})
    cats = ["hidden", "fully_specified"]
    docs = {r["id"]: r["documented"] for r in rows if r["arm"] == "docs" and r["supported"]}
    enc = [[arms.index(r["arm"]), r["seed"], r["id"], r["window"], cats.index(r["category"]), r["reward"], r["supported"], r["changed"], ops.index(r["op"]) if r["op"] else -1, codes.index(r["chosen"]) if r["chosen"] else -1] for r in rows]
    return {"fields": FIELDS, "arms": arms, "categories": cats, "ops": ops, "actions": codes, "documented_action_by_task": {k: codes.index(v) for k, v in docs.items()}, "rows": enc}


def decode(obj):
    f = obj["fields"]
    out = []
    for x in obj["rows"]:
        d = dict(zip(f, x))
        d["arm"], d["category"] = obj["arms"][d["arm"]], obj["categories"][d["category"]]
        d["op"] = obj["ops"][d["op"]] if d["op"] >= 0 else None
        d["chosen"] = obj["actions"][d["chosen"]] if d["chosen"] >= 0 else None
        out.append(d)
    return out


def gates(rows, meta):
    """G2, G4, G5 over the whole run. G1 and G3 are enforced inside every cell."""
    g = {}
    g["G2_cells_complete"] = all(m["test"] == COUNTS[1] and m["serving"] == (COUNTS[0] if m["arm"] != "docs" else 0) for m in meta) and len(meta) == 1 + len(LEARNERS) * len({m["seed"] for m in meta if m["arm"] != "docs"})
    sup = {}
    same = True
    for r in rows:
        same &= sup.setdefault(r["id"], r["supported"]) == r["supported"]
    g["G4_supported_set_identical_across_arms"] = same
    docs = {r["id"]: r["reward"] for r in rows if r["arm"] == "docs"}
    unchanged = [r for r in rows if r["arm"] != "docs" and r["supported"] and not r["changed"]]
    bad = sum(r["reward"] != docs[r["id"]] for r in unchanged)
    g["G5_unchanged_equals_docs_reward"] = {"violations": bad, "of": len(unchanged), "pass": bad == 0}
    g["pass"] = bool(g["G2_cells_complete"] and same and bad == 0)
    return g


def collect(root: Path, seeds):
    rows, meta = [], []
    for arm, seed in cells(seeds):
        loc = root / f"{arm}_s{seed}"
        s = read(loc / "summary.json")
        r = read(loc / "rows.json")
        check(fingerprint(r) == s["row_hash"], "rows changed")
        rows += r
        meta.append({k: v for k, v in s.items()})
    res = analysis.summarize(rows)
    res["gates"] = gates(rows, meta)
    res["cell_totals"] = {"seconds": round(sum(m["seconds"] for m in meta), 1), "trace_steps": sum(m["trace_steps"] for m in meta), "tool_error_observations": sum(m["tool_error_observations"] for m in meta), "episodes": sum(m["test"] + m["serving"] for m in meta)}
    rep = root / "report"
    rep.mkdir()
    write(rep / "manifest.json", read(root / "manifest.json"))
    write(rep / "cells.json", meta)
    write(rep / "result.json", res)
    (rep / "rows.json").write_text(json.dumps(encode(rows), separators=(",", ":")) + "\n")
    print("collected", len(rows), "test outcomes; gates pass:", res["gates"]["pass"], "; verdicts:", res["verdicts"], flush=True)


def verify(rep: Path):
    man = read(rep / "manifest.json")
    check(man["source"] == source_digest(), "source drift")
    rows = decode(json.loads((rep / "rows.json").read_text()))
    meta = read(rep / "cells.json")
    check(len(meta) == 1 + len(LEARNERS) * len(man["seeds"]), "missing cells")
    again = analysis.summarize(rows)
    old = read(rep / "result.json")
    for k in ("arms", "contrasts", "wrong_rate_fully_specified", "room", "verdicts", "hidden_gain_retained"):
        check(json.loads(dump(again[k])) == old[k], f"score drift in {k}")
    check(gates(rows, meta) == old["gates"], "gate drift")
    check(sum(p.stat().st_size for p in rep.iterdir()) < 3_000_000, "report over 3 MB")
    print("verified", len(rows), "test outcomes")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="retail_guard")
def main(cfg):
    root = Path(cfg.root).resolve()
    check(cfg.mode in ("check", "measure", "verify") and cfg.workers == 1 and cfg.block == 12 and cfg.wandb.mode == "disabled" and cfg.scenario == SCENARIO, "unexpected config")
    check(cfg.kappa_optimistic == 0.8 and cfg.kappa_conservative == -0.8 and list(cfg.seeds) == [0, 1, 2, 3, 4], "frozen dials changed")
    seeds = list(cfg.seeds)
    if cfg.mode == "verify":
        return verify(root)
    upstream()
    if cfg.mode == "check":
        print(json.dumps(exercise(int(cfg.prefix), bool(cfg.rehearse)), indent=1, sort_keys=True))
        return
    sha = revision(ROOT)
    root.mkdir(parents=True, exist_ok=False)
    write(root / "manifest.json", {"source": source_digest(), "git": sha, "upstream": PIN, "seeds": seeds, "block": 12, "python": sys.version, "versions": {k: version(k) for k in ["numpy", "pydantic", "openai", "hydra-core"]}})
    for arm, seed in cells(seeds):  # one fresh interpreter per cell, strictly sequential on one CPU
        subprocess.run([sys.executable, "-m", "lab.retail_guard.run", "--cell", str(root), arm, str(seed)], check=True)
    collect(root, seeds)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cell"]:
        cell(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        main()
