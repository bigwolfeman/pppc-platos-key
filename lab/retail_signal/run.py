"""Hydra entry: pinned public ServeLearnBench Retail L1 with the scripted actor and a detachable reader. CPU only.

``mode=check``    synthetic fixture dry run, parse coverage of serving instruction text, and a protocol-integrity
                  trial of the real tool loop on a serving prefix (no reward is computed or read).
``mode=measure``  the frozen runs through the unmodified upstream Runner (all windows, serving then held-out tests).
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

from .actor import Actor, observe
from .analysis import summarize, verdict
from .bridge import Method, dump, fingerprint, hist_from_trace

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "ignored/bench/serve"
PIN = "57aa919b5ae71d60c38a7ed559262447406f1e8b"
SCENARIO = "retail_l1"
COUNTS = (720, 384)
LEARNERS = ("typed", "local", "shuffled")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    tmp = Path(p).with_suffix(".tmp")
    tmp.write_text(json.dumps(x, sort_keys=True, allow_nan=False, indent=1) + "\n")
    tmp.replace(p)


def revision(folder):
    def git(*a):
        return subprocess.check_output(["git", "-C", str(folder), *a], text=True).strip()

    check(not git("status", "--porcelain", "--untracked-files=no"), f"dirty checkout {folder}")
    return git("rev-parse", "HEAD")


def source_digest():
    paths = [*sorted(Path(__file__).parent.glob("*.py")), Path(__file__).with_name("PROTOCOL.md"), ROOT / "configs/retail_signal.yaml", ROOT / "lab/introspection/serve.py"]
    return fingerprint({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def upstream():
    import servelearnbench

    check(revision(UP) == PIN and Path(servelearnbench.__file__).resolve().parent == UP / "servelearnbench", "incorrect upstream")


def cells(seeds):
    return [("docs", 0)] + [(a, s) for a in LEARNERS for s in seeds]


# ------------------------------------------------------------------------------------------------- check
def exercise(prefix: int, rehearse: bool = False):
    """Real tool loop, serving prefix, no reward. Also instruction-only parse coverage of the whole serving stream."""
    from servelearnbench import protocol
    from servelearnbench.agent import new_env, run_turns, tool_specs
    from servelearnbench.scenarios import get_bundle

    from .parse import parse_request

    b = get_bundle(SCENARIO, fresh=True)
    serving = list(b["serving"])
    protocol.stamp_serving(serving)
    ops = {}
    unparsed = 0
    for t in serving:
        r = parse_request(t.instruction)
        unparsed += r is None
        ops[r.op if r else "unparsed"] = ops.get(r.op if r else "unparsed", 0) + 1
    out = {"serving_instructions": len(serving), "parse_ops": ops, "unparsed": unparsed}
    meta = b["meta"]
    errs = invalid = steps = 0
    kinds = {}
    for arm in ("docs", "local"):
        m = Method(arm, 0)
        for t in serving[:prefix]:
            env = new_env(b)
            env.reset(t)
            system = meta["system_prompt"] + "\n\n" + m.context(None, None, None)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": t.instruction}]
            specs = tool_specs(env.tools_info, meta["domain"])

            def execute(name, args, env=env):
                from servelearnbench.engine.types import Action

                return env.step(Action(name=name, kwargs=args)).observation

            def finish(args, env=env):
                from servelearnbench.engine.types import FINISH_ACTION_NAME, Action

                env.step(Action(name=FINISH_ACTION_NAME, kwargs=args))

            trace = run_turns(Actor(), messages, specs, execute, finish)  # no compute_reward: no outcome exists here
            steps += len(trace)
            invalid += sum(s["kind"] not in ("tool", "finish") for s in trace)
            errs += sum(str(s.get("obs", "")).startswith("Error") for s in trace)
            check(trace[-1]["kind"] == "finish" and sum(s["kind"] == "finish" for s in trace) == 1, "bad finish")
            today_s, hist = hist_from_trace(trace)
            p, chosen = observe(t.instruction, today_s, hist)
            if p.status == "ready":
                check(chosen == p.case.d0, "docs/untrained local must follow the documented decision")
                kinds[f"{p.case.op}:{chosen}"] = kinds.get(f"{p.case.op}:{chosen}", 0) + 1
            else:
                kinds[p.status] = kinds.get(p.status, 0) + 1
    out.update(prefix=prefix, trace_steps=steps, invalid_steps=invalid, tool_error_observations=errs, decisions=dict(sorted(kinds.items())))
    check(invalid == 0, "invalid steps in scripted episodes")
    if rehearse:
        out["rehearsal"] = rehearsal(b)
    return out


def rehearsal(b):
    """The real Runner and the learner on window 0's SERVING blocks only (the held-out tests are emptied, so no test
    task runs). Only counts are returned; the output file, which holds serving scores, is deleted unread."""
    import shutil

    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner

    tmp = ROOT / "ignored/retail-signal/rehearsal"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    m = Method("local", 0, archive=tmp / "views.jsonl")
    r = Runner(SCENARIO, m, ModelConfig(model="retail-signal-actor-v1"), str(tmp / "ep.jsonl"), model=Actor(), workers=1, windows=[0], log=lambda _: None)
    r.bundle["test_set"] = lambda w: []
    t0 = time.monotonic()
    r.run()
    out = {"serving_seen": m.seen, "untrained": m.untrained, "blocks": len(m.blocks), "state_bytes": len(m.state), "archive_lines": len((tmp / "views.jsonl").read_text().splitlines()), "seconds": round(time.monotonic() - t0, 1)}
    shutil.rmtree(tmp)
    return out


# ------------------------------------------------------------------------------------------------- measure
def cell(root: Path, arm: str, seed: int):
    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner

    upstream()
    contract = read(root / "manifest.json")
    check(revision(ROOT) == contract["git"] and source_digest() == contract["source"], "measurement mismatch")
    loc = root / f"{arm}_s{seed}"
    loc.mkdir()
    m = Method(arm, seed, archive=loc / "serving_views.jsonl")
    out = loc / "episodes.jsonl"
    t0 = time.monotonic()
    Runner(SCENARIO, m, ModelConfig(model="retail-signal-actor-v1"), str(out), model=Actor(), workers=1, log=lambda _: None).run()
    secs = time.monotonic() - t0
    # The run is over and its decisions are frozen. Only now read the outcome fields of the output file.
    test_rows, serving_rows, views = [], [], []
    with out.open() as f:
        cfg = json.loads(next(f))["config"]
        check(cfg["scenario"] == SCENARIO and cfg["block_size"] == 12 and cfg["arm"] == arm, "config mismatch")
        for line in f:
            r = json.loads(line)
            check(r["reward"] in (0, 1), "non-binary reward")
            today_s, hist = hist_from_trace(r["trace"])
            p, chosen = observe(r["instruction"], today_s, hist)
            sup = int(p.status == "ready" and chosen is not None)
            dev = int(bool(sup) and chosen != p.case.d0)
            if r["phase"] == "serving":
                serving_rows.append({"pos": len(serving_rows) + 1, "reward": int(r["reward"]), "category": r["category"], "supported": sup, "deviates": dev})
            else:
                check(r["phase"] == "test", "phase")
                test_rows.append({"arm": arm, "seed": seed, "id": hashlib.sha256(r["task_id"].encode()).hexdigest()[:16], "window": r["window"], "category": r["category"], "reward": int(r["reward"]), "supported": sup, "deviates": dev, "op": p.case.op if sup else None, "documented": p.case.d0 if sup else None, "chosen": chosen if sup else None})
                if sup:  # view and action only: no reward in the held-out archive
                    from .bridge import view_of

                    v = view_of(r["instruction"], hist, p)
                    v.update(chosen=chosen, split="test", window=None)
                    views.append(v)
    ns = len(serving_rows)
    check(len(test_rows) == COUNTS[1] and ns == (COUNTS[0] if m.learns else 0), "incomplete stream")
    with (loc / "test_views.jsonl").open("w") as f:
        f.write("".join(dump(v) + "\n" for v in views))
    write(loc / "rows.json", test_rows)
    write(loc / "serving.json", serving_rows)
    write(loc / "summary.json", {"arm": arm, "seed": seed, "serving": ns, "test": len(test_rows), "seconds": secs, "blocks": m.blocks, "untrained_serving": m.untrained, "preq": m.preq, "raw_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "final_state": fingerprint(m.state), "row_hash": fingerprint(test_rows)})
    print("complete", arm, seed, ns, len(test_rows), round(secs, 1), "s", flush=True)


def collect(root: Path, seeds):
    rows, preq, meta = [], {}, []
    for arm, seed in cells(seeds):
        loc = root / f"{arm}_s{seed}"
        s = read(loc / "summary.json")
        r = read(loc / "rows.json")
        check(fingerprint(r) == s["row_hash"], "rows changed")
        rows += r
        meta.append({k: v for k, v in s.items() if k not in ("preq", "blocks")})
        if s["preq"]:
            preq.setdefault(arm, {})[seed] = s["preq"]
    res = summarize(rows, preq)
    res["verdict"] = verdict(res)
    rep = root / "report"
    rep.mkdir()
    write(rep / "manifest.json", read(root / "manifest.json"))
    write(rep / "cells.json", meta)
    write(rep / "result.json", res)
    (rep / "rows.jsonl").write_text("".join(dump(x) + "\n" for x in rows))
    print("matched", len(rows), "test outcomes; main:", res["verdict"]["main"], flush=True)


def verify(rep: Path):
    man = read(rep / "manifest.json")
    check(man["source"] == source_digest(), "source drift")
    rows = [json.loads(x) for x in (rep / "rows.jsonl").read_text().splitlines()]
    meta = read(rep / "cells.json")
    check(len(meta) == 1 + len(LEARNERS) * len(man["seeds"]), "missing cells")
    again = summarize(rows)
    old = read(rep / "result.json")
    for k in ("arms", "contrasts", "coverage", "windows"):
        check(json.loads(dump(again[k])) == old[k], f"score drift in {k}")
    check(sum(p.stat().st_size for p in rep.iterdir()) < 3_000_000, "report over 3 MB")
    print("verified", len(rows), "test outcomes")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="retail_signal")
def main(cfg):
    root = Path(cfg.root).resolve()
    check(cfg.mode in ("check", "measure", "verify") and cfg.workers == 1 and cfg.block == 12 and cfg.wandb.mode == "disabled" and cfg.scenario == SCENARIO, "unexpected config")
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
        subprocess.run([sys.executable, "-m", "lab.retail_signal.run", "--cell", str(root), arm, str(seed)], check=True)
    collect(root, seeds)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cell"]:
        cell(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        main()
