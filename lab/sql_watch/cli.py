"""Tiny opt-in command line for the SQL plan watcher. Stdlib plus NumPy; no daemon, no network, no GPU.

    python -m lab.sql_watch.cli status
    python -m lab.sql_watch.cli demo --opt-in          # whole loop in a fresh scratch directory

pseudocode (each command is one short process; all state is files under the scratch root)
    status                       read state.json, print it (never writes)
    generate --opt-in            simulated public jobs from a seed -> jobs.jsonl (strict schema)
    compare  --opt-in            pick gate jobs + the k most uncertain fit jobs, run BOTH plans, sign receipts
    observe  --opt-in            verify receipts by replay, update the weight writer, print verified frozen regret
    promote  --opt-in            stage a snapshot, gate it on never-fitted receipts, switch only if it passes
    serve    --opt-in            decide fresh jobs from the active weight file only (no receipts, no lookup)
    rollback --opt-in            switch back to the previous snapshot (or to the frozen heuristic)

The root must be under the system temp directory or this repo's ignored/ directory. There is no flag that takes a
database, script or SQL text: jobs are validated dictionaries that select one of five fixed query templates.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import receipt as R
from .features import frozen
from .learn import decide, margin
from .policy import DEFAULTS, frozen_regret, select_targets
from .store import Store, StoreError, check_root
from .worlds import FAMILIES, JobError, draw_jobs, job_id, key, measure

DEFAULT_ROOT = Path(tempfile.gettempdir()) / "sql-watch-scratch"
BAD_SUFFIX = (".db", ".sqlite", ".sqlite3", ".sql", ".py", ".sh")


class CliError(SystemExit):
    pass


def _fail(msg):
    raise CliError(f"sql_watch: {msg}")


def _need_opt_in(a):
    if not a.opt_in:
        _fail(f"'{a.cmd}' changes local state or executes queries; pass --opt-in to confirm")


def _reject_paths(argv):
    for tok in argv:
        if tok.lower().endswith(BAD_SUFFIX) or tok.startswith(("--db", "--script", "--sql", "--file")):
            _fail(f"refusing external database/script argument: {tok!r}")


def _store(a, *, metric=None):
    try:
        return Store(a.root, metric=metric)
    except StoreError as e:
        _fail(str(e))


def _fresh_jobs(st, count, seed):
    forbidden = {key(j) for j in st.jobs()}
    return draw_jobs(np.random.default_rng([seed, len(forbidden)]), max(1, -(-count // len(FAMILIES))), forbidden)[
        :count
    ]


def cmd_status(a):
    st = _store(a)
    s = st.status()
    s["fit_ids"] = len(s["fit_ids"])
    s["jobs"] = len(st.jobs())
    s["serving"] = "active snapshot " + s["active"][:12] if s["active"] else "frozen heuristic 3Q(1-p) > 9"
    print(json.dumps(s, indent=1, sort_keys=True))


def cmd_generate(a):
    _need_opt_in(a)
    st = _store(a, metric=a.metric)
    jobs = _fresh_jobs(st, a.count, a.seed)
    st.add_jobs(jobs)
    print(f"generated {len(jobs)} simulated public jobs (families: {', '.join(sorted({j['family'] for j in jobs}))})")


def cmd_compare(a):
    _need_opt_in(a)
    st = _store(a)
    done = {
        json.loads(line)["body"]["job"]["seed"]
        for line in (st.root / "receipts.jsonl").read_text().splitlines()
        if line
    }
    todo = [j for j in st.jobs() if j["seed"] not in done][: a.window]
    if not todo:
        print("no uncompared jobs")
        return
    reader = st.reader()
    gate = [j for j in todo if R.role_of(j) == "gate"]
    fit = [j for j in todo if R.role_of(j) == "fit"]
    pick = select_targets(fit, reader, a.targets)
    chosen = gate + [fit[i] for i in pick]
    recs = st.compare(chosen, reps=a.reps)
    extra = 0
    for r in recs:
        c = r["body"]["costs"]
        extra += c[1 - decide(reader, r["body"]["job"])]["ticks"]
    print(
        f"compared {len(chosen)} of {len(todo)} jobs ({len(gate)} gate, {len(pick)} targeted); rival verification spent {extra:,} ticks"
    )


def cmd_observe(a):
    _need_opt_in(a)
    st = _store(a)
    res = st.observe()
    print(json.dumps(res, sort_keys=True))
    if res["accepted"]:
        lines = (
            (st.root / "receipts.jsonl").read_text().splitlines()[-res["accepted"] - sum(res["rejected"].values()) :]
        )
        shown = 0
        for line in lines:
            try:
                body = json.loads(line)["body"]
                c = body["costs"]
                reg = frozen_regret({"job": body["job"], "costs": c}, st.status()["metric"])
            except (KeyError, ValueError):
                continue
            if shown < 5:
                print(
                    f"  verified {job_id(body['job'])} {body['job']['family']:<12} {body['role']:<4} frozen regret {reg:,} ticks"
                )
                shown += 1


def cmd_promote(a):
    _need_opt_in(a)
    st = _store(a)
    try:
        st.stage()
    except StoreError as e:
        _fail(str(e))
    print(json.dumps(st.promote(a.min_gate), sort_keys=True))


def cmd_rollback(a):
    _need_opt_in(a)
    try:
        print(json.dumps(_store(a).rollback()))
    except StoreError as e:
        _fail(str(e))


def cmd_serve(a):
    _need_opt_in(a)
    st = _store(a)
    reader = st.reader()  # one small file; the receipts are never opened here
    jobs = _fresh_jobs(st, a.count, a.seed)
    src = "active snapshot" if reader else "frozen heuristic"
    changed = 0
    for j in jobs:
        d = decide(reader, j)
        changed += d != frozen(j)
        line = f"{job_id(j)} {j['family']:<12} n={j['n']:<4} q={j['q']:<2} p={j['p']:<2} -> {('scan', 'index')[d]}"
        if a.execute:
            ticks = measure(j, d)["ticks"]
            line += f" ({ticks:,} ticks executed once)"
        print(line, f"margin {margin(reader, j):+.2f}" if a.verbose else "")
    print(f"served {len(jobs)} fresh jobs from the {src}; {changed} differ from the frozen heuristic")


def cmd_demo(a):
    _need_opt_in(a)
    root = Path(tempfile.mkdtemp(prefix="sql-watch-demo-"))
    base = ["--root", str(root), "--opt-in"]
    steps = [
        ["generate", "--count", "100", "--seed", str(a.seed)],
        ["compare", "--window", "100", "--targets", "30"],
        ["observe"],
        ["promote", "--min-gate", "3"],
        ["status"],
        ["serve", "--count", "10", "--seed", str(a.seed + 1)],
    ]
    for s in steps:
        print("$ python -m lab.sql_watch.cli", *s)
        main([s[0], *base, *s[1:]] if s[0] != "status" else ["status", "--root", str(root)])
    print("\nscratch store:", root, "(delete when done)")


def parser():
    p = argparse.ArgumentParser(prog="python -m lab.sql_watch.cli", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *, opt=True):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--root", default=str(DEFAULT_ROOT), help="scratch directory (default: temp dir)")
        if opt:
            s.add_argument("--opt-in", action="store_true", help="required: confirms local execution and writes")
        return s

    add("status", cmd_status, opt=False)
    s = add("generate", cmd_generate)
    s.add_argument("--count", type=int, default=40)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--metric", choices=("ticks", "cpu_ns"), default=DEFAULTS["metric"])
    s = add("compare", cmd_compare)
    s.add_argument("--window", type=int, default=DEFAULTS["batch_size"], help="uncompared jobs considered")
    s.add_argument("--targets", type=int, default=DEFAULTS["targets_per_batch"], help="extra rival verifications")
    s.add_argument("--reps", type=int, default=1)
    add("observe", cmd_observe)
    s = add("promote", cmd_promote)
    s.add_argument("--min-gate", type=int, default=DEFAULTS["min_gate"])
    add("rollback", cmd_rollback)
    s = add("serve", cmd_serve)
    s.add_argument("--count", type=int, default=10)
    s.add_argument("--seed", type=int, default=2)
    s.add_argument("--execute", action="store_true", help="execute only the chosen plan once to show its ticks")
    s.add_argument("--verbose", action="store_true")
    s = add("demo", cmd_demo)
    s.add_argument("--seed", type=int, default=7)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    _reject_paths(argv)
    a = parser().parse_args(argv)
    try:
        check_root(a.root)
    except StoreError as e:
        _fail(str(e))
    try:
        a.fn(a)
    except (JobError, R.ReceiptError, StoreError) as e:
        _fail(str(e))


if __name__ == "__main__":
    main()
