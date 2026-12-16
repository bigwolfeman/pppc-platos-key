"""Simulated public SQLite jobs, fixed query templates and executed plan costs.

pseudocode
    job = (family, n, q, p, r, layout, seed)             # public description only, no costs
    rows(job)  -> n deterministic rows (a, b, v)         # a: 0/1 marker by layout, b: permutation, v: payload
    run(job, plan):
        plan 0 "scan":  fixed template, NOT INDEXED
        plan 1 "index": CREATE INDEX (family index) then INDEXED BY ix; build is charged
        count SQLite VM instructions with a progress handler (one tick per STEP instructions)
        verify every answer against an independent pure-Python answer
    cost(job, plan) -> ticks (deterministic), cpu_ns (min of repeats, advisory only)

No arbitrary SQL: every statement is one of the fixed templates below, with integer parameters
bound by the driver after strict validation (`validate`). No file, network or external database is used.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import time

QMAX_NEW = 6  # new families are drawn with q in 3..QMAX_NEW: the region where the plans actually compete
STEP = 10  # one tick per 10 SQLite VM instructions (the older study used 100)
REFERENCE = "sum_eq"
R_FAMILIES = ("cover2_sum", "order_limit")  # families that use the second fraction r
NEW_FAMILIES = ("exists_limit", "count_range", "cover2_sum", "order_limit")
FAMILIES = (REFERENCE, *NEW_FAMILIES)
LAYOUTS = ("random", "head", "tail")
PLANS = ("scan", "index")
RANGES = {"n": (300, 3200), "q": (3, 14), "p": (2, 97), "r": (5, 95)}
FIELDS = ("family", "n", "q", "p", "r", "layout", "seed")

TEMPLATES = {
    "sum_eq": ("SELECT sum(v) FROM events {ix} WHERE a=1", "CREATE INDEX ix ON events(a)", False),
    "exists_limit": ("SELECT EXISTS(SELECT 1 FROM events {ix} WHERE a=1)", "CREATE INDEX ix ON events(a)", False),
    "count_range": ("SELECT count(*) FROM events {ix} WHERE b<?", "CREATE INDEX ix ON events(b)", True),
    "cover2_sum": (
        "SELECT sum(v) FROM events {ix} WHERE a=1 AND b<?",
        "CREATE INDEX ix ON events(a,b,v)",
        True,
    ),
    "order_limit": (
        "SELECT v FROM events {ix} WHERE a=1 ORDER BY b LIMIT ?",
        "CREATE INDEX ix ON events(a,b)",
        True,
    ),
}


class JobError(ValueError):
    """A job description or a verification failed. Never swallowed."""


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def key(job) -> tuple:
    return tuple(job[f] for f in FIELDS if f != "seed")


def job_id(job) -> str:
    return digest({f: job[f] for f in FIELDS})[:16]


def validate(job) -> dict:
    """Strict schema check. Returns a clean copy; raises JobError on anything unexpected."""
    if not isinstance(job, dict) or set(job) != set(FIELDS):
        raise JobError("job fields must be exactly " + ",".join(FIELDS))
    for f in ("n", "q", "p", "r", "seed"):
        if type(job[f]) is not int:
            raise JobError(f"{f} must be an int")
    if job["family"] not in FAMILIES:
        raise JobError("unknown family")
    if job["layout"] not in LAYOUTS:
        raise JobError("unknown layout")
    for f, (lo, hi) in RANGES.items():
        if f == "r":
            continue
        if not lo <= job[f] <= hi:
            raise JobError(f"{f} out of range")
    if job["family"] in R_FAMILIES:
        if not RANGES["r"][0] <= job["r"] <= RANGES["r"][1]:
            raise JobError("r out of range")
    elif job["r"] != 0:
        raise JobError("r must be 0 for this family")
    if job["family"] != "exists_limit" and job["layout"] != "random":
        raise JobError("layout must be random for this family")
    if not 0 <= job["seed"] < 2**31:
        raise JobError("seed out of range")
    return dict(job)


def rows(job):
    n, p, seed = job["n"], job["p"], job["seed"]
    m = n * p // 100
    if job["layout"] == "head":
        hit = set(range(m))
    elif job["layout"] == "tail":
        hit = set(range(n - m, n))
    else:
        hit = set(random.Random(seed).sample(range(n), m))
    shift = seed % n
    return [(int(i in hit), (i * 7919 + shift) % n, 1 + (i * 71) % 103) for i in range(n)]


def param(job) -> int:
    """Bound integer parameter of the template (0 when the template has none)."""
    n, p, r = job["n"], job["p"], job["r"]
    m = n * p // 100
    return {"count_range": m, "cover2_sum": n * r // 100, "order_limit": max(1, m * r // 100)}.get(job["family"], 0)


def expected(job):
    """Independent pure-Python answer."""
    data = rows(job)
    f = job["family"]
    t = param(job)
    if f == "sum_eq":
        vals = [v for a, _, v in data if a == 1]
        return sum(vals) if vals else None
    if f == "exists_limit":
        return int(any(a == 1 for a, _, _ in data))
    if f == "count_range":
        return sum(1 for _, b, _ in data if b < t)
    if f == "cover2_sum":
        vals = [v for a, b, v in data if a == 1 and b < t]
        return sum(vals) if vals else None  # SQLite sum() of no rows is NULL, not 0
    return [v for _, b, v in sorted((x for x in data if x[0] == 1), key=lambda x: x[1])[:t]]


def run(job, plan, *, step=STEP):
    """Execute one plan once. Returns (ticks, build_ticks, answer, cpu_ns)."""
    template, index_sql, bound = TEMPLATES[job["family"]]
    index = plan == 1
    sql = template.format(ix="INDEXED BY ix" if index else "NOT INDEXED")
    args = (param(job),) if bound else ()
    data = rows(job)
    db = sqlite3.connect(":memory:")
    ticks = 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    try:
        db.execute("PRAGMA automatic_index=OFF")
        db.execute("CREATE TABLE events(a INTEGER,b INTEGER,v INTEGER)")
        db.executemany("INSERT INTO events VALUES (?,?,?)", data)
        db.commit()
        cpu0 = time.process_time_ns()
        db.set_progress_handler(progress, step)
        if index:
            db.execute(index_sql)
        built = ticks
        out = None
        for _ in range(job["q"]):
            out = db.execute(sql, args).fetchall()
        db.set_progress_handler(None, 0)
        cpu = time.process_time_ns() - cpu0
        plan_rows = " | ".join(r[3] for r in db.execute("EXPLAIN QUERY PLAN " + sql, args).fetchall())
        if index and "ix" not in plan_rows or not index and "SCAN events" not in plan_rows:
            raise JobError("unexpected plan: " + plan_rows)
        answer = out[0][0] if job["family"] != "order_limit" else [r[0] for r in out]
        return ticks, built, answer, cpu
    finally:
        db.close()


def measure(job, plan, *, reps=1):
    """Verified cost of one plan. Every answer is checked against `expected`; ticks must repeat exactly."""
    want = expected(job)
    first = None
    cpu = []
    for _ in range(reps):
        ticks, built, answer, c = run(job, plan)
        if answer != want:
            raise JobError("incorrect answer from SQLite")
        if first is None:
            first = (ticks, built)
        elif first != (ticks, built):
            raise JobError("tick drift")
        cpu.append(c)
    if first[0] <= 0:
        raise JobError("zero ticks")
    return {"ticks": first[0], "build": first[1], "cpu_ns": min(cpu), "answer": digest(want)}


def both(job, *, reps=1):
    return [measure(job, 0, reps=reps), measure(job, 1, reps=reps)]


def draw_jobs(rng, count_per_family, forbidden, families=FAMILIES):
    """Stratified fresh jobs; every (family,n,q,p,r,layout) is globally unique via `forbidden` (mutated)."""
    jobs = []
    for fam in families:
        got = 0
        while got < count_per_family:
            n, p = int(rng.integers(300, 3201)), int(rng.integers(2, 98))
            q = int(rng.integers(3, 15 if fam == REFERENCE else QMAX_NEW + 1))
            r = int(rng.integers(5, 96)) if fam in R_FAMILIES else 0
            layout = LAYOUTS[int(rng.integers(0, 3))] if fam == "exists_limit" else "random"
            job = {"family": fam, "n": n, "q": q, "p": p, "r": r, "layout": layout, "seed": int(rng.integers(0, 2**31))}
            if key(job) in forbidden:
                continue
            forbidden.add(key(job))
            jobs.append(job)
            got += 1
    order = rng.permutation(len(jobs))
    return [jobs[i] for i in order]
