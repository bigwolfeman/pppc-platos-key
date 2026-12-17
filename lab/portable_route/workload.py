"""Independent re-measurement of the public synthetic SQLite plan costs (standard library only).

The cost of a plan is the number of SQLite virtual-machine progress-handler callbacks (step 100) while running the
query ``q`` times, with index construction counted for the index plan. Counts depend on the SQLite library version;
the committed observations were made with ``EXPECTED_SQLITE``. Mirrors ``lab/query_voice/worlds.py`` ``costs``/``plan``
(reference only, not imported).
"""

from __future__ import annotations

import random
import sqlite3

EXPECTED_SQLITE = "3.45.1"
STEP = 100


def _plan(rows, q, index):
    db = sqlite3.connect(":memory:")
    ticks = 0

    def progress():
        nonlocal ticks
        ticks += 1
        return 0

    try:
        db.execute("PRAGMA automatic_index=OFF")
        db.execute("CREATE TABLE events(k INTEGER,v INTEGER)")
        db.executemany("INSERT INTO events VALUES (?,?)", rows)
        db.commit()
        sql = "SELECT sum(v) FROM events " + ("INDEXED BY ix" if index else "NOT INDEXED") + " WHERE k=1"
        db.set_progress_handler(progress, STEP)
        if index:
            db.execute("CREATE INDEX ix ON events(k)")
        built = ticks
        answers = [db.execute(sql).fetchone()[0] for _ in range(q)]
        db.set_progress_handler(None, 0)
        explain = db.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        if len(explain) != 1 or ("USING INDEX ix" if index else "SCAN events") not in explain[0][3]:
            raise RuntimeError(f"unexpected query plan: {explain}")
        if ticks <= built or (index and built <= 0):
            raise RuntimeError("zero tick counts")
        return ticks, built, answers
    finally:
        db.close()


def measure(n: int, q: int, p: int, seed: int) -> tuple[int, int]:
    """(scan ticks, index ticks) for a table of n rows where p percent (round down) match k=1."""
    m = n * p // 100
    rows = [(int(i < m), 1 + (i * 71) % 103) for i in range(n)]
    random.Random(seed).shuffle(rows)
    expected = sum(1 + (i * 71) % 103 for i in range(m))
    out = []
    for index in (False, True):
        ticks, _, answers = _plan(rows, q, index)
        if answers != [expected] * q:
            raise RuntimeError("incorrect SQLite answer")
        out.append(ticks)
    return out[0], out[1]
