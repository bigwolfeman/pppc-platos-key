import collections
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
report = root / "report"
H = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
rows = {(r["tier"], r["arm"], r["id"]): r for r in map(json.loads, (report / "rows.jsonl").read_text().splitlines())}
assert len(rows) == 5580
cells = json.loads((report / "cells.json").read_text())
outputs = {}
for m in cells:
    t, a = m["tier"], m["arm"]
    loc = root / f"l{t}_{a}"
    p = loc / "episodes.jsonl"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == m["raw_sha256"]
    previous = None
    seen = 0
    singles = 0
    blocks = iter(m["blocks"])
    block = next(blocks, None)
    calls = 0
    test = 0
    for r in map(json.loads, p.read_text().splitlines()):
        if "config" in r:
            continue
        if previous is None:
            previous = r["snapshot"]
        assert previous == r["snapshot"]
        trace = r["trace"]
        assert all(s["kind"] == "tool" for s in trace[:-1]) and trace[-1]["kind"] == "finish"
        calls += len(trace) - 1
        action = trace[-2]
        assert (
            action["name"] in ("approve_case", "escalate_case", "deny_case", "execute_leg", "decide_batch")
            and action["obs"]
            and not action["obs"].lower().startswith("error")
        )
        assert all(s["name"].startswith(("get_", "read_docs")) for s in trace[:-2])
        case = json.loads(next(s["obs"] for s in trace if s["name"] == "get_case_details"))
        form = "legs" if "legs" in case else "lines" if "lines" in case else "single"
        if r["phase"] == "serving":
            seen += 1
            assert r["timestamp"] == seen
            if form == "single" and (a != "failures" or not r["reward"]):
                singles += 1
            if seen == block["end"]:
                assert block["before"] == previous and block["retained"] == singles
                previous = block["after"]
                block = next(blocks, None)
            continue
        test += 1
        hid = H(r["task_id"])
        k = (t, a, hid)
        q = rows.pop(k)
        assert (
            form == q["form"]
            and r["reward"] == q["reward"]
            and q["window"] == r["window"]
            and ("hidden" if r["slice"] == "adapt" else "fully_specified") == q["category"]
        )
        outputs[k] = (
            q["category"],
            form,
            r["reward"],
            H([action["name"], action["args"]]),
            H([[s["name"], s["obs"]] for s in trace[:-2]]),
        )
    assert (
        block is None
        and seen == m["serving"]
        and calls == m["calls"]
        and m["final_state"] == previous
        and test == m["test"]
    )
    print(
        t,
        a,
        "episodes/calls",
        test + seen,
        calls,
        "retained/active/end bytes",
        singles,
        m["blocks"][-1]["active"] if seen else 0,
        (m["blocks"][-1]["bytes"] if seen else 0),
    )
assert not rows
for t in (1, 2, 3):
    for a in ("nearest", "rules", "failures", "recent"):
        count = collections.Counter()
        for (u, b, h), (c, f, y, act, sig) in outputs.items():
            if (t, a) != (u, b):
                continue
            _, _, d, orig, other = outputs[t, "docs", h]
            assert sig == other
            if act == orig:
                assert d == y
                continue
            count[c, int(y - d)] += 1
        print(t, a, sorted(count.items()))
print("audit complete")
