"""Pinned simulator study; run offline with PYTHONPATH as in PROTOCOL.md. No API key, server or GPU."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import hydra

from .bridge import ARMS, Method, PublicController, documents, dump, fingerprint, public_steps, validate_trace

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "ignored/bench/serve"
PIN = "57aa919b5ae71d60c38a7ed559262447406f1e8b"
COUNTS = {1: (336, 178), 2: (500, 387), 3: (600, 551)}


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, sort_keys=True, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)


def revision(folder):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()

    check(not git("status", "--porcelain"), f"dirty checkout {folder}")
    return git("rev-parse", "HEAD")


def source_digest():
    paths = [
        *Path(__file__).parent.glob("*.py"),
        Path(__file__).with_name("PROTOCOL.md"),
        ROOT / "configs/score_memory.yaml",
        ROOT / "lab/introspection/serve.py",
        ROOT / "lab/introspection/types.py",
    ]
    return fingerprint({str(p.relative_to(ROOT)): p.read_text() for p in paths})


def upstream():
    import servelearnbench

    check(
        revision(UP) == PIN and Path(servelearnbench.__file__).resolve().parent == UP / "servelearnbench",
        "incorrect upstream",
    )


def exercise(tier):
    """Synthetic non-benchmark cases. Test the native loop and real read_docs tool against public docs only."""
    from servelearnbench.agent import run_turns, tool_specs
    from servelearnbench.protocol import episode_record
    from servelearnbench.scenarios import get_bundle

    from .reference import codes, documented

    b = get_bundle(f"banking_l{tier}", fresh=True)
    tools = b["tools"]
    specs = tool_specs([t.get_info() for t in tools], "banking")
    tool = next(t for t in tools if t.name() == "read_docs")
    for arm in ARMS:
        m = Method(arm)
        actor = PublicController()
        snap = m.state
        reports = []
        for i, kind in enumerate(["TXN", "TRF", "LIM"] + (["LIM", "TRF"] if tier > 1 else [])):
            cid = f"{kind}-{900000 + i}"
            text = f"Current timestamp: {i + 1}\n\nReview {cid}."
            messages = [
                {"role": "system", "content": b["meta"]["system_prompt"] + "\n" + m.context(None, None, None)},
                {"role": "user", "content": text},
            ]
            case = {"case_id": cid, "account_id": "ACC-990000", "status": "pending"}
            if i == 3:
                case["legs"] = [{"leg": 1, "requested": 12000}, {"leg": 2, "requested": 100}]
            elif i == 4:
                case["lines"] = [{"line": 1, "amount": 100, "payee_id": "PAY-001", "payee_added_days_ago": 77}]
            elif kind == "LIM":
                case["requested_limit"] = 12000
            elif kind == "TRF":
                case.update(amount=5, payee_id="PAY-001")
            else:
                case.update(amount=900, merchant_id="MER-005")

            def execute(name, args, case=case):
                if name == "read_docs":
                    return tool.invoke({}, **args)
                if name.startswith("get_"):
                    return dump(
                        {
                            "get_case_details": case,
                            "get_account_details": {"standing": "good", "verification": "verified", "today_total": 0},
                            "get_merchant_details": {"category": "electronics", "region": "fixture"},
                            "get_payee_details": {"jurisdiction": "fixture", "added_days_ago": 77},
                        }[name]
                    )
                return "recorded"

            trace = run_turns(actor, messages, specs, execute, lambda _: None)
            decoded, action = validate_trace(trace)
            p, w = documents(trace)
            check(len(codes(w)) >= 3, "unread workflow")
            target = ["escalate:over_limit", "approve", "deny:cap_exceeded", None, None][i]
            check(action == target and decoded.cid == cid and m.state == snap, "bad smoke")
            if action is not None:
                check(documented(decoded.entries[0][1], p, w) == target, "public policy mismatch")
            r = SimpleNamespace(
                instruction=text, reward=int(i != 0), timestamp=i + 1, record=episode_record(text, trace, int(i != 0))
            )
            check(validate_trace(public_steps(r)) == (decoded, action), "public record replay")
            reports.append(r)
        if m.learns:
            m.update(reports)
            check(m.seen == len(reports) and m.blocks[0]["before"] == fingerprint(snap), "bad update")
            check(m.context(None, None, None) == m.context(1, "test", 72), "privileged conditioning")
            replica = Method(arm)
            replica.update(reports)
            check(replica.state == m.state, "nondeterministic state")
    print("synthetic smoke passed", tier, flush=True)


def cell(root, tier, arm):
    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner
    from servelearnbench.scoring import setting_scores

    upstream()
    contract = read(root / "manifest.json")
    check(revision(ROOT) == contract["git"] and source_digest() == contract["source"], "measurement mismatch")
    loc = root / f"l{tier}_{arm}"
    loc.mkdir()
    m = Method(arm)
    out = loc / "episodes.jsonl"
    start = time.monotonic()
    runner = Runner(
        f"banking_l{tier}",
        m,
        ModelConfig(model="cpu-program-v1"),
        str(out),
        model=PublicController(),
        workers=1,
        log=lambda _: None,
    )
    runner.run()
    elapsed = time.monotonic() - start
    # The learner is finished. Only now read the evaluation fields. No post-processing of actions.
    served = 0
    calls = 0
    seen = set()
    rows = []
    serving = []
    forms = {}
    state = fingerprint(Method(arm).state)
    snapshots = {b["end"]: b["after"] for b in m.blocks}
    with out.open() as f:
        config = json.loads(next(f))
        check(config["config"]["scenario"] == f"banking_l{tier}", "scenario mismatch")
        for line in f:
            r = json.loads(line)
            check(r["task_id"] not in seen, "duplicate attempt")
            seen.add(r["task_id"])
            case, _act = validate_trace(r["trace"])
            kind = case.entries[0][1].kind
            calls += len(r["trace"]) - 1
            check(r["reward"] in (0, 1) and r["snapshot"] == state, "bad score or state changed before update")
            if r["phase"] == "serving":
                served += 1
                check(r["timestamp"] == served and m.learns, "timestamp mismatch")
                forms[case.form] = forms.get(case.form, 0) + 1
                if served in snapshots:
                    state = snapshots[served]
                serving.append({"timestamp": served, "reward": int(r["reward"]), "form": case.form, "kind": kind})
            else:
                check(r["phase"] == "test" and (not m.learns or r["timestamp"] == served), "phase mismatch")
                rows.append(
                    {
                        "tier": tier,
                        "arm": arm,
                        "id": fingerprint(r["task_id"]),
                        "window": r["window"],
                        "reward": int(r["reward"]),
                        "category": r["category"],
                        "form": case.form,
                        "kind": kind,
                    }
                )
    n, t = COUNTS[tier]
    check(
        served == m.seen == (n if m.learns else 0) and len(rows) == t and state == fingerprint(m.state),
        "incomplete stream",
    )
    report = setting_scores([{**r, "phase": "test"} for r in rows])
    check(report["n_test"] == t, "scorer mismatch")
    write(loc / "end_state.json", json.loads(m.state))
    compact = {
        "tier": tier,
        "arm": arm,
        "serving": served,
        "form_counts": forms,
        "test": len(rows),
        "seconds": elapsed,
        "calls": calls,
        "blocks": m.blocks,
        "scores": report,
        "raw_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "final_state": state,
        "serving_hash": fingerprint(serving),
        "row_hash": fingerprint(rows),
    }
    write(loc / "rows.json", rows)
    write(loc / "serving.json", serving)
    write(loc / "summary.json", compact)
    print("complete", tier, arm, served, len(rows), round(elapsed, 1), "seconds", flush=True)


def collect(root):
    from .analysis import summarize

    all_rows = []
    metadata = []
    for tier in COUNTS:
        for arm in ARMS:
            loc = root / f"l{tier}_{arm}"
            m = read(loc / "summary.json")
            rows = read(loc / "rows.json")
            check(
                fingerprint(rows) == m["row_hash"] and fingerprint(read(loc / "serving.json")) == m["serving_hash"],
                "rows changed",
            )
            check(fingerprint(dump(read(loc / "end_state.json"))) == m["final_state"], "state mismatch")
            for c in ("hidden", "fully_specified"):
                y = [r["reward"] for r in rows if r["category"] == c]
                check(abs(100 * sum(y) / len(y) - m["scores"][c]) < 1e-10, "different official reward")
            all_rows.extend(rows)
            metadata.append(m)
    summary = summarize(all_rows)
    compact = root / "report"
    compact.mkdir()
    write(compact / "manifest.json", read(root / "manifest.json"))
    write(compact / "cells.json", metadata)
    write(compact / "result.json", summary)
    (compact / "rows.jsonl").write_text("".join(dump(r) + "\n" for r in all_rows))
    print("matched", len(all_rows), "test outcomes")


def verify(root):
    from .analysis import summarize

    manifest = read(root / "manifest.json")
    check(manifest["source"] == source_digest(), "wrong source")
    rows = list(map(json.loads, (root / "rows.jsonl").read_text().splitlines()))
    meta = read(root / "cells.json")
    check(len(meta) == 15, "missing cells")
    for c in meta:
        q = [r for r in rows if r["arm"] == c["arm"] and r["tier"] == c["tier"]]
        check(fingerprint(q) == c["row_hash"], "changed rows")
    check(json.loads(dump(summarize(rows))) == read(root / "result.json"), "score drift")
    print("verified", len(rows), "test outcomes")


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="score_memory")
def main(cfg):
    root = Path(cfg.root).resolve()
    check(
        cfg.mode in ("check", "measure", "verify")
        and cfg.seed == 0
        and cfg.workers == 1
        and cfg.block == 12
        and cfg.wandb.mode == "disabled",
        "unexpected config",
    )
    if cfg.mode == "verify":
        return verify(root)
    upstream()
    for tier in COUNTS:
        exercise(tier)
    if cfg.mode == "check":
        return
    sha = revision(ROOT)
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "manifest.json",
        {
            "source": source_digest(),
            "git": sha,
            "upstream": PIN,
            "block": 12,
            "seed": 0,
            "worker_per_stream": 1,
            "python": sys.version,
            "versions": {k: version(k) for k in ["numpy", "pydantic", "openai", "hydra-core"]},
        },
    )

    def launch(pair):
        tier, arm = pair
        subprocess.run([sys.executable, "-m", "lab.score_memory.run", "--cell", str(root), str(tier), arm], check=True)

    # No results passed among cells. A fresh interpreter per stream, up to three CPUs at once.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(launch, [(t, a) for t in COUNTS for a in ARMS]))
    collect(root)
    verify(root / "report")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cell"]:
        cell(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        main()
