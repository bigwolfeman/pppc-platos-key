"""Decision monitor regression tests. No network, repository changes or inference."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parents[2] / "lab/spikes/mistake-detector"
sys.path.insert(0, str(DIR))
from detector import Detector, Finding, Key
from patch_watch import after_patch, before_patch

K = Key("a", "qwen", "choose", "v1", "judge", "reuse", "short")
E = replace(K, mode="effect")


def test_disagreement_and_delayed_observation(tmp_path):
    path = tmp_path / "test.db"
    with Detector(path) as d:
        r, p = d.begin(K, "one", "snapshot", "north", alternative="east")
        assert p["verify_first"] and p["unresolved_disagreement"] and d.inspect(r)["state"] == "pending"
        d.observe(r, Finding("snapshot", "judge", "e", None))
        assert d.inspect(r)["state"] == "unverified" and not d.queue()
    with Detector(path) as d:
        for f in [Finding("different", "judge", "1", "north"), Finding("snapshot", "other", "2", "east")]:
            with pytest.raises(ValueError):
                d.observe(r, f)
        x = Finding("snapshot", "judge", "3", "east")
        assert d.observe(r, x)["pair"] == "rescue"
        d.observe(r, x)
        assert d.advice(K)["cases"] == 1 and d.queue()[0]["misses"] == [r]
        with pytest.raises(sqlite3.IntegrityError):
            d.begin(K, "one", "snapshot", "north", alternative="east")
        with pytest.raises(KeyError):
            d.observe("unknown receipt", x)
        assert d.observe(r, replace(x, actual="west", evidence="4"))["state"] == "conflict" and d.queue() == []


def test_recurrence_is_scoped_by_block_and_harms_cancel_intervention(tmp_path):
    with Detector(tmp_path / "d") as d:

        def pair(case, block, target):
            r, _ = d.begin(K, case, "anchor", "a", alternative="b", block=block)
            d.observe(r, Finding("anchor", "judge", case, target))
            return r

        pair("1", "w1", "b")
        pair("2", "w1", "b")
        assert d.advice(K)["next"] == "investigate"
        t = pair("3", "w2", "b")
        assert d.advice(K)["next"] == "rehearse" and d.advice(K)["remedy_status"] == "shadow_test"
        harm = pair("4", "w3", "a")
        assert d.advice(K)["remedy_status"] == "quarantine" and d.queue()[0]["preserve"] == [harm]
        assert d.advice(K, exclude="w2")["action_miss_blocks"] == 1
        for field in ("project", "actor", "revision", "checker", "remedy", "pattern", "task"):
            assert not d.advice(replace(K, **{field: "changed"}))["verify_first"]
        d.retract(t, "withdrawn")
        assert d.advice(K)["next"] == "investigate"
        with pytest.raises(ValueError):
            d.observe(t, Finding("anchor", "judge", "e", "b"))


def test_expectation_is_not_action_blame(tmp_path):
    with Detector(tmp_path / "d") as d:

        def event(case, prior, actual, baseline):
            r, _ = d.begin(E, case, "a", prior, goal="pass", alternative="x")
            return d.observe(r, Finding("a", "judge", "e", actual, baseline, "pass"))

        r = event("existing", "pass", "fail", "fail")
        assert r["forecast_miss"] and not r["action_miss"] and r["attribution"] == "preexisting"
        r = event("no control", "pass", "fail", None)
        assert r["attribution"] == "uncertain" and not r["action_miss"]
        r = event("expected harm", "fail", "fail", "pass")
        assert r["action_miss"] and not r["forecast_miss"]
        r = event("good surprise", "fail", "pass", "pass")
        assert r["forecast_miss"] and not r["action_miss"]
        with pytest.raises(ValueError):
            d.begin(E, "no goal", "bad", "fail", alternative="x")
        with pytest.raises(ValueError):
            d.begin(K, "bad features", "bad", "a", alternative="b", features={"a": 1})


def test_suite_requires_same_artifact_and_stable_check(tmp_path):
    with Detector(tmp_path / "d") as db:
        start = {"a": "pass", "b": "pass", "c": "fail", "d": "pass", "e": "unknown"}
        ids, _ = before_patch(db, E, "p", "h", start, {})
        end = {"a": "fail", "b": "pass", "c": "fail", "e": "pass"}
        rerun = {**end, "b": "fail"}
        with pytest.raises(ValueError):
            after_patch(db, E, ids, "oops", "report", start, end, rerun)
        with pytest.raises(ValueError):
            after_patch(db, E, {**ids, "a": ids["b"]}, "h", "report", start, end, rerun)
        r = after_patch(db, E, ids, "h", "report", start, end, rerun)
        assert r["a"]["attribution"] == "regression" and r["c"]["attribution"] == "preexisting"
        assert all(r[k]["state"] == "unverified" for k in "bde")
        assert db.queue()[0]["misses"] == [ids["a"]]


def test_real_pytest_regression_and_warning():
    rows = json.loads(subprocess.check_output([sys.executable, str(DIR / "demo.py")], text=True, timeout=60))
    assert rows[0]["next"]["next"] == "investigate" and rows[0]["next"]["action_miss_blocks"] == 1
    assert rows[1]["next"]["next"] == "rehearse" and not rows[1]["priority"]
    assert rows[2]["next"]["cue"]["feature"] == "equal_scores" and set(rows[2]["priority"]) == {"tie", "other_tie"}
    assert rows[2]["fast_check"] == {"checked": 2, "failures": 2}
    for r in rows:
        assert r["observed"] == {
            "tie": "regression",
            "other_tie": "regression",
            "negative": "goal_met",
            "distinct": "goal_met",
            "unrelated": "preexisting",
            "missing": "unverified",
        }
    assert rows[2]["next"]["rescues"] == 6 and not rows[2]["next"]["harms"]


def test_receipt_cli_across_processes(tmp_path):
    from dataclasses import asdict

    def event(op, data):
        cmd = [sys.executable, str(DIR / "monitor.py"), str(tmp_path / "journal.sqlite"), op]
        return json.loads(subprocess.check_output(cmd, input=json.dumps(data), text=True))

    opened = event(
        "begin",
        {"key": asdict(K), "decision": {"case": "1", "artifact": "input-a", "expected": "n", "alternative": "s"}},
    )
    assert opened["prior"]["verify_first"] and not event("queue", {})
    receipt = opened["receipt"]
    out = event("observe", {"receipt": receipt, "finding": asdict(Finding("input-a", K.checker, "e1", "s"))})
    assert out["action_miss"] and event("queue", {})[0]["next"] == "investigate"
    event("retract", {"receipt": receipt, "reason": "replaced checker"})
    assert not event("queue", {})


def test_replay_holds_back_second_half():
    stats = json.loads(subprocess.check_output([sys.executable, str(DIR / "replay.py")], text=True, timeout=45))
    assert stats["prior"]["blocks"] == 32 and stats["prior"]["remedy_status"] == "quarantine"
    assert stats["disagree"] == {"n": 50, "wrong": 40, "rescues": 40, "harms": 10}
    assert stats["low_margin_disagreement_budget"]["wrong"] == 20
    assert stats["agree"]["wrong"] == 7 and stats["test"]["wrong"] == 47
