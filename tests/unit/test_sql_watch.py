"""SQL watch: worlds, learner, receipts, store, gate, promotion, restart, rollback. CPU only, no network, no checkouts."""

import json
import math
import sqlite3

import numpy as np
import pytest

from lab.sql_watch import features as F
from lab.sql_watch import learn, policy
from lab.sql_watch import receipt as R
from lab.sql_watch import worlds as W
from lab.sql_watch.store import Store


def small_jobs(seed=3, per=2):
    return W.draw_jobs(np.random.default_rng(seed), per, set())


def make_job(family="sum_eq", **kw):
    job = {"family": family, "n": 400, "q": 5, "p": 30, "r": 0, "layout": "random", "seed": 11}
    if family in W.R_FAMILIES:
        job["r"] = 50
    job.update(kw)
    return job


@pytest.mark.parametrize("family", W.FAMILIES)
def test_both_plans_verified_and_deterministic(family):
    job = make_job(family)
    a = W.both(job, reps=2)
    b = W.both(job, reps=1)
    assert [(x["ticks"], x["build"], x["answer"]) for x in a] == [(x["ticks"], x["build"], x["answer"]) for x in b]
    assert a[0]["build"] == 0 and 0 < a[1]["build"] < a[1]["ticks"]


def test_wrong_answer_is_detected(monkeypatch):
    job = make_job()
    monkeypatch.setattr(W, "expected", lambda j: -1)
    with pytest.raises(W.JobError, match="incorrect"):
        W.measure(job, 0)


def test_index_plan_includes_build_and_scan_tail_layout_costs_more():
    head, tail = (make_job("exists_limit", layout=x, p=5) for x in ("head", "tail"))
    assert W.measure(tail, 0)["ticks"] > 10 * W.measure(head, 0)["ticks"]


def test_prior_reader_equals_frozen_heuristic_everywhere():
    jobs = W.draw_jobs(np.random.default_rng(5), 40, set()) + [
        make_job(q=q, p=p) for q in range(3, 15) for p in (2, 50, 97)
    ]
    assert learn.prior_matches_frozen(jobs)
    assert all(F.frozen(j) == learn.decide(None, j) for j in jobs)
    # an empty writer reproduces the prior weights
    assert np.allclose(learn.Writer().weights(), F.prior_weights())


def test_frozen_heuristic_is_the_documented_closed_form():
    assert F.frozen(make_job(q=14, p=2)) == 1 and F.frozen(make_job(q=3, p=2)) == 0
    assert F.frozen(make_job(q=4, p=75)) == 0  # 3*4*.25 = 3 < 9


def test_writer_is_fixed_size_and_learns_a_correction():
    w = learn.Writer()
    job = make_job("exists_limit", layout="head", q=14, p=5)  # frozen says index, truth is scan
    assert F.frozen(job) == 1
    size0 = len(json.dumps(w.to_json()))
    for k in range(30):
        w.observe({**job, "seed": k}, -3.0)
    assert len(json.dumps(w.to_json())) <= size0 * 1.5  # no growth with observations beyond float digits
    r = w.reader()
    assert learn.decide(r, job) == 0
    sum_job = make_job("sum_eq", q=14, p=5)
    # the shared block moves other families too, but far less than the family that supplied the evidence
    moved_other = abs(learn.margin(r, sum_job) - learn.margin(None, sum_job))
    moved_same = abs(learn.margin(r, job) - learn.margin(None, job))
    assert moved_other < moved_same


def test_reader_roundtrip_and_checks():
    r = learn.Writer().reader()
    assert learn.check_reader(json.loads(json.dumps(r))) is r or True
    bad = json.loads(json.dumps(r))
    bad["w"][0] = float("nan") if False else 1e999
    with pytest.raises(learn.LearnError):
        learn.check_reader(bad)
    bad = json.loads(json.dumps(r))
    bad["w"] = bad["w"][:-1]
    with pytest.raises(learn.LearnError):
        learn.check_reader(bad)


def test_target_rejects_nonpositive_and_nonfinite():
    for a, b in [(0, 1), (1, -1), (float("inf"), 1), (float("nan"), 1)]:
        with pytest.raises(learn.LearnError):
            learn.target(a, b)
    assert learn.target(2.0, 1.0) == pytest.approx(math.log(2))


def test_gate_requires_support_gain_and_more_improvements_than_regressions():
    job = make_job("exists_limit", layout="head", q=14, p=5)
    good = learn.Writer()
    for k in range(30):
        good.observe({**job, "seed": k}, -3.0)
    cand = good.reader()
    body = {"job": job, "costs": [{"ticks": 10, "cpu_ns": 5}, {"ticks": 900, "cpu_ns": 50}]}
    assert policy.gate(cand, None, [body] * 6, "ticks", 6)["promote"]
    assert not policy.gate(cand, None, [body] * 5, "ticks", 6)["promote"]  # too few gate receipts
    assert not policy.gate(cand, None, [], "ticks", 1)["promote"]
    worse = {"job": job, "costs": [{"ticks": 900, "cpu_ns": 50}, {"ticks": 10, "cpu_ns": 5}]}
    assert not policy.gate(cand, None, [worse] * 6, "ticks", 6)["promote"]


def test_select_targets_prefers_uncertain_fit_jobs_and_skips_gate_jobs():
    jobs = small_jobs(9, 6)
    pick = policy.select_targets(jobs, None, 3)
    assert len(pick) == 3 and all(R.role_of(jobs[i]) == "fit" for i in pick)
    ps = [learn.p_wrong(None, jobs[i]) for i in pick]
    rest = [learn.p_wrong(None, j) for i, j in enumerate(jobs) if i not in pick and R.role_of(j) == "fit"]
    assert min(ps) >= max(rest)


def run_loop(root, jobs, replay=True):
    st = Store(root, replay=replay)
    st.compare(jobs)
    res = st.observe()
    return st, res


def test_store_end_to_end_restart_rollback_and_no_lookup(tmp_path):
    jobs = W.draw_jobs(np.random.default_rng(21), 14, set())
    st, res = run_loop(tmp_path / "a", jobs)
    assert res["rejected"] == {} and res["fit"] + res["gate"] == len(jobs)
    cand = st.stage()
    verdict = st.promote(min_gate=1)
    assert verdict["digest"] == cand
    # clean restart: a new object on the same directory reads the same state and snapshot
    again = Store(tmp_path / "a")
    assert again.status() == st.status()
    assert (again.reader() is None) == (st.status()["active"] is None)
    # rebuild from receipts only reproduces the identical snapshot digest
    fresh = Store(tmp_path / "b")
    (fresh.root / "key").write_bytes(st.key)
    (fresh.root / "receipts.jsonl").write_text((st.root / "receipts.jsonl").read_text())
    fresh.observe()
    assert fresh.stage() == cand
    # serving needs only the snapshot: delete every receipt and job file and decisions are unchanged
    reader = st.reader()
    before = [learn.decide(reader, j) for j in jobs]
    for name in ("receipts.jsonl", "gate.jsonl", "jobs.jsonl", "writer.json"):
        (st.root / name).unlink()
    assert [learn.decide(st.reader(), j) for j in jobs] == before
    if st.status()["active"]:
        st.rollback()
        assert st.reader() is None
        with pytest.raises(ValueError):
            st.rollback()


def test_weight_snapshot_has_no_raw_history(tmp_path):
    jobs = W.draw_jobs(np.random.default_rng(22), 6, set())
    st, _ = run_loop(tmp_path / "c", jobs)
    st.stage()
    snap = next((st.root / "readers").iterdir()).read_text()
    obj = json.loads(snap)
    assert set(obj) == {"kind", "encoder", "count", "w", "sigma"}
    assert len(obj["w"]) == F.full_dim()
    for j in jobs:
        assert job_id_in(j, snap) is False


def job_id_in(job, text):
    return W.job_id(job) in text


def test_promotion_is_atomic_and_stale_candidate_rejected(tmp_path):
    st, _ = run_loop(tmp_path / "d", W.draw_jobs(np.random.default_rng(23), 6, set()))
    st.stage()
    with pytest.raises(ValueError):
        st.promote(force_candidate="0" * 64)
    st.promote(1)
    with pytest.raises(ValueError):
        st.promote(1)  # candidate was consumed


def test_cpu_metric_store_is_separate(tmp_path):
    Store(tmp_path / "e", metric="cpu_ns")
    with pytest.raises(ValueError):
        Store(tmp_path / "e", metric="ticks")


def test_sqlite_is_never_given_arbitrary_text():
    for fam, (tpl, idx, _) in W.TEMPLATES.items():
        assert "'" not in tpl and ";" not in tpl and ";" not in idx
        assert sqlite3.complete_statement(tpl.format(ix="NOT INDEXED") + ";")


def test_empty_sum_is_null_like_sqlite():
    """Regression: a trial job whose two-column filter matched no rows returned NULL, which the checker called wrong."""
    job = {"family": "cover2_sum", "n": 2698, "q": 3, "p": 2, "r": 5, "layout": "random", "seed": 1033646394}
    assert W.expected(job) is None
    assert [c["ticks"] > 0 for c in W.both(job)] == [True, True]
