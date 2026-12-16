"""Adversarial rejection: forged, replayed, tampered, malformed and out-of-scope inputs never reach the weights."""

import copy
import json

import numpy as np
import pytest

from lab.sql_watch import cli
from lab.sql_watch import receipt as R
from lab.sql_watch import worlds as W
from lab.sql_watch.store import Store, StoreError, check_root


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "s")


def jobs(n=4, seed=31):
    return W.draw_jobs(np.random.default_rng(seed), n, set())


def fit_job(seed=31):
    return next(j for j in jobs(6, seed) if R.role_of(j) == "fit")


def good(store, job=None):
    job = job or fit_job()
    return R.make(store.key, job, 1)


def resign(store, rec):
    rec["sig"] = R.sign(store.key, rec["body"])
    return rec


def reason(store, rec, seen=None):
    with pytest.raises(R.ReceiptError) as e:
        R.verify(rec, store.key, set() if seen is None else seen)
    return e.value.reason


def test_genuine_receipt_passes(store):
    assert R.verify(good(store), store.key, set())["role"] == "fit"


def test_tampered_costs_fail_signature_then_replay(store):
    rec = good(store)
    rec["body"]["costs"][1]["ticks"] = 1
    assert reason(store, rec) == "signature"
    resign(store, rec)  # a forger who somehow holds the key still fails replay
    assert reason(store, rec) in ("replay_ticks", "values")


def test_flipped_winner_with_valid_signature_fails_replay(store):
    rec = good(store)
    c = rec["body"]["costs"]
    c[0]["ticks"], c[1]["ticks"] = c[1]["ticks"], c[0]["ticks"]
    c[0]["build"], c[1]["build"] = 0, c[1]["build"]
    resign(store, rec)
    assert reason(store, rec) in ("replay_ticks", "values")


def test_wrong_answer_digest_fails(store):
    rec = good(store)
    rec["body"]["costs"][0]["answer"] = "0" * 64
    resign(store, rec)
    assert reason(store, rec) == "replay_answer"


def test_wrong_key_and_missing_signature(store, tmp_path):
    rec = good(store)
    other = Store(tmp_path / "other")
    assert reason(other, rec) == "signature"
    rec.pop("sig")
    assert reason(store, rec) == "format"


def test_role_cannot_be_moved_between_gate_and_fit(store):
    rec = good(store)
    rec["body"]["role"] = "gate"
    resign(store, rec)
    assert reason(store, rec) == "role"


def test_duplicate_job_is_replay_protected(store):
    rec = good(store)
    assert reason(store, rec, {W.job_id(rec["body"]["job"])}) == "duplicate"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda j: j.update(family="DROP TABLE events"),
        lambda j: j.update(family="sum_eq; DELETE FROM events"),
        lambda j: j.update(n=10**9),
        lambda j: j.update(q=0),
        lambda j: j.update(q=True),
        lambda j: j.update(p=1.5),
        lambda j: j.update(layout="../../etc/passwd"),
        lambda j: j.update(extra="x"),
        lambda j: j.pop("seed"),
        lambda j: j.update(r=5),
    ],
)
def test_malformed_jobs_are_rejected_before_execution(mutate):
    job = make = {"family": "sum_eq", "n": 400, "q": 5, "p": 30, "r": 0, "layout": "random", "seed": 1}
    job = copy.deepcopy(make)
    mutate(job)
    with pytest.raises(W.JobError):
        W.validate(job)


@pytest.mark.parametrize("bad", [0, -5, 1.0, True, None, "9", 10**16])
def test_bad_numbers_in_costs_are_rejected(store, bad):
    rec = good(store)
    rec["body"]["costs"][0]["ticks"] = bad
    resign(store, rec)
    assert reason(store, rec) == "values"


def test_sqlite_version_mismatch_rejected(store):
    rec = good(store)
    rec["body"]["sqlite"] = "0.0.1"
    resign(store, rec)
    assert reason(store, rec) == "sqlite_version"


def test_observe_counts_rejections_and_never_fits_them(store):
    ok = good(store)
    forged = copy.deepcopy(good(store, fit_job(32)))
    forged["body"]["costs"][0]["ticks"] += 1000
    store.append_receipt(ok)
    store.append_receipt(forged)
    store.append_receipt(ok)  # duplicate
    with (store.root / "receipts.jsonl").open("a") as f:
        f.write("not json\n" + "x" * 5000 + "\n" + json.dumps({"body": 1, "sig": "z"}) + "\n")
    res = store.observe()
    assert res["accepted"] == 1 and res["fit"] == 1
    assert res["rejected"] == {"signature": 1, "duplicate": 1, "format": 3}
    assert store.status()["fit"] == 1


def test_unverified_feedback_cannot_be_fitted_by_default(store):
    rec = good(store)
    rec["body"]["costs"][1]["ticks"] += 7  # not re-signed
    store.append_receipt(rec)
    assert store.observe()["accepted"] == 0 and store.status()["writer"] is None


def test_gate_receipts_are_never_fitted(store):
    gate = next(j for j in jobs(30, 33) if R.role_of(j) == "gate")
    store.append_receipt(R.make(store.key, gate, 1))
    res = store.observe()
    assert res["gate"] == 1 and res["fit"] == 0 and store.status()["writer"] is None


def test_tampered_writer_or_reader_files_fail_closed(tmp_path):
    st = Store(tmp_path / "t")
    st.compare(jobs(3, 34))
    st.observe()
    h = st.stage()
    p = st.root / "readers" / (h + ".json")
    obj = json.loads(p.read_text())
    obj["w"][3] += 1.0
    p.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))
    st.promote(1) if False else None
    with pytest.raises(StoreError):
        st.load_reader(h)
    (st.root / "writer.json").write_text("{}")
    with pytest.raises(StoreError):
        st.stage()


def test_roots_outside_scratch_and_database_roots_rejected(tmp_path):
    with pytest.raises(StoreError):
        check_root("/etc/sql-watch")
    with pytest.raises(StoreError):
        check_root("/home")
    d = tmp_path / "x"
    d.mkdir()
    (d / "owner.sqlite").write_bytes(b"")
    with pytest.raises(StoreError):
        check_root(d)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(StoreError):
        check_root(link)


@pytest.mark.parametrize(
    "argv",
    [
        ["status", "--db", "x.db"],
        ["generate", "--opt-in", "--script", "x.sh"],
        ["serve", "--opt-in", "--sql", "select 1"],
        ["status", "--root", "/tmp/owner.sqlite"],
        ["generate", "--opt-in", "--root", "/tmp/evil.py"],
        ["generate", "--opt-in", "--root", "/etc/sql-watch"],
    ],
)
def test_cli_rejects_external_db_script_and_unsafe_roots(argv):
    with pytest.raises(SystemExit):
        cli.main(argv)


@pytest.mark.parametrize("cmd", ["generate", "compare", "observe", "promote", "rollback", "serve", "demo"])
def test_cli_requires_explicit_opt_in(cmd, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([cmd, "--root", str(tmp_path / "r")])
    assert "--opt-in" in str(e.value)
    assert not (tmp_path / "r").exists()


def test_cli_status_is_read_only_default_root_is_scratch(tmp_path, capsys):
    assert str(cli.DEFAULT_ROOT).startswith(str(__import__("tempfile").gettempdir()))
    cli.main(["status", "--root", str(tmp_path / "ro")])
    assert "frozen heuristic" in capsys.readouterr().out


def test_cli_full_cycle(tmp_path, capsys):
    root = str(tmp_path / "cli")
    base = ["--root", root, "--opt-in"]
    cli.main(["generate", *base, "--count", "40", "--seed", "3"])
    cli.main(["compare", *base, "--window", "40", "--targets", "8"])
    cli.main(["observe", *base])
    cli.main(["promote", *base, "--min-gate", "1"])
    cli.main(["serve", *base, "--count", "5", "--seed", "4"])
    out = capsys.readouterr().out
    assert "served 5 fresh jobs" in out and '"accepted"' in out
    cli.main(["rollback", *base]) if Store(root).status()["active"] else None
