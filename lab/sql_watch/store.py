"""Local scratch store: receipts (verifier context) are kept apart from the small weight snapshots.

pseudocode
    root/ state.json key jobs.jsonl receipts.jsonl gate.jsonl writer.json readers/<sha>.json
    add_jobs(jobs)                    validated simulated public jobs only
    compare(jobs)                     execute both plans, sign, append to receipts.jsonl (this spends verification ticks)
    observe()                         verify every new receipt line (see receipt.py); fit receipts update the writer,
                                      gate receipts go to gate.jsonl; rejected lines are counted by reason and skipped
    stage()                           reader from the writer -> content-addressed candidate
    promote()                         gate on gate receipts; if it passes: previous <- active, active <- candidate
    rollback()                        active <- previous (None means the frozen heuristic)
    reader()                          serving needs only the active reader file; receipts are never consulted
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import receipt as R
from .learn import Writer, atomic_json, check_reader, reader_digest, target
from .policy import DEFAULTS, gate
from .worlds import job_id, validate

REPO = Path(__file__).resolve().parents[2]


class StoreError(ValueError):
    pass


def check_root(path) -> Path:
    """Scratch roots only: under the system temp directory or this repo's ignored/ directory; no symlinks."""
    p = Path(path).expanduser()
    if p.is_symlink():
        raise StoreError("root must not be a symlink")
    p = p.resolve()
    ok = [Path(tempfile.gettempdir()).resolve(), (REPO / "ignored").resolve()]
    if not any(p == o or o in p.parents for o in ok):
        raise StoreError(f"root {p} is outside the scratch directories {[str(o) for o in ok]}")
    if p.exists() and not p.is_dir():
        raise StoreError("root is not a directory")
    if p.is_dir() and any(f.suffix in (".db", ".sqlite", ".sqlite3", ".sql") for f in p.iterdir()):
        raise StoreError("root contains database or SQL files; refusing")
    return p


class Store:
    def __init__(self, root, *, metric=None, replay=True):
        self.root = check_root(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (self.root / "readers").mkdir(mode=0o700, exist_ok=True)
        self.replay = replay
        self._init(metric)

    # ---- state ---------------------------------------------------------------------------------------------
    def _init(self, metric):
        with self._lock():
            p = self.root / "state.json"
            if p.exists():
                if metric is not None and json.loads(p.read_text())["metric"] != metric:
                    raise StoreError("metric mismatch with existing store")
                return
            metric = metric or DEFAULTS["metric"]
            if metric not in ("ticks", "cpu_ns"):
                raise StoreError("metric must be ticks or cpu_ns")
            fd = os.open(self.root / "key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
            for name in ("jobs.jsonl", "receipts.jsonl", "gate.jsonl"):
                (self.root / name).touch(mode=0o600)
            atomic_json(
                p,
                {
                    "version": 1,
                    "metric": metric,
                    "observed": 0,
                    "seq": 0,
                    "fit": 0,
                    "gate": 0,
                    "fit_ids": [],
                    "rejected": {},
                    "writer": None,
                    "candidate": None,
                    "active": None,
                    "previous": None,
                    "promotions": 0,
                    "verification_ticks": 0,
                },
            )

    @contextmanager
    def _lock(self):
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @contextmanager
    def _tx(self):
        with self._lock():
            p = self.root / "state.json"
            state = json.loads(p.read_text())
            before = json.dumps(state, sort_keys=True)
            yield state
            if json.dumps(state, sort_keys=True) != before:
                atomic_json(p, state)

    def status(self) -> dict:
        with self._tx() as s:
            out = dict(s)
        out["root"] = str(self.root)
        return out

    @property
    def key(self) -> bytes:
        return (self.root / "key").read_bytes()

    # ---- jobs and receipts --------------------------------------------------------------------------------
    def add_jobs(self, jobs) -> int:
        clean = [validate(j) for j in jobs]
        with (self.root / "jobs.jsonl").open("a") as f:
            for j in clean:
                f.write(json.dumps(j, sort_keys=True) + "\n")
        return len(clean)

    def jobs(self) -> list:
        return [json.loads(line) for line in (self.root / "jobs.jsonl").read_text().splitlines() if line]

    def append_receipt(self, rec: dict) -> None:
        line = json.dumps(rec, sort_keys=True, allow_nan=False)
        with self._tx() as s:
            s["seq"] += 1
        with (self.root / "receipts.jsonl").open("a") as f:
            f.write(line + "\n")

    def compare(self, jobs, *, reps=1, costs=None) -> list:
        """Execute both plans for each job (or sign already executed `costs`) and append signed receipts."""
        out = []
        for i, job in enumerate(jobs):
            with self._tx() as s:
                seq = s["seq"] + 1
            rec = R.make(self.key, job, seq, reps=reps, costs=None if costs is None else costs[i])
            self.append_receipt(rec)
            out.append(rec)
        return out

    def observe(self) -> dict:
        """Verify and apply new receipt lines. Returns counts and the per-receipt verified frozen regret."""
        lines = (self.root / "receipts.jsonl").read_text().splitlines()
        with self._tx() as s:
            start = s["observed"]
            writer = self._load_writer(s)
            seen = {json.loads(line)["job_id"] for line in (self.root / "gate.jsonl").read_text().splitlines() if line}
            seen |= set(s["fit_ids"])
            result = {"accepted": 0, "rejected": {}, "fit": 0, "gate": 0}
            fit_ids = list(s["fit_ids"])
            for line in lines[start:]:
                try:
                    if len(line) > R.MAX_LINE:
                        raise R.ReceiptError("format", "line too long")
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        raise R.ReceiptError("format", "not json") from None
                    body = R.verify(rec, self.key, seen, replay=self.replay)
                except R.ReceiptError as e:
                    result["rejected"][e.reason] = result["rejected"].get(e.reason, 0) + 1
                    s["rejected"][e.reason] = s["rejected"].get(e.reason, 0) + 1
                    continue
                jid = job_id(body["job"])
                seen.add(jid)
                m = s["metric"] if s["metric"] == "ticks" else "cpu_ns"
                s["verification_ticks"] += body["costs"][0]["ticks"] + body["costs"][1]["ticks"]
                result["accepted"] += 1
                if body["role"] == "gate":
                    with (self.root / "gate.jsonl").open("a") as f:
                        f.write(json.dumps({"job_id": jid, **body}, sort_keys=True) + "\n")
                    s["gate"] += 1
                    result["gate"] += 1
                else:
                    y = target(body["costs"][0][m], body["costs"][1][m])
                    writer.observe(body["job"], y)
                    fit_ids.append(jid)
                    s["fit"] += 1
                    result["fit"] += 1
            s["fit_ids"] = fit_ids
            s["observed"] = len(lines)
            if result["fit"]:
                s["writer"] = atomic_json(self.root / "writer.json", writer.to_json())
                s["candidate"] = None
        return result

    def _load_writer(self, s) -> Writer:
        if not s["writer"]:
            return Writer()
        p = self.root / "writer.json"
        if hashlib.sha256(p.read_bytes()).hexdigest() != s["writer"]:
            raise StoreError("writer checksum mismatch")
        return Writer.from_json(json.loads(p.read_text()))

    # ---- snapshots -----------------------------------------------------------------------------------------
    def _reader_path(self, h) -> Path:
        if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise StoreError("invalid digest")
        return self.root / "readers" / (h + ".json")

    def load_reader(self, h):
        if h is None:
            return None
        obj = json.loads(self._reader_path(h).read_text())
        if reader_digest(obj) != h:
            raise StoreError("reader checksum mismatch")
        return check_reader(obj)

    def reader(self):
        """The reader used for serving: the active snapshot, or None (= frozen heuristic). Reads one small file."""
        with self._tx() as s:
            return self.load_reader(s["active"])

    def stage(self) -> str:
        with self._tx() as s:
            if not s["writer"]:
                raise StoreError("nothing to publish: no verified fit receipts")
            obj = self._load_writer(s).reader()
            h = reader_digest(obj)
            atomic_json(self._reader_path(h), obj)
            s["candidate"] = h
            return h

    def gate_receipts(self) -> list:
        return [json.loads(line) for line in (self.root / "gate.jsonl").read_text().splitlines() if line]

    def promote(self, min_gate=None, *, force_candidate=None) -> dict:
        """Gate the staged candidate on verified gate receipts that were never fitted. No gate pass, no promotion."""
        min_gate = DEFAULTS["min_gate"] if min_gate is None else min_gate
        with self._tx() as s:
            h = s["candidate"]
            if h is None or (force_candidate is not None and force_candidate != h):
                raise StoreError("stale or missing candidate")
            cand, act = self.load_reader(h), self.load_reader(s["active"])
            verdict = gate(cand, act, self.gate_receipts(), s["metric"], min_gate)
            verdict["digest"] = h
            if verdict["promote"] and h != s["active"]:
                s["previous"], s["active"] = s["active"], h
                s["promotions"] += 1
            elif verdict["promote"]:
                verdict["promote"] = False
            s["candidate"] = None
            return verdict

    def rollback(self) -> dict:
        with self._tx() as s:
            if s["previous"] is None and s["active"] is None:
                raise StoreError("nothing to roll back")
            self.load_reader(s["previous"])
            s["active"], s["previous"] = s["previous"], None
            return {"active": s["active"]}
