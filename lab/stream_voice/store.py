"""Local staged publication; see STORE.md. A sequence is an upstream batch offset, not a fact checker."""

import fcntl
import hashlib
import itertools
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .memory import GapMemory, Memory, Reader


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class Store:
    writer_type = Memory

    def __init__(self, path, encoder):
        self.root = Path(path)
        self.root.mkdir(mode=0o700, exist_ok=True, parents=True)
        self.encoder = encoder
        if not isinstance(encoder, str) or not encoder.strip():
            raise ValueError("encoder required")

    @contextmanager
    def _transaction(self):
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            p = self.root / "state.json"
            state = (
                json.loads(p.read_text())
                if p.exists()
                else {
                    "encoder": self.encoder,
                    "objective": self.writer_type.KIND,
                    "sequence": 0,
                    "writer": None,
                    "candidate": None,
                    "active": None,
                    "previous": None,
                }
            )
            if state["encoder"] != self.encoder:
                raise ValueError("encoder mismatch")
            if state.get("objective", "memory") != self.writer_type.KIND:
                raise ValueError("writer objective mismatch")
            before = state.copy()
            yield state
            if before == state:
                return
            with tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False) as f:
                json.dump(state, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, p)
            if before["writer"] and before["writer"] != state["writer"]:
                self._path(before["writer"]).unlink(missing_ok=True)

    def _path(self, h):
        if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("invalid digest")
        return self.root / (h + ".npz")

    def _checked(self, h):
        p = self._path(h)
        if checksum(p) != h:
            raise ValueError("checksum mismatch")
        return p

    def _save(self, obj):
        tmp = self.root / ".new.npz"
        obj.save(tmp)
        h = checksum(tmp)
        os.replace(tmp, self._path(h))
        return h

    def status(self):
        with self._transaction() as s:
            return s.copy()

    def observe(self, sequence, events, *, verified):
        if verified is not True:
            raise ValueError("requires independently verified feedback")
        with self._transaction() as s:
            if type(sequence) is not int or sequence != s["sequence"] + 1:
                raise ValueError("unexpected batch sequence")
            writer = self.writer_type.load(self._checked(s["writer"]), self.encoder) if s["writer"] else None
            it = iter(events)
            if writer is None:
                first = next(it, None)
                if first is None:
                    raise ValueError("no observations")
                x = np.asarray(first[0])
                if x.ndim != 2:
                    raise ValueError("expected candidate matrix")
                writer = self.writer_type(x.shape[1], self.encoder)
                it = itertools.chain((first,), it)
            count = writer.observe_batch(it, verified=True)
            if not count:
                raise ValueError("no usable comparisons")
            s.update(sequence=sequence, writer=self._save(writer), candidate=None)
            return count

    def stage(self):
        with self._transaction() as s:
            if not s["writer"]:
                raise ValueError("nothing to publish")
            reader = self.writer_type.load(self._checked(s["writer"]), self.encoder).reader()
            h = self._save(reader)
            s["candidate"] = h
            return h

    def promote(self, digest):
        with self._transaction() as s:
            if not digest or digest != s["candidate"]:
                raise ValueError("stale candidate")
            Reader.load(self._checked(digest), self.encoder)
            if digest != s["active"]:
                s.update(previous=s["active"], active=digest)
            s["candidate"] = None

    def rollback(self):
        with self._transaction() as s:
            if not s["previous"]:
                raise ValueError("no previous reader")
            self._checked(s["previous"])
            s.update(active=s["previous"], previous=None, candidate=None)

    def reader_path(self, *, candidate=False):
        with self._transaction() as s:
            h = s["candidate" if candidate else "active"]
            return self._checked(h) if h else None


class GapStore(Store):
    """Use a different directory from the ordinal Store. See STORE.md."""

    writer_type = GapMemory
