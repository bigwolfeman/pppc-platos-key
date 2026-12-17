"""Read-only archive access and gates. Verifies every prior hash before any feature is used.

The archive is public Banking77 text pushed through a frozen Qwen3.5-9B host (pinned in capture-seal.json).
Nothing read here is written back out: no text, no tensors, no item records.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest

from .stream import Corpus
from .world import mapping, receipts

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "lab/experiments/results/2026-12-17-public-intent-transfer"
LOCK = ROOT / "lab/bank_dates/lock.json"
HOST = {"name": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify(archive):
    """Returns the pin record; raises on any mismatch."""
    a = Path(archive)
    trial, cap = a / "trial", a / "gpujob/farm_voice/capture"
    lock = read(LOCK)["capture"]
    seal = read(RESULTS / "capture-seal.json")
    manifest = read(cap / "manifest.json")
    smoke = read(RESULTS / "smoke-seal.json")
    require(seal["passed"] and seal["bank"] == lock["bank"] == manifest["bank"], "bank digest")
    require(manifest["files"] == {k: v for k, v in seal["files"].items() if k.endswith(".pt")}, "manifest files")
    for name in ("practice.pt", "audit.pt"):
        require(sha(cap / name) == seal["files"][name], f"sha {name}")
    require(sha(cap / "start.json") == seal["files"]["start.json"], "sha start.json")
    require(seal["host"]["name"] == HOST["name"] and seal["host"]["revision"] == HOST["revision"], "host pin")
    require(digest(smoke) == seal["previous"], "smoke seal chain")
    for role in ("practice", "audit"):
        require(digest(read(trial / f"{role}.json")) == lock["hashes"][role], f"tasks {role}")
    require(digest(read(trial / "gather.json")) == lock["hashes"]["gather"], "gather")
    bank = read(trial / "bank.json")
    require(digest(bank) == lock["bank"], "bank rows")
    for role in ("practice", "audit"):
        require(digest(bank[role]) == seal["roles"][role]["inputs"], f"inputs {role}")
    del bank
    both = (RESULTS / "both.sha").read_text().split()
    require(both == (trial / "both.sha").read_text().split(), "both.sha")
    return {
        "capture_files": seal["files"],
        "lock_capture_bank": lock["bank"],
        "lock_hashes": lock["hashes"],
        "both_sha": both,
        "capture_git": seal["git"],
        "host": seal["host"],
        "versions": seal["versions"],
        "smoke_seal_digest": seal["previous"],
    }


def _view0_head(path, gather):
    import torch

    d = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    x = d["x"]
    require(x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[1:] == (4, 4096) and x.shape[0] % 2 == 0, "tensor")
    m = x.shape[0] // 2
    require(max(gather) < m and len(set(gather)) == m, "gather covers unique rows")
    head = x.reshape(m, 2, 4, 4096)[:, 0, 3].float().numpy()  # view 0, pre-head channel
    return np.ascontiguousarray(head[np.array(gather)])


def load_corpus(archive, n_intents=77, blocks=32, practice_jobs=1232, audit_rows=3080):
    a = Path(archive)
    trial, cap = a / "trial", a / "gpujob/farm_voice/capture"
    gather = read(trial / "gather.json")
    items = {r: read(trial / f"{r}.json") for r in ("practice", "audit")}
    require(len(items["practice"]) == practice_jobs and len(items["audit"]) == audit_rows, "counts")
    xp = _view0_head(cap / "practice.pt", gather["practice"])
    xa = _view0_head(cap / "audit.pt", gather["audit"])
    for name, x in (("practice", xp), ("audit", xa)):
        require(np.isfinite(x).all() and (x.std(0) > 0).any() and x.std(0).max() > 0, f"{name} features")
    maps = mapping(n_intents, blocks)
    y = {r: receipts([t["start"] for t in items[r]], [t["intent"] for t in items[r]], maps) for r in items}
    ia = np.array([t["intent"] for t in items["audit"]])
    require(np.all(np.bincount(ia, minlength=n_intents) == audit_rows // n_intents), "audit balance")
    return Corpus(xp, xa, y["practice"], y["audit"], ia, n_intents), {
        "unique_audit_rows": int(len(set(gather["audit"]))),
        "unique_practice_rows": int(len(set(gather["practice"]))),
        "practice_cols_constant": int((xp.std(0) == 0).sum()),
    }
