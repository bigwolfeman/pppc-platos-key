"""Hydra runner for the normalize study. `python -m lab.normalize.run --config-name normalize_smoke`.

pseudocode
    refuse an existing output dir; in trial mode refuse a dirty tree on the study's own paths
    write resolved config + provenance (commit, file hashes, versions) BEFORE any stream is measured
    for regime in cfg.regimes: for stream in range(cfg.streams): build stream from (seed_base, stream), score all arms
    write per_stream.jsonl and diag.jsonl, then the report
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from . import report
from .arms import run_stream
from .world import make_stream

ROOT = Path(__file__).resolve().parents[2]
OWN = ["lab/normalize", "tests/unit/test_normalize*.py", "configs/normalize*.yaml"]


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def provenance(cfg) -> dict:
    files = sorted(p for p in (ROOT / "lab/normalize").glob("*.py")) + sorted((ROOT / "configs").glob("normalize*.yaml"))
    dirty = _git("status", "--porcelain", "--", "lab/normalize", "configs", "tests/unit")
    dirty = [x for x in dirty.splitlines() if "normalize" in x]
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_own_paths": dirty, "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in files},
            "python": platform.python_version(), "numpy": np.__version__, "argv": sys.argv,
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def execute(cfg, out: Path) -> None:
    prov = provenance(cfg)
    if cfg.mode == "trial" and prov["dirty_own_paths"]:
        raise SystemExit(f"trial refuses a dirty tree: {prov['dirty_own_paths']}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "resolved_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
    rows, diag = [], []
    t0 = time.time()
    for regime in cfg.regimes:
        for s in range(int(cfg.streams)):
            stream = make_stream(int(cfg.seed_base), s, str(regime))
            r, d = run_stream(stream, [int(b) for b in cfg.budgets], int(cfg.seed_base), s, str(regime))
            rows += r
            diag += d
            print(f"{regime} stream {s} done {time.time() - t0:.0f}s", flush=True)
    (out / "per_stream.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (out / "diag.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in diag))
    report.main(out)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="normalize_smoke")
def main(cfg) -> None:
    out = Path(cfg.out)
    out = out if out.is_absolute() else ROOT / out
    execute(cfg, out)


if __name__ == "__main__":
    main()
