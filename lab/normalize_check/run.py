"""Hydra runner with provenance and gate aggregation. NumPy only, one thread.

pseudocode
    prov = commit, clean-tree check, hashes of own and imported files, versions; refuse dirty tree for smoke and trial
    for regime, stream: make_stream(seed_base, stream, regime) -> run_stream -> rows, diag, gates
    gates 6 (provenance) and 7 (seeds) at run level; any failed gate -> QUARANTINE.md, no contrasts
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

from lab.normalize.world import make_stream

from . import report
from .study import run_stream

ROOT = Path(__file__).resolve().parents[2]
OLD_SEEDS = {20261217, 20261218, 20261219}
IMPORTED = ["lab/normalize/world.py", "lab/normalize/learn.py", "lab/normalize/arms.py"]


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def provenance() -> dict:
    own = sorted((ROOT / "lab/normalize_check").glob("*.py")) + sorted((ROOT / "configs").glob("normalize_check*.yaml")) \
        + [ROOT / "lab/normalize_check/PROTOCOL.md"] + [ROOT / p for p in IMPORTED]
    import hydra as _h

    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": _git("status", "--porcelain", "--untracked-files=no").splitlines(),
            "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in own},
            "python": platform.python_version(), "numpy": np.__version__, "hydra": _h.__version__, "argv": sys.argv,
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def execute(cfg, out: Path) -> None:
    prov = provenance()
    if cfg.mode in ("trial", "smoke") and prov["dirty_tracked"]:
        raise SystemExit(f"{cfg.mode} refuses a dirty tree: {prov['dirty_tracked']}")
    seed = int(cfg.seed_base)
    if seed in OLD_SEEDS:
        raise SystemExit("seed base collides with an original seed")
    if cfg.mode == "trial" and seed != 20261451 or cfg.mode == "smoke" and seed != 20261450:
        raise SystemExit("mode and registered seed base disagree")
    out.mkdir(parents=True, exist_ok=False)
    (out / "resolved_config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
    rows, diag, per_gate = [], [], []
    t0 = time.time()
    for regime in cfg.regimes:
        for s in range(int(cfg.streams)):
            stream = make_stream(seed, s, str(regime))
            r, d, g = run_stream(stream, [int(b) for b in cfg.budgets], seed, s, str(regime))
            rows += r
            diag += d
            per_gate.append({"regime": str(regime), "stream": s, **g})
            print(f"{regime} stream {s} done {time.time() - t0:.0f}s", flush=True)
    allg = {k: all(g[k] for g in per_gate) for k in per_gate[0] if k.startswith("g")}
    allg["g6_provenance"] = not prov["dirty_tracked"] and bool(prov["commit"])
    allg["g7_seeds"] = seed not in OLD_SEEDS and seed in (20261450, 20261451)
    (out / "gates.json").write_text(json.dumps({"all": allg, "per_stream": per_gate}, indent=0, sort_keys=True))
    dump = lambda xs: "".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in xs)  # noqa: E731
    (out / "per_stream.jsonl").write_text(dump(rows))
    (out / "diag.jsonl").write_text(dump(diag))
    report.main(out)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="normalize_check_smoke")
def main(cfg) -> None:
    out = Path(cfg.out)
    execute(cfg, out if out.is_absolute() else ROOT / out)


if __name__ == "__main__":
    main()
