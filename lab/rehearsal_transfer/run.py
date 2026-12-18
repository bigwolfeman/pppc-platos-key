"""Run via execute.sh. The grading process requires both previous receipt seals and their exact contents."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from .study import DATA, assess, choose_block, fit_block, read, require, sha

ROOT = DATA.parents[2]


def files(p):
    return {str(f.relative_to(p)): sha(f) for f in p.rglob("*") if f.is_file() and f != p / "receipt.json"}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="rehearsal_transfer")
def main(cfg):
    started = time.monotonic()
    fit_fn, read_fn = fit_block, choose_block
    if cfg.get("encoder", "qwen") == "lexical":
        from .lexical_control import forecasting, training

        fit_fn, read_fn = training, forecasting
    elif cfg.get("encoder", "qwen") != "qwen":
        raise ValueError("unknown encoder")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    mode = cfg.mode
    stage = cfg.stage
    small = mode == "smoke"
    root = Path(cfg.root).resolve()
    p = root / mode
    out = p / stage
    require(mode in ("smoke", "trial") and cfg.workers in (1, 2) and cfg.wandb.mode == "disabled", "config")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"]), "tracked changes")
    chain = None
    stages = ["fit", "predict", "grade"]
    if not small:
        smoke = read(root / "smoke/grade/receipt.json")
        require(
            smoke["git"] == git and smoke["cfg"].get("encoder", "qwen") == cfg.get("encoder", "qwen"), "smoke check"
        )
    for part in stages[: stages.index(stage)]:
        f = p / part / "receipt.json"
        h = read(f)
        require(
            h["previous"] == chain
            and h["git"] == git
            and h["files"] == files(p / part)
            and h["cfg"].get("encoder", "qwen") == cfg.get("encoder", "qwen"),
            "integrity failure",
        )
        chain = sha(f)
    if chain:
        require(chain == os.environ["PREV"], "seal")
    out.mkdir(parents=True, exist_ok=False)
    if stage == "grade":
        result = assess(p, small)
        (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        n = 2 if small else 32
        args = [(out if stage == "fit" else p, i, small) for i in range(n)]
        fn = fit_fn if stage == "fit" else read_fn
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            for j, i in enumerate(pool.map(fn, args)):
                require(i == j, "order")
                if (i + 1) % 4 == 0:
                    print(mode, stage, i + 1, round(time.monotonic() - started, 1), flush=True)
    record = {
        "git": git,
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "manifest": sha(DATA / "manifest.json"),
        "previous": chain,
        "files": files(out),
        "seconds": time.monotonic() - started,
    }
    (out / "receipt.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(mode, stage, round(record["seconds"], 1), sha(out / "receipt.json"), flush=True)


if __name__ == "__main__":
    main()
