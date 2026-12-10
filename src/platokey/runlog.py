"""Run logging: W&B with the FULL resolved config, plus result.json with pins in the Hydra output dir.

No stub success: a run that writes result.json must also have written every metric it claims.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _hydra_out_dir() -> Path:
    """The Hydra run folder (Hydra 1.3 does not chdir into it). Outside Hydra (tests): the current folder."""
    from hydra.core.hydra_config import HydraConfig

    if HydraConfig.initialized():
        return Path(HydraConfig.get().runtime.output_dir)
    return Path(os.getcwd())


class Run:
    def __init__(self, cfg, out_dir: str | os.PathLike | None = None):
        self.cfg = cfg
        self.out = Path(out_dir) if out_dir else _hydra_out_dir()
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.pins: dict = {"git": git_commit()}
        self.wb = None
        mode = cfg.wandb.get("mode", "online")
        if mode != "disabled":
            import wandb
            self.wb = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.get("entity"), mode=mode,
                                 name=cfg.get("run_name"), group=cfg.task.name, tags=list(cfg.wandb.get("tags", [])),
                                 config=OmegaConf.to_container(cfg, resolve=True), dir=str(self.out))

    def pin(self, key: str, value) -> None:
        self.pins[key] = value
        if self.wb:
            self.wb.config.update({f"pin/{key}": value}, allow_val_change=True)

    def log(self, metrics: dict, step: int | None = None) -> None:
        if self.wb:
            self.wb.log(metrics, step=step)

    def save_json(self, name: str, obj) -> Path:
        p = self.out / name
        p.write_text(json.dumps(obj, indent=2, default=str))
        return p

    def finish(self, result: dict) -> Path:
        result = {"task": self.cfg.task.name, "seconds": round(time.time() - self.t0, 1), "pins": self.pins,
                  "config": OmegaConf.to_container(self.cfg, resolve=True), **result}
        p = self.save_json("result.json", result)
        if self.wb:
            flat = {k: v for k, v in result.items() if isinstance(v, (int, float))}
            self.wb.summary.update(flat)
            self.wb.save(str(p), base_path=str(self.out))
            self.wb.finish()
        return p
