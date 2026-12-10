"""Single Hydra entry point. `python scripts/run.py task=key_swap models=qwen_9b_from_27b`.

Dispatch: task.name -> platokey.evals.<name>.run(cfg). Hydra writes the frozen config to the run's output dir;
platokey.runlog sends the full resolved config to W&B.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    import torch
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    mod = importlib.import_module(f"platokey.evals.{cfg.task.name}")
    mod.run(cfg)


if __name__ == "__main__":
    main()
