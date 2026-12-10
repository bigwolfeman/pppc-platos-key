"""Every task config composes with every model config and dispatches to an importable module with a run()."""

import importlib
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONF = Path(__file__).resolve().parents[2] / "configs"
TASKS = sorted(p.stem for p in (CONF / "task").glob("*.yaml"))
MODELS = sorted(p.stem for p in (CONF / "models").glob("*.yaml"))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("models", MODELS)
def test_compose_and_dispatch(task, models):
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"task={task}", f"models={models}", "wandb.mode=disabled"])
    assert cfg.task.name == task
    OmegaConf.to_container(cfg.frame, resolve=False)
    mod = importlib.import_module(f"platokey.evals.{cfg.task.name}")
    assert callable(mod.run)


QUEUES = sorted((CONF.parent / "lab" / "spikes" / "probe-bank").glob("queue_*.txt"))
PLACEHOLDERS = {"MEM9B", "MEM4B", "MEM8B"}


def _queue_lines():
    for q in QUEUES:
        for i, line in enumerate(q.read_text().splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("#"):
                yield pytest.param(line, id=f"{q.stem}:{i}")


@pytest.mark.parametrize("line", list(_queue_lines()))
def test_queue_lines_compose(line):
    """Every queue line parses as `<gpus> python scripts/run.py <overrides>` and composes (placeholders swapped)."""
    import shlex

    gpus, cmd = line.split(maxsplit=1)
    assert int(gpus) >= 1
    argv = shlex.split(cmd)
    assert argv[:2] == ["python", "scripts/run.py"], line
    overrides = []
    for a in argv[2:]:
        for ph in PLACEHOLDERS:
            a = a.replace(ph, "/placeholder")
        overrides.append(a)
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[*overrides, "wandb.mode=disabled"])
    OmegaConf.to_container(cfg.task, resolve=True)
