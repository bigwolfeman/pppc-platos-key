"""The Hydra config composes with the pinned dials and holds no absolute machine path."""

from pathlib import Path

from hydra import compose, initialize_config_dir

CONF = Path(__file__).resolve().parents[2] / "configs"


def test_config_dials_and_no_absolute_paths():
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        cfg = compose(config_name="retail_signal")
    assert cfg.scenario == "retail_l1" and cfg.block == 12 and cfg.workers == 1 and cfg.wandb.mode == "disabled"
    assert list(cfg.seeds) == [0, 1, 2, 3, 4]
    text = (CONF / "retail_signal.yaml").read_text()
    assert "/home/" not in text and "/Users/" not in text


def test_run_module_imports_without_upstream():
    import lab.retail_signal.run as run

    assert run.PIN == "57aa919b5ae71d60c38a7ed559262447406f1e8b" and run.LEARNERS == ("typed", "local", "shuffled")
