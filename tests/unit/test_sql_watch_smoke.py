"""Deterministic smoke of the experiment path (tiny, fixed seeds) and config/code agreement."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from lab.sql_watch import policy, run
from lab.sql_watch import worlds as W

CONF = Path(__file__).resolve().parents[2] / "configs"


def cfg(name, **over):
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        return compose(config_name=name, overrides=[f"{k}={v}" for k, v in over.items()])


def test_configs_compose_and_match_cli_defaults():
    for name in ("2026-12-16-sql-watch-smoke", "2026-12-16-sql-watch-trial"):
        c = cfg(name)
        assert c.wandb.mode == "disabled"
        assert c.batch_size == policy.DEFAULTS["batch_size"]
        assert c.targets_per_batch == policy.DEFAULTS["targets_per_batch"]
        assert c.min_gate == policy.DEFAULTS["min_gate"]
        OmegaConf.to_container(c, resolve=True)


def test_smoke_and_trial_jobs_are_disjoint_from_each_other_and_from_the_dev_pool():
    sm, tr = cfg("2026-12-16-sql-watch-smoke"), cfg("2026-12-16-sql-watch-trial", streams=3)
    keys = {}
    for name, c in (("smoke", sm), ("trial", tr)):
        keys[name] = {W.key(j) for s in run.streams_for(c) for j in s["practice"] + s["test"]}
    dev = set()
    W.draw_jobs(np.random.default_rng(run.DEV_SEED), 40, dev)
    assert not keys["smoke"] & keys["trial"] and not keys["smoke"] & dev and not keys["trial"] & dev
    assert sm.seed_base != tr.seed_base and sm.seed_base != run.DEV_SEED


def test_stream_generation_is_deterministic_and_practice_never_overlaps_test():
    c = cfg("2026-12-16-sql-watch-smoke", streams=2)
    a, b = run.streams_for(c), run.streams_for(c)
    assert a == b
    for s in a:
        assert not {W.key(j) for j in s["practice"]} & {W.key(j) for j in s["test"]}
        assert len(s["practice"]) == 5 * c.practice_per_family and len(s["test"]) == 5 * c.test_per_family


def test_one_stream_end_to_end_is_reproducible_and_gates_hold(tmp_path):
    c = cfg("2026-12-16-sql-watch-smoke", streams=1, practice_per_family=8, test_per_family=2, cpu_reps=1)
    st = run.streams_for(c)[0]
    cost = run.execute_all(st, 1)
    r1 = run.evaluate_stream(st, cost, c, tmp_path / "1")
    r2 = run.evaluate_stream(st, cost, c, tmp_path / "2")
    for arm in ("watch", "watch_random", "expert_cal", "frozen", "oracle"):
        assert r1[arm]["dec"] == r2[arm]["dec"] and r1[arm]["test_ticks"] == r2[arm]["test_ticks"]
    chk = r1["_checks"]
    assert chk["shuffled_receipts_accepted"] == 0 and chk["shuffled_receipts_rejected"]
    assert chk["restart_identical"] and chk["watch_rejected"] == {}
    assert r1["oracle"]["test_ticks"] <= min(r1[a]["test_ticks"] for a in r1 if not a.startswith("_"))
    assert r1["watch"]["verified"] < len(st["practice"])  # limited verification, not every job
