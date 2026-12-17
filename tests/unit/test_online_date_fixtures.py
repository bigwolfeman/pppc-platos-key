"""Regression on the fabricated fixture and Hydra smoke composition."""

import json
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from lab.online_date.stream import Corpus, run_block

FIX = Path(__file__).resolve().parents[1] / "fixtures/online_date"
CONF = Path(__file__).resolve().parents[2] / "configs"


def test_block_regression_from_stored_corpus():
    with np.load(FIX / "tiny_corpus.npz", allow_pickle=False) as f:
        c = Corpus(f["xp"], f["xa"], f["y_prac"], f["y_aud"], f["intents_a"], 8)
    ref = json.loads((FIX / "tiny_expected.json").read_text())
    spec = {k: v for k, v in ref["spec"].items()}
    spec["arms"] = [tuple(a) for a in spec["arms"]]
    out = run_block(ref["block"], c, spec)
    for arm, m in out.items():
        e = ref["expected"][arm]
        assert m["calls"] == e["calls"]
        np.testing.assert_array_equal(m["correct"], np.array(e["correct"]))
        np.testing.assert_array_equal(np.nan_to_num(m["realized"], nan=-1), np.array(e["realized"]))
        np.testing.assert_array_equal(m["intent"].sum(-1), np.array(e["intent"]))


def test_configs_compose_and_waive_only_wandb():
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        main = compose(config_name="online_date")
        smoke = compose(config_name="online_date_smoke")
    assert main.mode == "smoke" and smoke.mode == "smoke" and list(main.prefixes) == [32, 128, 512, 1232]
    assert main.wandb.mode == "disabled" and main.wandb.waived_by == "owner"
    assert list(smoke.prefixes) == [4, 8, 16, 32] and list(main.noise) == [0.0, 0.1]
