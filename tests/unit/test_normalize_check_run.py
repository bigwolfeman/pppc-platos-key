"""normalize_check: Hydra kit, seed and provenance guards, statistics and quarantine."""

import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from lab.normalize_check import report as R
from lab.normalize_check import run as Run

CONF = Path(__file__).resolve().parents[2] / "configs"


def cfg(name, *over):
    with initialize_config_dir(str(CONF), version_base="1.3"):
        return compose(config_name=name, overrides=list(over))


def test_configs_pin_registered_seeds():
    s, t = cfg("normalize_check_smoke"), cfg("normalize_check_trial")
    assert (s.seed_base, t.seed_base) == (20261450, 20261451)
    assert t.streams == 32 and list(t.budgets) == [128, 256, 512, 1024]
    assert {int(s.seed_base), int(t.seed_base)}.isdisjoint(Run.OLD_SEEDS)


def test_runner_refuses_old_seed_and_mode_mismatch(tmp_path):
    with pytest.raises(SystemExit):
        Run.execute(cfg("normalize_check_smoke", "mode=unit", "seed_base=20261217"), tmp_path / "x")
    with pytest.raises(SystemExit):
        Run.execute(cfg("normalize_check_smoke", "mode=trial", "seed_base=20261450"), tmp_path / "y")


def test_end_to_end_small_run_writes_evidence(tmp_path):
    out = tmp_path / "o"
    Run.execute(cfg("normalize_check_smoke", "mode=unit", "streams=1", "budgets=[64,512]", "regimes=[novel]"), out)
    for f in ("resolved_config.yaml", "provenance.json", "per_stream.jsonl", "diag.jsonl", "gates.json", "summary.md"):
        assert (out / f).exists()
    g = json.loads((out / "gates.json").read_text())["all"]
    assert all(g[k] for k in g if k not in ("g6_provenance", "g7_seeds"))
    prov = json.loads((out / "provenance.json").read_text())
    assert "lab/normalize/learn.py" in prov["files"] and prov["commit"]
    with pytest.raises(FileExistsError):
        Run.execute(cfg("normalize_check_smoke", "mode=unit", "streams=1", "regimes=[novel]"), out)


def synth(delta_a, delta_b, n=32):
    rng = np.random.default_rng(0)
    rows = []
    for reg in ("inherited", "novel"):
        for s in range(n):
            base = 200 + int(rng.integers(-5, 5))
            for arm, shift in (("decomposed", 0), ("gate_only", -delta_a), ("null_decomposed", -delta_b), ("frozen_e0", -50)):
                rows.append({"regime": reg, "stream": s, "arm": arm, "B": 0 if arm == "frozen_e0" else 512,
                             "ok": base + shift, "n": 384})
    return R.Table(rows)


@pytest.mark.parametrize("da,db,word", [(20, 20, "supported"), (20, 0, "not supported"), (-10, 5, "not supported")])
def test_verdict_rule(da, db, word):
    assert R.verdict_inputs(synth(da, db))["main_word"] == word


def test_verdict_rule_cant_tell():
    t = synth(0, 0)
    assert R.verdict_inputs(t)["main_word"] in ("can't tell", "not supported")  # interval around zero never "supported"
    assert R.verdict_inputs(t)["main_word"] != "supported"


def test_bootstrap_ci_on_known_data():
    m, lo, hi, kp, kn, n = R.boot(np.array([1.0] * 10 + [0.0] * 10))
    assert m == 0.5 and lo < 0.5 < hi and (kp, kn, n) == (10, 0, 20)


def test_failed_gate_quarantines_without_contrasts(tmp_path):
    (tmp_path / "per_stream.jsonl").write_text("")
    (tmp_path / "diag.jsonl").write_text("")
    (tmp_path / "gates.json").write_text(json.dumps({"all": {g: g != "g4_budget" for g in R.GATES}}))
    R.main(tmp_path)
    assert (tmp_path / "QUARANTINE.md").exists() and not (tmp_path / "summary.json").exists()
