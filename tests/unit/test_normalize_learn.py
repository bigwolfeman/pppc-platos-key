"""Normalize learners, logs, stats, bank and Hydra run kit. Asserts invariants, never arm accuracy."""

import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from lab.normalize import arms as A
from lab.normalize import bank
from lab.normalize import learn as L
from lab.normalize import stats as S
from lab.normalize import world as W

CONF = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(scope="module")
def stream():
    return W.make_stream(3, 0, "novel")


def test_logs_respect_budget_and_probe_rule(stream):
    p = stream["practice"]
    rng = np.random.default_rng(0)
    for B in (10, 64, 200):
        for ev in (L.log_gate(p, B), L.log_dec(p, B, rng), L.log_full(p, B), L.log_bandit(p, B, rng)):
            assert len(ev) <= B
    full = L.log_dec(p, 1024, np.random.default_rng(1))
    gate = L.log_gate(p, 1024)
    assert len(L.log_dec(p, 100, np.random.default_rng(1))) == 100 and full[:100] == L.log_dec(p, 100, np.random.default_rng(1))
    ex = L.executed(full[:-3])  # probes happen only on records whose expert outputs all failed
    for i, e in ex.items():
        eo = L.uniq(p[i].expert_outs)
        extra = [o for o in e if o not in eo]
        if extra:
            assert not any(e[o] for o in eo) and len(extra) <= L.PROBE_CAP
    assert all(ok == p[i].accepted(o) for i, o, ok in gate)  # receipts are the downstream verdict


def test_null_log_receipts_ignore_the_output(stream):
    p = stream["practice"]
    rng = np.random.default_rng(0)
    ev = L.log_dec(p, 300, rng, acc=lambda r, o: bool(rng.random() < L.NULL_P))
    assert len(ev) == 300 and 0.15 < np.mean([e[2] for e in ev]) < 0.45
    assert sum(e[2] == p[e[0]].accepted(e[1]) for e in ev) < 0.9 * len(ev)


def test_learners_return_one_output_per_record_and_stay_valid(stream):
    p, t = stream["practice"], stream["test"]
    ev = L.log_dec(p, 128, np.random.default_rng(0))
    arms = [L.Decomposed(p, ev), L.Decomposed(p, ev, residual=False), L.ValueModel(p, ev),
            L.Table(p, L.log_full(p, 128), [L.typed_key, L.hint_key, L.kind_key]),
            L.ValueModel(p, L.log_full(p, 128), tok=L.lexical_tokens, min_df=2, max_features=L.LEX_MAX)]
    for arm in arms:
        out = arm.decide(t)
        assert len(out) == len(t)
        for r, o in zip(t, out):
            assert o is None or o in r.outs  # outputs come from the public menu only


def test_zero_receipts_equals_frozen_default(stream):
    t = stream["test"]
    for arm in (L.Decomposed(stream["practice"], []), L.ValueModel(stream["practice"], [])):
        assert arm.decide(t) == [r.expert_outs[0] for r in t]


def test_source_id_table_cannot_use_fresh_ids(stream):
    p, t = stream["practice"], stream["test"]
    tab = L.Table(p, L.log_full(p, 400), [L.src_key])
    assert tab.decide(t) == [r.expert_outs[0] for r in t]


def test_count_strata_and_flip_counts(stream):
    t = stream["test"]
    d = A.count(t, [r.truth for r in t])
    assert d["ok"] == d["n"] == 384 and d["fc"] == 0 and d["e0_n"] + d["ad_n"] + d["af_n"] == 384
    d0 = A.count(t, [r.expert_outs[0] for r in t])
    assert d0["fc"] == 0 and d0["e0_ok"] == d0["e0_n"] and d0["ad_ok"] == d0["af_ok"] == 0
    sh = A.permute_hints(t[:5], stream["world"]["codes"])
    assert all(a.obs.hint != b.obs.hint and a.truth == b.truth for a, b in zip(t[:5], sh))


def test_stats_bootstrap_and_pairing():
    d = np.array([0.1, 0.2, 0.15, 0.3, 0.05])
    m, lo, hi = S.boot_ci(d)
    assert lo > 0 and lo < m < hi and abs(m - d.mean()) < 1e-12
    rows = [{"regime": "r", "arm": a, "B": 1, "stream": s, "ok": ok, "n": 10}
            for a, vals in (("a", [5, 6, 7]), ("b", [4, 6, 5])) for s, ok in enumerate(vals)]
    t = S.table(rows)
    p = S.paired(t, "r", "a", 1, "b", 1, "rate", [0, 1, 2])
    assert p["k_pos"] == 2 and p["k_neg"] == 0 and abs(p["mean"] - 0.1) < 1e-12 and p["n"] == 3


def test_bank_is_clean_and_deterministic():
    kw = {"seed_base": 424242, "stream": 0, "regime": "novel", "label": "s0", "n_practice": 10, "n_audit": 10}
    a, ka = bank.sample_scenarios(**kw)
    b, _ = bank.sample_scenarios(**kw)
    assert a == b and len(a) == 20 and len({x["scenario_id"] for x in a}) == 20
    for x in a:
        assert set(x) == {"scenario_id", "stream", "role", "prompt", "choices"}
        assert len(x["choices"]) >= 2 and ka[x["scenario_id"]]["answer"] in "ABCDEFGH"
        low = json.dumps(x).lower()
        assert "truth" not in low and "answer" not in low and "regime" not in low and "stratum" not in low
    c, _ = bank.sample_scenarios(**{**kw, "seed_base": 424243})
    assert {x["scenario_id"] for x in a}.isdisjoint({x["scenario_id"] for x in c})
    letters = [k["answer"] for k in ka.values()]
    assert len(set(letters)) > 1  # choice order does not put the answer in a fixed slot


def test_committed_bank_has_no_labels():
    d = Path(__file__).resolve().parents[2] / "lab/normalize/bank"
    for f in d.glob("*.jsonl") if d.exists() else []:
        for line in f.read_text().splitlines():
            x = json.loads(line)
            assert set(x) == {"scenario_id", "stream", "role", "prompt", "choices"}


def test_configs_compose_and_trial_is_registered():
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        t = compose(config_name="normalize_trial")
        s = compose(config_name="normalize_smoke")
    assert t.mode == "trial" and t.streams == 32 and list(t.budgets) == [128, 256, 512, 1024]
    assert s.mode == "smoke" and s.seed_base != t.seed_base and t.seed_base != 20261219


def test_run_writes_provenance_and_unlabelled_rows(tmp_path):
    from lab.normalize import run as R
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        cfg = compose(config_name="normalize_smoke", overrides=["streams=1", "regimes=[novel]", "budgets=[64]",
                                                                f"out={tmp_path / 'k'}"])
    R.execute(cfg, tmp_path / "k")
    for f in ("resolved_config.yaml", "provenance.json", "per_stream.jsonl", "diag.jsonl", "summary.md", "summary.json"):
        assert (tmp_path / "k" / f).exists()
    prov = json.loads((tmp_path / "k" / "provenance.json").read_text())
    assert len(prov["commit"]) == 40 and "lab/normalize/world.py" in prov["files"]
    assert OmegaConf.load(tmp_path / "k" / "resolved_config.yaml").mode == "smoke"
    rows = S.load(tmp_path / "k" / "per_stream.jsonl")
    assert {"rule_oracle", "frozen_e0", "gate_only", "decomposed", "value_all", "direct_full"} <= {r["arm"] for r in rows}
    ro = next(r for r in rows if r["arm"] == "rule_oracle")
    assert ro["ok"] == ro["n"] == 384 and ro["pair_ok"] == ro["pair_n"]
    for r in rows:
        assert r["receipts"] <= max(r["B"], 0) and r["fc"] <= r["e0_n"]
    with pytest.raises(FileExistsError):
        R.execute(cfg, tmp_path / "k")
