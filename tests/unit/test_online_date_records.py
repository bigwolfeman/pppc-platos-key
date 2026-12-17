"""Independent replay of the committed aggregates; no archive, text, tensors or model needed."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "lab/spikes/one-pass-public/results"
PREFIXES = (32, 128, 512, 1232)


@pytest.fixture(scope="module")
def result():
    return json.loads((R / "result.json").read_text())


@pytest.fixture(scope="module")
def counts():
    with np.load(R / "counts.npz", allow_pickle=False) as f:
        return dict(f)


def ci(v):
    d = np.random.default_rng(0).integers(0, 32, (10000, 32))
    return np.percentile(v[d].mean(1), [2.5, 97.5])


def rate(counts, arm, noise_i, p_i):
    return counts[f"{arm}.correct"][noise_i, :, :, p_i].mean(1) / 3080


def test_summary_replays_from_counts(result, counts):
    s = result["summary"]
    for arm in ("fixed_first", "failure_aware", "positive_only", "epsilon_failure", "ridge_privileged"):
        for ni, q in enumerate((0.0, 0.1)):
            for pi, p in enumerate(PREFIXES):
                v = rate(counts, arm, ni, pi)
                m = s["arms"][f"{arm}|{q}|{p}"]
                assert m["mean"] == pytest.approx(v.mean(), abs=1e-12)
                np.testing.assert_allclose(m["ci"], ci(v), atol=1e-12)


def test_contrasts_replay_and_main_prediction(result, counts):
    s = result["summary"]["contrasts"]
    for name, a, b in (("C1_fixed", "failure_aware", "fixed_first"), ("C2_context_free", "failure_aware", "context_free")):
        diff = rate(counts, a, 0, 3) - rate(counts, b, 0, 3)
        c = s[f"{name}|0.0|1232"]
        assert c["mean"] == pytest.approx(diff.mean(), abs=1e-12)
        np.testing.assert_allclose(c["ci"], ci(diff), atol=1e-12)
        assert c["ci"][0] > 0  # pre-stated main prediction: both intervals exclude zero


def test_controls_and_charges(result, counts):
    assert np.allclose(rate(counts, "fixed_first", 0, 3), 0.25) and np.allclose(rate(counts, "uniform_random", 0, 3), 0.25)
    ch = result["charges_per_workspace_job"]
    assert ch["fixed_first"] == 0 and ch["failure_aware"] == 2 and ch["supervised"] == 4 and ch["ridge_privileged"] == 4
    assert counts["failure_aware.calls"].sum() == 128 * 1232 * 2  # two noise levels, one receipt per job each
    assert counts["supervised.calls"].sum() == 128 * 1232 * 4


def test_improved_regressed_and_intents(result, counts):
    for arm in ("failure_aware", "positive_only"):
        row = result["summary"]["audit_rows"][f"{arm}|0.0|1232"]
        assert row["improved"] == counts[f"{arm}.better"][0, :, :, 3].sum()
        assert row["regressed"] == counts[f"{arm}.worse"][0, :, :, 3].sum()
        per_intent = counts[f"{arm}.intent"][0].reshape(-1, 77).sum(0)
        assert per_intent.sum() == counts[f"{arm}.correct"][0, :, :, 3].sum()


def test_pins_and_audits_recorded(result):
    p = result["pins"]
    seal = json.loads((ROOT / "lab/experiments/results/2026-12-17-public-intent-transfer/capture-seal.json").read_text())
    assert p["host"]["revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a" == seal["host"]["revision"]
    assert p["archive"]["capture_files"] == seal["files"]
    assert p["archive"]["lock_hashes"] == json.loads((ROOT / "lab/bank_dates/lock.json").read_text())["capture"]["hashes"]
    assert p["git"]["tracked_changes"] == [] and len(p["git"]["commit"]) == 40
    assert {"numpy", "torch", "hydra-core", "python"} <= set(p["versions"])
    assert result["config"]["wandb"]["mode"] == "disabled"
    assert result["audits"]["passed"] and result["audits"]["restart"]["same_state"]
    assert result["audits"]["restart"]["bytes_at_k"] == result["audits"]["restart"]["bytes_at_end"]
    assert result["sizes"] == {"jobs": 1232, "blocks": 32, "workspaces": 128, "audit_rows": 3080}


def test_run_commit_is_in_history(result):
    commit = result["pins"]["git"]["commit"]
    ok = subprocess.run(["git", "cat-file", "-e", commit], cwd=ROOT, capture_output=True).returncode == 0
    if not ok:
        pytest.skip("run commit not present in this clone")


def test_published_folder_is_small_and_text_free():
    files = [p for p in (ROOT / "lab/spikes/one-pass-public").rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 3_000_000
    assert {p.suffix for p in files} <= {".md", ".json", ".npz"}
    with np.load(R / "counts.npz", allow_pickle=False) as f:
        assert all(f[k].dtype.kind in "fiu" for k in f.files)  # numbers only
