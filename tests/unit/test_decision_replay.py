"""Public fixtures only. Scripted label scores test plumbing, never a scientific run."""

import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from lab.decision_replay import run
from lab.decision_replay.evaluate import evaluate, preflight, summarize
from lab.decision_replay.protocol import AUDIT, LATER, SELECTORS, active, banks, contexts, stream
from lab.decision_replay.scorer import CachedScores, ModelScores


def scripted(texts):
    return [([float(v) for v in sha256(p.encode()).digest()[:3]], len(p)) for p in texts]


def test_trust_time_scope_and_versions():
    ledger, items = stream()
    delayed = next(r for r in ledger if r.available == 20)
    assert delayed not in active(ledger, delayed.project, 20)
    assert delayed in active(ledger, delayed.project, 21)
    assert all(r.trusted and r.project == "Slate" for r in active(ledger, "Slate", 100))
    new = next(r for r in ledger if r.version == 2)
    old = next(r for r in ledger if r.project == new.project and r.family == new.family and r.version == 1)
    assert active([new, replace(old, available=79)], new.project, LATER) == [new]
    assert active([new, old], new.project, AUDIT) == [old]
    with pytest.raises(ValueError, match="duplicate"):
        active([old, old], new.project, AUDIT)
    with pytest.raises(ValueError, match="time"):
        active([replace(old, observed=99)], new.project, 100)
    for i in items:
        arms = contexts(i, ledger)
        assert arms["forced"][0] == i.case.lesson and arms["none"] == ("", [])
        assert all("UNTRUSTED" not in text for text, _ in arms.values())
        if i.group == "ordinary":
            assert arms["wrong_twin"][0] != i.case.lesson
            assert i.family not in i.prompt("")
            # A perturbed future cannot affect this prefix.
            assert arms == contexts(i, [r for r in ledger if r.observed < AUDIT])
        if i.variant == "later":
            assert ("/v2" in arms["forced"][1][0]) == (i.group == "reversed")
            assert all(k.endswith("/v1") for k in arms["stale"][1])


def test_selection_from_past_only(tmp_path):
    ledger, _ = stream()
    cache = CachedScores(tmp_path, 8, scripted)
    rows, selection = evaluate(0, 12, "selection", cache)
    assert len(rows) == preflight(0, 12)["selection_rows_including_replay"] == 720
    assert cache.fresh < len(rows)
    assert all(s["uniform_banks"]["count"] == 245025 for s in selection["ideal"].values())
    assert all(len(keys) == len(set(keys)) == 4 for bank in selection["banks"].values() for keys in bank.values())
    for r in rows:
        if r["arm"] in SELECTORS:
            assert set(r["records"]) <= set(selection["banks"][r["project"]][r["arm"]])
    with pytest.raises(ValueError, match="future"):
        banks(ledger, rows, 4, 0)
    past = [r for r in rows if r["group"] == "past"]
    with pytest.raises(ValueError, match="incomplete"):
        banks(ledger, past[:-1], 4, 0)
    tied = [dict(r, ok=0, nll=0) for r in past]
    stores, _ = banks(ledger, tied, 4, 0)
    assert all(b["uplift"] == b["surprise"] == b["recency"] for b in stores.values())
    report = summarize(rows)["ordinary"]
    contrast = report["contrasts"]["uplift-recency"]
    assert len(contrast["by_family"]) == 12
    assert contrast["paired"]["n"] == 24
    assert sum(contrast["by_family"].values()) == contrast["gained"] - contrast["lost"]
    assert report["arms"]["uplift"]["correct"] - report["arms"]["recency"]["correct"] == sum(
        contrast["by_family"].values()
    )
    assert evaluate(0, 12, "selection", CachedScores(tmp_path, 8, None)) == (rows, selection)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:-1])


def test_interrupted_batch_and_corrupt_cache(tmp_path):
    def interrupt(texts):
        if "c" in texts:
            raise RuntimeError("stop here")
        return scripted(texts)

    prompts = ["a", "b", "c"]
    with pytest.raises(RuntimeError, match="stop here"):
        CachedScores(tmp_path, 2, interrupt)(prompts)
    resumed = CachedScores(tmp_path, 2, scripted)
    resumed(prompts)
    assert resumed.fresh == 1
    assert len(resumed(prompts + ["b"])) == 3 and resumed.fresh == 1
    file = next((tmp_path / "scores").glob("*.json"))
    file.write_text(json.dumps({"scores": [[1, 1, 1], 1], "checksum": "stale"}))
    with pytest.raises(ValueError, match="corrupt"):
        resumed(prompts)


def test_batched_logits_equal_singleton_on_hybrid(hybrid, word_tok):
    # Reuse known one-token words as stand-ins for A/B/C on the tiny vocabulary.
    class Labels:
        pad_token_id = word_tok.pad_token_id

        def encode(self, t, **kwargs):
            for c, w in zip("ABC", ("a", "b", "c")):
                t = t.replace(" " + c, " " + w)
            return word_tok.encode(t, **kwargs)

        def __call__(self, *a, **kwargs):
            return word_tok(*a, **kwargs)

    scorer = ModelScores(replace(hybrid, tok=Labels()), 10)
    texts = ["cat", "the dog sat on the mat ."]
    for t, (got, n) in zip(texts, scorer(texts)):
        ids = torch.tensor(word_tok.encode(t))[None]
        expected = hybrid.model(input_ids=ids, use_cache=False).logits[0, -1, scorer.ids]
        assert n == ids.shape[1]
        torch.testing.assert_close(torch.tensor(got), expected)
    with pytest.raises(ValueError, match="truncation"):
        scorer(["dog " * 11])
    with pytest.raises(ValueError, match="labels"):
        ModelScores(hybrid, 10)


def test_guarded_end_to_end(tmp_path, monkeypatch):
    # Exercise real orchestration, git checks, restart and offline reconstruction with no model download.
    from platokey import models

    fake = SimpleNamespace(pin=lambda: {"name": "fixture"})
    monkeypatch.setattr(models, "load", lambda *_: fake)
    monkeypatch.setattr(run, "ModelScores", lambda *_: scripted)
    (tmp_path / "src" / "platokey").mkdir(parents=True)
    for n in ("models.py", "stats.py"):
        (tmp_path / "src" / "platokey" / n).write_text("fixture")
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "src"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / ".git/info/exclude").write_text("outputs/\n")
    base = tmp_path / "outputs"
    cfg = OmegaConf.create(
        {
            "stage": "transfer",
            "seed": 0,
            "root": str(base),
            "batch_size": 8,
            "max_tokens": 2048,
            "wandb": {"mode": "disabled"},
            "models": {
                "donors": [],
                "host": {
                    "name": run.REGISTERED[0],
                    "revision": run.REGISTERED[1],
                    "dtype": "bfloat16",
                    "device": "cpu",
                },
            },
        }
    )
    invoke = run.main.__wrapped__
    with pytest.raises(ValueError, match="smoke first"):
        invoke(cfg)
    cfg.stage = "smoke"
    invoke(cfg)
    cfg.stage = "transfer"
    invoke(cfg)
    invoke(cfg)
    assert len((base / "transfer/rows.jsonl").read_text().splitlines()) == 432
    cfg.stage = "selection"
    cfg.batch_size = 2
    with pytest.raises(ValueError, match="previous stage"):
        invoke(cfg)
    cfg.batch_size = 8
    invoke(cfg)
    result = json.loads((base / "selection/result.json").read_text())
    assert result["performance"]["new_prompts"] <= 720 - 432
    (base / "selection/rows.jsonl").write_text("")
    with pytest.raises(ValueError, match="rows or summary"):
        run.verify(base / "selection")
    cfg.seed = 1
    with pytest.raises(ValueError, match="unregistered"):
        run.check(cfg)


def test_quote_with_overhead_and_limits():
    from decimal import Decimal

    from lab.decision_replay.quote import quote

    limits = {
        "backends": [
            {
                "backend": "VM_BACKEND_GPU",
                "prices": {
                    "gpus": [{"type": "L40S", "usd_per_gpu_hour": "1.99"}],
                    "usd_per_vcpu_hour": "0.02358",
                    "usd_per_gib_hour": "0.007992",
                    "usd_per_disk_gib_hour": "0",
                },
            }
        ]
    }
    funds = {"compute_balance_usd": "47.16"}
    q = quote(limits, funds, "L40S", 60, Decimal(3))
    assert q["max_usd_rounded_up"] == "2.35" and q["approved"] is False
    for balance, minutes, cap in [("2.34", 60, 3), ("50", 61, 3), ("50", 60, 2), ("50", 60, 6)]:
        with pytest.raises(ValueError):
            quote(limits, {"compute_balance_usd": balance}, "L40S", minutes, Decimal(cap))


def test_exact_reference_reuses_only_observed_scores(tmp_path):
    from collections import Counter
    from itertools import product

    from lab.decision_replay.evaluate import ideal_diagnostics

    rows, detail = evaluate(0, 3, "selection", CachedScores(tmp_path, 4, scripted))
    # Two of three rules per side. One helpful, one neutral and one harmful rule per side.
    for r in rows:
        if r["group"] == "ordinary":
            idx = sorted({x["family"] for x in rows}).index(r["family"])
            if r["arm"] == "forced":
                r["ok"] = int(idx == 0)
            if r["arm"] == "none":
                r["ok"] = int(idx == 2)
    report = ideal_diagnostics(rows, detail["banks"])["ordinary"]
    ref = report["uniform_banks"]
    assert ref["net_flips_vs_none"] == Counter(str(a + b) for a, b in product((-1, 0, 1), repeat=2))
    assert ref["uplift_strict_wins"] + ref["ties"] + ref["uplift_strict_losses"] == ref["count"] == 9
    assert all(v["n"] == 6 for v in report["arms"].values())
    assert report["arms"]["ideal_uplift"]["correct"] == 2 + ref["uplift_net"]
    # Changing actual routing cannot change ideal selection or the reference.
    for r in rows:
        if r["arm"] in SELECTORS:
            r["ok"] = 1 - r["ok"]
    changed = ideal_diagnostics(rows, detail["banks"])["ordinary"]
    assert changed["arms"] == report["arms"] and changed["uniform_banks"] == ref
    detail["banks"]["Cedar"]["uplift"][0] = "Slate/not-a-Cedar-rule/v1"
    with pytest.raises(ValueError, match="scope"):
        ideal_diagnostics(rows, detail["banks"])
