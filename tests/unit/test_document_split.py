"""No network: deterministic synthetic streams and in-memory CPU models."""

import hashlib
import json

import pytest
import torch
from omegaconf import OmegaConf

from platokey import data
from platokey.evals import common, frame_sweep, transplant_loss


def _corpora(*names):
    return OmegaConf.create({name: {"id": name, "split": "train", "text_field": "text"} for name in names})


def _stream(spec, streaming):
    assert streaming
    for i in range(600):
        yield {"text": f"{i} {spec.id} " + "the cat sat on the mat . " * 20}


def test_historical_quotas_and_seed_stability(monkeypatch):
    monkeypatch.setattr(data, "_load", _stream)
    counts = {"web": 125, "code": 64, "agent": 64}
    corpora = _corpora(*counts)
    quotas = dict.fromkeys(counts, 48)
    for d, n in counts.items():
        # The old loaders still serve other tasks. A second seed does not make a split.
        anchors = data.texts(corpora[d], n, seed=0)
        assert len(set(anchors) & set(data.texts(corpora[d], 48, seed=1))) == 48
    fit, test, manifest = data.document_split(corpora, counts, quotas, 0)
    assert (fit, test, manifest) == data.document_split(corpora, counts, quotas, 0)
    larger, other, _ = data.document_split(corpora, dict.fromkeys(counts, 140), quotas, 42)
    for d, n in counts.items():
        assert len(fit[d]) == n and len(test[d]) == 48
        assert set(fit[d]) <= set(larger[d])
        assert set(test[d]) == set(other[d])
        assert set(larger[d]).isdisjoint(other[d])
        for name, texts in (("fit", fit[d]), ("holdout", test[d])):
            part = manifest["domains"][d][name]
            assert part["n_docs"] == len(texts)
            assert part["document_sha256"] == [hashlib.sha256(t.encode()).hexdigest() for t in texts]


def test_deduplicate_clipped_prefixes_and_issues(monkeypatch):
    corpora = _corpora("agent")
    corpora.agent.join_field = "trajectory"
    rows = [{"instance_id": i, "trajectory": [{"content": f"{i // 2:03d} {j} " + "a" * 450 + str(i)}]}
            for i in range(100) for j in range(3)]
    monkeypatch.setattr(data, "_load", lambda *a, **kw: iter(rows))
    fit, test, manifest = data.document_split(corpora, {"agent": 10}, {"agent": 5}, 0, max_chars=400)
    info = manifest["domains"]["agent"]
    assert info["duplicates"] > 0 and info["group_field"] == "instance_id"
    assert len(set(fit["agent"] + test["agent"])) == 15
    assert len(set(info["fit"]["group_sha256"] + info["holdout"]["group_sha256"])) == 15
    with pytest.raises(RuntimeError, match="wanted fit/holdout"):
        data.document_split(corpora, {"agent": 100}, {"agent": 100}, 0)
    rows[0]["instance_id"] = None
    with pytest.raises(ValueError, match="missing instance_id"):
        data.document_split(corpora, {"agent": 1}, {"agent": 1}, 0)


def test_model_prefix_collision_across_domains(dense):
    with pytest.raises(ValueError, match="duplicate token prefixes"):
        common.check_prefixes(dense, {"web": ["the cat"]}, {"code": ["the dog"]}, max_len=4)


@pytest.mark.parametrize("task", [frame_sweep, transplant_loss])
def test_document_evaluators_cpu(task, tmp_path, monkeypatch, dense):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(data, "_load", _stream)
    monkeypatch.setattr(task, "load_host", lambda cfg: dense)
    monkeypatch.setattr(task, "load_donors", lambda cfg: [dense])
    cfg = OmegaConf.create({
        "seed": 0, "data": {"corpora": _corpora("web")}, "wandb": {"mode": "disabled"},
        "frame": {"anchor_mix": {"web": 4}, "per_doc": 8, "max_len": 32, "scale": "spread", "ridge_alpha": 1},
        "task": {"name": task.__name__, "depth_grid": [0.5], "anchor_counts": [2, 4], "pca_dims": [2],
                 "eval_mix": {"web": 2}, "max_len": 24, "depths": [0.5], "skip_first": 8, "self_gate_docs": 1},
    })
    task.run(cfg)
    out = json.loads((tmp_path / "result.json").read_text())
    info = out["document_split"]["domains"]["web"]
    assert set(info["fit"]["document_sha256"]).isdisjoint(info["holdout"]["document_sha256"])
    if task is frame_sweep:
        assert [r["n"] for r in out["anchor_curve"]] == [2, 4]
        assert [r["n_holdout"] for r in out["anchor_curve"]] == [8, 8]
        assert out["domain"][0]["n"] == out["grid"][0]["rotation"]["n"] == 8  # not the 24 web training pairs
        assert info["fit"]["n_docs"] == 3 and info["holdout"]["n_docs"] == 1
    else:
        assert info["fit"]["n_docs"] == 4 and info["holdout"]["n_docs"] == len(out["rows"]) == 2


def test_pinned_stream_revision(monkeypatch):
    monkeypatch.setattr(data, 'load_dataset', lambda name, **kw: kw)
    spec = OmegaConf.create({'id': 'fixture', 'revision': 'abc', 'split': 'train'})
    assert data._load(spec, streaming=True) == {'split': 'train', 'revision': 'abc', 'streaming': True}
