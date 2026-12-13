"""Teacher-forcing alignment, pre-action isolation, memory and missing evidence."""

from __future__ import annotations

import json

import pytest
import torch

from lab.introspection import banking, localize, signals
from lab.introspection.review import parse_reply, review_prompt
from lab.introspection.types import Episode, Step


def test_alignment_and_predecision(hybrid):
    batch = [("a b ", "c d"), ("a b ", "e"), ("d ", "b c d")]
    scored = signals.measure(hybrid, batch, 1, chunk=1)
    assert torch.equal(scored[0].state, scored[1].state)
    for (prefix, action), signal in zip(batch, scored, strict=True):
        seq, n = signals.encode(hybrid.tok, prefix, action, 32)
        ids = torch.tensor([seq])
        with torch.inference_mode():
            z = hybrid.model(input_ids=ids, use_cache=False).logits[0].float().log_softmax(-1)
            actual = [float(z[i - 1, ids[0, i]]) for i in range(n, len(seq))]
        assert signal.logp == pytest.approx(actual, abs=2e-5)
    for pre, span in [("a", "b"), ("a ", ""), ("", "b")]:
        with pytest.raises(ValueError):
            signals.encode(hybrid.tok, pre, span, 32)
    with pytest.raises(ValueError):
        signals.encode(hybrid.tok, "a ", "b c d", 3)


def test_key_direction_and_unavailable():
    vecs = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    assert signals.fit_key(vecs, [False, False]) is None
    key = signals.fit_key(vecs, [True, False])
    assert signals.key_scores(key, vecs) == pytest.approx([1, -1])
    assert signals.key_scores(None, vecs) is None
    with pytest.raises(ValueError):
        signals.unit(torch.zeros(3))


def ep(score=0.0):
    return Episode("choose a record", (Step("read", "report missing"), Step("use", "end")), score)


def test_full_review(tmp_path):
    e = ep()
    seen = []
    ans = {"step": 1, "assumption": "available", "evidence": "missing", "check": "recheck"}

    def ask(prompt):
        seen.append(prompt)
        return json.dumps(ans), {"input_tokens": 32, "output_tokens": 18}

    method, reviewer = banking.direct(ask, "a", tmp_path)
    reviewer.update([e])
    assert len(reviewer.notes) == 1
    assert "report missing" in seen[0] and "end" in seen[0] and "preconceived" in seen[0]
    assert "reward" in review_prompt(e)
    assert method.learns and method.block_size == 12
    _, second = banking.direct(ask, "a", tmp_path)
    second.update([e])
    assert len(seen) == 1
    for step in [True, None, 0, 3, "1"]:
        assert parse_reply(json.dumps({**ans, "step": step}), e) is None
    assert parse_reply("bad", e) is None
    _, bad = banking.direct(lambda _: ("x", {}), "b", tmp_path)
    with pytest.raises(ValueError):
        bad.update([e])


def test_probe_never_sees_future(monkeypatch):
    monkeypatch.setattr(localize, "chat", lambda tok, msg: msg)
    jobs = localize.replay_inputs(None, ep())
    assert "report missing" not in jobs[0][0] and "report missing" in jobs[1][0]
    assert all("end" not in p and "reward" not in p for p, _ in jobs)
    assert jobs == localize.replay_inputs(None, ep(1.0))


def test_key_is_frozen_inside_block(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(localize, "chat", lambda tok, msg: msg)

    def measured(host, jobs, layer, limit):
        i = 0 if jobs[0][1] == "read" else 1
        return [signals.Signal([float(-1 - i)], torch.tensor([1.0, float(i + 1)]))]

    monkeypatch.setattr(localize, "measure", measured)
    host = SimpleNamespace(tok=SimpleNamespace(encode=lambda *a, **kw: [1, 2]), n_layers=4)
    selector = localize.SpanSelector(host, "key")
    assert selector.select([ep(), ep(1)]) == [2, 2]
    assert selector.errors == [True, False] and selector.tokens == 4
    assert selector.select([Episode("test", (Step("action: finish({})", "done"),), 0)]) == [None]


def test_same_model_uses_actual_usage(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    cfg = object()
    record = []

    class Mock:
        def __init__(self, config):
            assert config is cfg

        def complete(self, messages):
            assert messages[0]["role"] == "user"
            record.append(messages[0]["content"])
            return SimpleNamespace(content="not structured")

    llm = SimpleNamespace(
        LLM=Mock, usage_reset=lambda: None, agent_usage=lambda: {"input": 200, "output": 42, "calls": 1}
    )
    monkeypatch.setitem(sys.modules, "servelearnbench", SimpleNamespace(llm=llm))
    _, rev = banking.same_model(cfg, "test", tmp_path)
    rev.update([ep()])
    assert len(record) == 1 and rev.notes == []
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["usage"]["output_tokens"] == 42
