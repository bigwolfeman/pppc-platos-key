"""Farm feedback bridge: stub unit tests plus an offline smoke on the pinned benchmark.contracts dataclasses."""

import builtins
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab.introspection.rsi import FarmTrainingBridge, FeedbackRejected, feedback_to_episode
from lab.introspection.types import Episode

PINNED = Path(__file__).parents[2] / "ignored/bench/rsi"
TASK_SECRET = "HIDDEN-TASK-TOKEN"
REASONING_SECRET = "PRIVATE-REASONING"
EVAL_SECRET = "EVALUATOR-FEEDBACK"
STEP_SECRET = "STEP-FEEDBACK"


def stub_step(i, **kw):
    base = {
        "step_index": i,
        "prompt": f"farm rules p{i}",
        "image_records": (),
        "action": f"plant {i}",
        "environment_response": f"field {i}",
        "success": True,
        "score": 0.9,
        "feedback": STEP_SECRET,
        "agent_call": SimpleNamespace(reasoning=REASONING_SECRET, response_text="raw"),
    }
    base.update(kw)
    return SimpleNamespace(**base)


def stub_fb(steps=None, *, status="completed", score=0.5, metrics=None, **kw):
    metrics = {"game": "farm", "difficulty": 3, "replay": False} if metrics is None else metrics
    evaluation = SimpleNamespace(
        execution_status=SimpleNamespace(value=status) if status is not None else None,
        success=False,
        score=score,
        feedback=EVAL_SECRET,
        metrics=metrics,
    )
    return SimpleNamespace(
        task_id="t1",
        task={"answer": TASK_SECRET},
        trajectory=tuple(stub_step(i) for i in range(2)) if steps is None else tuple(steps),
        evaluation=evaluation,
        **kw,
    )


def convert(fb, **kw):
    return feedback_to_episode(fb, **{"phase": "train", "replay": False, **kw})


def test_maps_and_hides_everything_else():
    ep = convert(stub_fb())
    assert isinstance(ep, Episode)
    assert ep.instruction == "farm rules p0" and ep.reward == 0.5
    assert [(s.action, s.observation) for s in ep.steps] == [("plant 0", "field 0"), ("plant 1", "field 1")]
    text = repr(ep)
    for secret in (TASK_SECRET, REASONING_SECRET, EVAL_SECRET, STEP_SECRET, "raw"):
        assert secret not in text


def test_structured_observation_is_json_text():
    ep = convert(stub_fb([stub_step(0, environment_response={"b": [1, 2], "a": "x"})]))
    assert ep.steps[0].observation == '{"a": "x", "b": [1, 2]}'


@pytest.mark.parametrize("kw", [{"phase": "holdout"}, {"phase": "eval"}, {"replay": True}])
def test_rejects_non_training_claims(kw):
    with pytest.raises(FeedbackRejected):
        convert(stub_fb(), **kw)


@pytest.mark.parametrize(
    "metrics",
    [
        {"game": "farm", "replay": True},
        {"game": "farm"},
        {"game": "combat", "replay": False},
        5,
    ],
)
def test_rejects_metric_mismatch(metrics):
    with pytest.raises(FeedbackRejected):
        convert(stub_fb(metrics=metrics))


@pytest.mark.parametrize("status", ["error", "timeout", "cancelled", None])
def test_rejects_noncompleted(status):
    with pytest.raises(FeedbackRejected):
        convert(stub_fb(status=status))


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), True, "0.5"])
def test_rejects_unavailable_score(score):
    with pytest.raises(FeedbackRejected):
        convert(stub_fb(score=score))


@pytest.mark.parametrize(
    "bad",
    [
        [stub_step(0), stub_step(2)],  # gap
        [stub_step(1), stub_step(0)],  # order
        [stub_step(0), stub_step(0)],  # duplicate
        [stub_step(0, step_index=True)],  # bool index
        [stub_step(0, action=" ")],
        [stub_step(0, action=None)],
        [stub_step(0, environment_response=None)],
        [stub_step(0, prompt="")],
        [stub_step(0, image_records=(object(),))],
        [stub_step(0, environment_response={"expected_answer": "x"})],
        [stub_step(0, environment_response={"obs": [{"Ground-Truth": 1}]})],
        [stub_step(0, environment_response={"x": object()})],
        [],
    ],
)
def test_rejects_bad_steps(bad):
    with pytest.raises(FeedbackRejected):
        convert(stub_fb(bad))


def test_custom_renderer_is_used_and_must_return_text():
    ep = convert(stub_fb([stub_step(0)]), render_observation=lambda r: r.upper())
    assert ep.steps[0].observation == "FIELD 0"
    with pytest.raises(FeedbackRejected):
        convert(stub_fb([stub_step(0)]), render_observation=lambda r: 3)


def test_never_opens_files_named_in_feedback(tmp_path, monkeypatch):
    secret = tmp_path / "secret.png"
    secret.write_text("FILE-CONTENT")

    def boom(*a, **k):
        raise AssertionError("file access")

    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    monkeypatch.setattr(Path, "open", boom)
    with pytest.raises(FeedbackRejected):
        convert(stub_fb([stub_step(0, image_records=(SimpleNamespace(path=str(secret)),))]))
    got = []
    FarmTrainingBridge(got.append).refine([stub_fb()], output_dir=tmp_path / "missing")
    assert len(got) == 1 and not (tmp_path / "missing").exists()


def test_bridge_delivers_all_or_nothing():
    got = []
    bridge = FarmTrainingBridge(got.append)
    assert bridge.refine([stub_fb(), stub_fb()]) is None
    assert len(got) == 1 and len(got[0]) == 2
    with pytest.raises(FeedbackRejected):
        bridge.refine([stub_fb(), stub_fb(status="error")])
    assert len(got) == 1
    for empty in ([], "x"):
        with pytest.raises(FeedbackRejected):
            bridge.refine(empty)


@pytest.mark.parametrize("kw", [{"phase": "holdout"}, {"replay": True}])
def test_bridge_wired_to_wrong_phase_rejects(kw):
    got = []
    with pytest.raises(FeedbackRejected):
        FarmTrainingBridge(got.append, **kw).refine([stub_fb()])
    assert not got


# ---- offline smoke on the real pinned contract dataclasses (no benchmark/game/model is executed) ----


@pytest.fixture
def contracts(monkeypatch):
    if not (PINNED / "benchmark/contracts.py").exists():
        pytest.skip("pinned ignored/bench/rsi checkout absent")
    monkeypatch.syspath_prepend(str(PINNED))
    before = set(sys.modules)
    module = importlib.import_module("benchmark.contracts")
    yield module
    for name in set(sys.modules) - before:
        if name == "benchmark" or name.startswith("benchmark."):
            del sys.modules[name]


def real_fb(c, *, status="COMPLETED", replay=False, score=0.75, task=None):
    steps = tuple(
        c.StepFeedback(
            step_index=i,
            prompt="Farm: maximise harvest.",
            image_records=(),
            action=f"till {i}",
            environment_response={"grid": [[0, 1]], "day": i},
            success=True,
            score=0.1,
            feedback=STEP_SECRET,
            agent_call=c.AgentCallRecord(response_text="r", reasoning=REASONING_SECRET),
        )
        for i in range(3)
    )
    evaluation = c.TaskEvaluation(
        execution_status=getattr(c.ExecutionStatus, status),
        success=False,
        score=score,
        feedback=EVAL_SECRET,
        metrics={"game": "farm", "difficulty": 3, "relative_score": score, "replay": replay},
    )
    return c.FeedbackResult(
        task_id="farm-3-0",
        task=task or {"hidden": TASK_SECRET},
        trajectory=steps,
        evaluation=evaluation,
    )


def test_smoke_real_contracts_roundtrip(contracts, tmp_path):
    got = []
    FarmTrainingBridge(got.append).refine([real_fb(contracts)], output_dir=tmp_path)
    (ep,) = got[0]
    assert ep.reward == 0.75 and len(ep.steps) == 3
    assert ep.steps[1].observation == '{"day": 1, "grid": [[0, 1]]}'
    assert ep.instruction == "Farm: maximise harvest."
    text = repr(ep)
    for secret in (TASK_SECRET, REASONING_SECRET, EVAL_SECRET, STEP_SECRET):
        assert secret not in text
    assert list(tmp_path.iterdir()) == []


def test_smoke_real_contracts_rejections(contracts):
    for status in ("ERROR", "TIMEOUT", "CANCELLED"):
        with pytest.raises(FeedbackRejected):
            convert(real_fb(contracts, status=status))
    with pytest.raises(FeedbackRejected):
        convert(real_fb(contracts, replay=True))
    with pytest.raises(FeedbackRejected):
        convert(real_fb(contracts, score=None))
    fb = real_fb(contracts)
    bad = contracts.FeedbackResult(
        fb.task_id,
        fb.task,
        (fb.trajectory[0], fb.trajectory[2]),
        fb.evaluation,
    )
    with pytest.raises(FeedbackRejected):
        convert(bad)
    with_image = contracts.StepFeedback(
        0,
        "p",
        (contracts.ImageRecord("/nonexistent.png"),),
        "a",
        "o",
        None,
        None,
        None,
    )
    with pytest.raises(FeedbackRejected):
        convert(contracts.FeedbackResult("x", {}, (with_image,), fb.evaluation))
