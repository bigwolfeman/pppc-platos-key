"""Feedback-only bridge: SelfImprove-Bench Farm training feedback -> introspection Episode. See PROTOCOL.md.

Pinned upstream contract (ignored/bench/rsi, benchmark/contracts.py + interfaces.py): the runner builds a
``FeedbackResult`` only for a training task that is not a replay, then calls ``adaptor.refine([feedback], output_dir=...)``.
``FarmTrainingBridge.refine`` has that signature, so it can be called from a real adapter's ``refine``.

This module is duck-typed: it never imports ``benchmark`` (so ``lab`` does not depend on ignored/), and it never
reads a file, runs a game or model, or touches ``output_dir``.

Limits (it is NOT a full ``RSIMethod``):
- No ``init``/``load``/``act``/``export_state``/``restore_state``/``close`` and no candidate batch: a real adapter
  must supply them and call ``refine`` from its own ``refine``. Nothing here changes how the agent acts.
- ``FeedbackResult`` carries no phase field. Phase is declared by whoever constructs the bridge; only the replay flag
  (``evaluation.metrics["replay"]``, set by the pinned runner) is cross-checked. Holdout feedback that is wired to
  this callback by mistake cannot be detected from the data alone.
- The Farm simulator returns task identifiers and reference profit. Only export permitted
  execution fields. A score is not a step-level correctness label. One full plan is one call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from typing import Any

from .types import Episode, Step

# Key tokens that mark evaluator/private material inside a structured environment_response. Fail closed on them.
_FORBIDDEN_TOKENS = frozenset(
    {
        "answer",
        "answers",
        "solution",
        "solutions",
        "reference",
        "expected",
        "truth",
        "gold",
        "oracle",
        "hidden",
        "evaluator",
        "examiner",
        "reasoning",
        "thinking",
        "private",
        "secret",
        "label",
        "labels",
        "task",
    }
)


class FeedbackRejected(ValueError):
    """The feedback is not an admissible completed Farm training episode; nothing was delivered."""


def _status_value(status: Any) -> Any:
    return getattr(status, "value", status)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _screen_keys(value: Any, path: str = "environment_response") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            tokens = set(re.split(r"[^a-z0-9]+", str(key).lower()))
            bad = tokens & _FORBIDDEN_TOKENS
            if bad:
                raise FeedbackRejected(f"{path} has evaluator/private key {key!r}")
            _screen_keys(item, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _screen_keys(item, f"{path}[{index}]")


def default_observation(response: Any) -> str:
    """Render a visible environment response as text; reject missing evidence and evaluator-looking keys."""
    if response is None:
        raise FeedbackRejected("environment_response unavailable")
    if isinstance(response, str):
        return response
    # The native Farm simulator includes a reference baseline in the result object.
    # Whitelist only consequences, never forward the reference or opaque task material.
    if isinstance(response, Mapping) and "daily_log" in response and "profit" in response:
        response = {
            k: response[k]
            for k in (
                "initial_money",
                "final_money",
                "profit",
                "remaining_seeds",
                "unsold_fruits",
                "growing_crops",
                "daily_log",
            )
            if k in response
        }
    _screen_keys(response)
    try:
        return json.dumps(response, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise FeedbackRejected(f"environment_response is not plain data: {exc}") from None


def feedback_to_episode(
    feedback: Any,
    *,
    phase: str,
    replay: bool,
    render_observation: Callable[[Any], str] = default_observation,
) -> Episode:
    """Map one pinned ``FeedbackResult`` to an ``Episode``, or raise ``FeedbackRejected``.

    ``phase`` and ``replay`` are the caller's explicit claim about where the feedback came from. Used fields:
    each step's ``prompt`` (first one is the instruction), ``action`` and ``environment_response``, and the final
    ``evaluation.score``. Never used or exposed: ``task``, ``agent_call`` (private reasoning, raw responses, usage),
    ``image_records`` (rejected, never opened), per-step success/score/feedback, evaluation feedback and metrics.
    """
    if phase != "train":
        raise FeedbackRejected(f"phase {phase!r} is not training")
    if replay is not False:
        raise FeedbackRejected("replay feedback is not training evidence")
    evaluation = getattr(feedback, "evaluation", None)
    trajectory = getattr(feedback, "trajectory", None)
    if evaluation is None or trajectory is None:
        raise FeedbackRejected("not a FeedbackResult")
    metrics = getattr(evaluation, "metrics", None)
    if not isinstance(metrics, Mapping) or metrics.get("replay") is not False:
        raise FeedbackRejected("replay flag missing or true in evaluation metrics")
    if metrics.get("game") != "farm":
        raise FeedbackRejected("not Farm feedback")
    if _status_value(getattr(evaluation, "execution_status", None)) != "completed":
        raise FeedbackRejected("execution status is not completed")
    score = getattr(evaluation, "score", None)
    if not _is_number(score):
        raise FeedbackRejected("final score unavailable")
    if not isinstance(trajectory, Sequence) or isinstance(trajectory, (str, bytes)) or not trajectory:
        raise FeedbackRejected("empty trajectory")
    steps = []
    for position, item in enumerate(trajectory):
        if getattr(item, "step_index", None) != position or isinstance(getattr(item, "step_index", None), bool):
            raise FeedbackRejected(f"step_index mismatch at position {position}")
        if getattr(item, "image_records", ()):
            raise FeedbackRejected("image evidence is unsupported (text-only; files are never read)")
        action = getattr(item, "action", None)
        if not isinstance(action, str) or not action.strip():
            raise FeedbackRejected(f"action unavailable at step {position}")
        observation = render_observation(getattr(item, "environment_response", None))
        if not isinstance(observation, str):
            raise FeedbackRejected(f"observation renderer returned non-text at step {position}")
        steps.append(Step(action=action, observation=observation))
    instruction = getattr(trajectory[0], "prompt", None)
    if not isinstance(instruction, str) or not instruction.strip():
        raise FeedbackRejected("visible instruction (first step prompt) unavailable")
    try:
        return Episode(instruction=instruction, steps=tuple(steps), reward=float(score))
    except ValueError as exc:
        raise FeedbackRejected(str(exc)) from None


class FarmTrainingBridge:
    """Training/refinement callback: validates every feedback item, then hands all Episodes to ``consume``.

    ``refine`` matches the pinned ``RSIMethod.refine`` signature and returns None (no candidate batch). It is
    all-or-nothing: if any item is rejected, ``consume`` is not called. ``output_dir`` is accepted and ignored.
    """

    def __init__(
        self,
        consume: Callable[[tuple[Episode, ...]], None],
        *,
        phase: str = "train",
        replay: bool = False,
        render_observation: Callable[[Any], str] = default_observation,
    ):
        self._consume = consume
        self._phase = phase
        self._replay = replay
        self._render = render_observation

    def refine(self, feedback: Sequence[Any], *, output_dir: Any = None) -> None:
        if isinstance(feedback, (str, bytes)) or not isinstance(feedback, Sequence) or not feedback:
            raise FeedbackRejected("feedback must be a non-empty sequence")
        episodes = tuple(
            feedback_to_episode(item, phase=self._phase, replay=self._replay, render_observation=self._render)
            for item in feedback
        )
        self._consume(episodes)
