"""Public-view bridge between ServeLearnBench's serving loop and a learner.

``ServingBridge`` is duck-compatible with ``servelearnbench.methods.Method`` (``name``, ``learns``, ``block_size``,
``setup``, ``context``, ``update``, ``row_extra``, ``config``) without importing the benchmark. It is a pipe with two
callbacks and no policy of its own:

* ``update_block(episodes)`` receives, after each block of 12 serving episodes, a tuple of
  :class:`lab.introspection.types.Episode` in the order the runner supplied them.
* ``context_for(instruction)`` returns the text appended to the agent's system prompt for one episode.

What it may read (see ``docs/protocol.md`` and ``docs/methods.md`` upstream):

* ``setup(bundle)``: nothing. The bundle is neither inspected nor retained.
* ``context(task, phase, window)``: only ``task.instruction`` (as the agent receives it, timestamp line included).
  ``phase``, ``window``, ``task_id``, ``task.z`` and everything else are never touched.
* ``update(results)``: only ``EpisodeResult.instruction``, ``.reward`` and ``.record``. ``task_id`` and
  ``timestamp`` are never read. The stream position is still visible inside the instruction's own timestamp line.

Record parsing (``protocol.episode_record`` text)::

    INSTRUCTION: <instruction>
    <blank>
    [step n]
      received: <text>      only when the agent was sent something other than the previous observation
      thought: <text>       DISCARDED, however many lines it spans
      replied: <text>       the visible reply
      action: name(<json args>)   or   action: NONE [<kind>: <name>]
      observation: <text>
    <blank>
    Score: <n>/100.

Each ``Step.action`` is the reply (label ``reply:``, continuation lines indented four spaces so a reply cannot forge
a line that starts at column 0) followed by ``action: <line>``. ``Step.observation`` is the environment text. A
``received:`` message (the harness's corrective notices) is appended to the *previous* step's observation as
``harness message: <text>``, since it is what the agent saw after that step. The score line is removed from the steps
and only supplies ``Episode.reward``.

Fail closed: anything that does not match the format raises ``ServingRecordError`` before any callback runs, so a block
is delivered whole or not at all. Raised: missing/changed instruction prefix, score line that differs from
``EpisodeResult.reward`` or sits anywhere but last, non-consecutive step numbers, a step without exactly one action,
repeated or out-of-order fields, text after an action that is not an observation, unparsable action arguments, a
reward outside [0, 1], a stray ``Score: n/100.`` line inside a step, and ``<think>`` tags in the visible reply or
action. Nothing is skipped or repaired.

Limits (not supported; guesses are marked):

* The record is flat text with unescaped multi-line fields. When there is a thought marker,
  omit the entire associated reply too: the reply delimiter may itself be embedded text.
* Trailing newlines of a field are not preserved. A field whose text itself contains a ``[step k]`` line with the
  next expected number followed by a forged action can be split wrongly (it would need to be a model-chosen tool
  output; unverified that this can occur).
* ``context_for`` is called from the runner's worker threads. The callback must be thread-safe and should not change
  its answer inside a block (the runner assumes frozen state per block).
* The ``update_block`` callback runs inside ``Runner.run``; an exception from it stops the run.
* Tool-argument JSON is passed on verbatim, so any free text the agent chose to put there is public by definition.
* Only banking-style single records are covered by tests built from the upstream format. Other domains use the same
  record function, but only Banking L1 was exercised in the optional smoke run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from lab.introspection.types import Episode, Step

__all__ = ["ServingBridge", "ServingRecordError", "parse_record"]

_STEP = re.compile(r"^\[step (\d+)\]$")
_FIELD = re.compile(r"^  (received|thought|replied|action|observation): (.*)$")
_ORDER = {"received": 0, "thought": 1, "replied": 2, "action": 3, "observation": 4}
_SCORE_LINE = re.compile(r"^Score: \S+/100\.$")
_TOOL_ACTION = re.compile(r"^([A-Za-z_][\w.\-]*)\((.*)\)$", re.DOTALL)
_NONE_ACTION = re.compile(r"^NONE \[(\w+): (.*)\]$", re.DOTALL)
_THINK = re.compile(r"</?think>", re.IGNORECASE)
_HEADER = "INSTRUCTION: "


class ServingRecordError(ValueError):
    """The episode record did not match the public format; nothing was delivered."""


def _score_line(reward: float) -> str:
    # Same rendering as upstream protocol.score_line (SCORE_LINE = "Score: {score:g}/100.").
    return f"Score: {reward * 100:g}/100."


def _fail(msg: str) -> ServingRecordError:
    return ServingRecordError(msg)


def _split_steps(lines: list[str]) -> list[list[str]]:
    """Cut the body into per-step line lists. A step starts at ``[step n]`` with the next expected n, either first
    or after a blank line."""
    starts = []
    for i, line in enumerate(lines):
        m = _STEP.match(line)
        if m and int(m.group(1)) == len(starts) + 1 and (i == 0 or lines[i - 1] == ""):
            starts.append(i)
    if not starts or starts[0] != 0:
        raise _fail("record does not start with [step 1]")
    segs = [lines[a + 1 : b] for a, b in zip(starts, starts[1:] + [len(lines)])]
    out = []
    for n, seg in enumerate(segs, 1):
        if not seg or seg[-1] != "":
            raise _fail(f"step {n} lacks its blank terminator")
        out.append(seg[:-1])
    return out


def _parse_step(n: int, seg: list[str]) -> dict[str, str]:
    fields: dict[str, list[str]] = {}
    cur = None
    last = -1
    for line in seg:
        m = _FIELD.match(line)
        if m:
            key = m.group(1)
            if _ORDER[key] <= last:
                raise _fail(f"step {n}: field {key!r} repeated or out of order")
            last = _ORDER[key]
            cur = key
            fields[key] = [m.group(2)]
        elif cur is None:
            raise _fail(f"step {n}: text before the first field")
        elif cur == "action":
            raise _fail(f"step {n}: text after the action line that is not an observation")
        else:
            fields[cur].append(line)
    if "action" not in fields:
        raise _fail(f"step {n}: no action line")
    return {k: "\n".join(v).rstrip("\n") for k, v in fields.items()}


def _check_action(n: int, action: str) -> None:
    m = _TOOL_ACTION.match(action)
    if m:
        try:
            args = json.loads(m.group(2))
        except ValueError as e:
            raise _fail(f"step {n}: action arguments are not JSON") from e
        if not isinstance(args, dict):
            raise _fail(f"step {n}: action arguments are not a JSON object")
        return
    if not _NONE_ACTION.match(action):
        raise _fail(f"step {n}: unrecognised action line")


def _indent(text: str) -> str:
    return text.replace("\n", "\n    ")


def parse_record(instruction: str, reward: float, record: str) -> Episode:
    """Public-view ``Episode`` from one ``episode_record`` text; raises ``ServingRecordError`` on any mismatch."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise _fail("instruction is not a non-empty string")
    if type(reward) not in (int, float) or not 0 <= reward <= 1:
        raise _fail("reward is not a number in [0, 1]")
    if not isinstance(record, str):
        raise _fail("record is not a string")
    head = f"{_HEADER}{instruction}\n\n"
    if not record.startswith(head):
        raise _fail("record does not begin with the instruction")
    tail = "\n" + _score_line(reward)
    if not record.endswith(tail):
        raise _fail("record does not end with the score line for this reward")
    if len(record) - len(tail) < len(head):
        raise _fail("record has no steps")
    lines = record[len(head) : len(record) - len(tail)].split("\n")
    if lines[-1] != "":
        raise _fail("record has no blank line before the score line")
    segs = _split_steps(lines)

    steps: list[Step] = []
    for n, seg in enumerate(segs, 1):
        f = _parse_step(n, seg)
        for key in ("received", "replied", "action", "observation"):
            if any(_SCORE_LINE.match(x) for x in f.get(key, "").split("\n")):
                raise _fail(f"step {n}: stray score line inside {key}")
        action = f["action"]
        _check_action(n, action)
        reply = f.get("replied", "")
        if _THINK.search(reply) or _THINK.search(action):
            raise _fail(f"step {n}: think tag in visible reply or action")
        if "thought" in f:
            reply = ""  # the following delimiter is ambiguous in flat, unescaped records
        if "received" in f:
            if not steps:
                raise _fail("step 1 cannot carry a harness message")
            prev = steps[-1]
            obs = prev.observation + ("\n" if prev.observation else "") + "harness message: " + f["received"]
            steps[-1] = Step(prev.action, obs)
        text = (f"reply: {_indent(reply)}\n" if reply else "") + f"action: {action}"
        steps.append(Step(text, f.get("observation", "")))
    return Episode(instruction, tuple(steps), float(reward))


class ServingBridge:
    """Method-compatible pass-through; see the module docstring for the exact public view."""

    name = "serving_bridge"
    learns = True
    block_size = 12

    def __init__(
        self,
        update_block: Callable[[tuple[Episode, ...]], Any],
        context_for: Callable[[str], str],
    ):
        if not callable(update_block) or not callable(context_for):
            raise TypeError("update_block and context_for must be callable")
        self._update_block = update_block
        self._context_for = context_for

    def setup(self, bundle: Any) -> None:
        """Deliberately ignores the bundle: it is not inspected or retained."""
        return

    def context(self, task: Any, phase: Any, window: Any) -> str:
        """Only ``task.instruction`` is read; ``phase`` and ``window`` are ignored."""
        instruction = task.instruction
        if not isinstance(instruction, str) or not instruction.strip():
            raise TypeError("task.instruction is not a non-empty string")
        text = self._context_for(instruction)
        if not isinstance(text, str):
            raise TypeError("context_for must return str")
        return text

    def update(self, results: Any) -> None:
        """Parse every result (all or nothing), then hand the tuple to ``update_block`` in runner order."""
        results = list(results)
        if not results:
            raise ServingRecordError("update called with no results")
        episodes = tuple(parse_record(r.instruction, r.reward, r.record) for r in results)
        self._update_block(episodes)

    def row_extra(self, task: Any, phase: Any, window: Any) -> dict:
        return {}

    def config(self) -> dict:
        return {"method": self.name, "block_size": self.block_size}
