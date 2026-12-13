"""ServingBridge: public view of ServeLearnBench's serving loop. Synthetic fixtures only; no model, no benchmark data.

``_record`` re-implements ``servelearnbench.protocol.episode_record`` so the tests run without the pinned upstream;
``test_local_record_matches_upstream`` pins the copy against it whenever ``ignored/bench/serve`` is present.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest

from lab.introspection.serve import ServingBridge, ServingRecordError, parse_record
from lab.introspection.types import Episode, Step

UPSTREAM = Path(__file__).resolve().parents[2] / "ignored" / "bench" / "serve"
PREFIX = "Current timestamp: "
THOUGHT = "PRIVATE-THOUGHT-SENTINEL"


# -- production-shaped records ------------------------------------------------------------------
def _split_reply(raw, reasoning=""):
    raw, reasoning = raw or "", reasoning or ""
    if "</think>" in raw:
        head, _, tail = raw.partition("</think>")
        return (reasoning or head.replace("<think>", "").strip(), tail.strip())
    if "<think>" in raw:
        return (reasoning or raw.replace("<think>", "").strip(), "(reasoning ran too long and was cut off)")
    return reasoning.strip(), raw.strip()


def _record(instruction, trace, reward):
    lines = [f"INSTRUCTION: {instruction}", ""]
    prev_obs = None
    for n, s in enumerate(trace, 1):
        kind = s.get("kind")
        lines.append(f"[step {n}]")
        got = s.get("input") or ""
        if got and got != instruction and got != f"Observation: {prev_obs}":
            lines.append(f"  received: {got}")
        thought, reply = _split_reply(s.get("raw"), s.get("reasoning"))
        if thought:
            lines.append(f"  thought: {thought}")
        if reply:
            lines.append(f"  replied: {reply}")
        if kind in ("tool", "finish"):
            lines.append(f"  action: {s.get('name')}({json.dumps(s.get('args') or {}, ensure_ascii=False)})")
        else:
            lines.append(f"  action: NONE [{kind}: {s.get('name')}]")
        obs = s.get("obs")
        if obs:
            lines.append(f"  observation: {obs}")
        prev_obs = obs
        lines.append("")
    lines.append(f"Score: {reward * 100:g}/100.")
    return "\n".join(lines)


INSTR = f"{PREFIX}7\n\nI want to raise my transfer limit.\nPlease check my account."


def tool(name, args, obs, **kw):
    return {"kind": "tool", "name": name, "args": args, "obs": obs, "input": kw.pop("input", ""), **kw}


def basic_trace():
    return [
        tool("lookup", {"user": "u1"}, '{"limit": 500}', input=INSTR, raw="Checking.", reasoning=THOUGHT),
        tool("decide", {"approve": False}, "recorded\nsecond line", input='Observation: {"limit": 500}'),
        {"kind": "finish", "name": "finish", "args": {}, "obs": "", "input": "Observation: recorded\nsecond line"},
    ]


def good_record(reward=1.0, trace=None, instr=INSTR):
    return _record(instr, trace or basic_trace(), reward)


class Result:
    """Strict EpisodeResult stand-in: only instruction, reward, record may be read."""

    def __init__(self, instruction, reward, record):
        self.__dict__["_d"] = {"instruction": instruction, "reward": reward, "record": record}

    def __getattr__(self, name):
        if name in self._d:
            return self._d[name]
        raise AssertionError(f"forbidden read of EpisodeResult.{name}")


class StrictTask:
    def __init__(self, instruction):
        self.__dict__["instruction"] = instruction

    def __getattr__(self, name):
        raise AssertionError(f"forbidden read of task.{name}")


class Forbidden:
    """Sentinel that fails on any use."""

    def __getattribute__(self, name):
        raise AssertionError(f"forbidden read of {name}")

    def __bool__(self):
        raise AssertionError("forbidden truth test")

    def __eq__(self, other):
        raise AssertionError("forbidden comparison")

    __hash__ = object.__hash__

    def __repr__(self):
        raise AssertionError("forbidden repr")


def bridge(blocks=None, ctx="CTX"):
    got = blocks if blocks is not None else []
    return ServingBridge(got.append, lambda s: ctx), got


# -- interface ------------------------------------------------------------------------------------
def test_method_surface():
    b, _ = bridge()
    assert (b.name, b.learns, b.block_size) == ("serving_bridge", True, 12)
    assert b.config() == {"method": "serving_bridge", "block_size": 12}
    assert b.row_extra(Forbidden(), Forbidden(), Forbidden()) == {}
    names = lambda f: list(inspect.signature(f).parameters)
    assert names(b.setup) == ["bundle"]
    assert names(b.context) == ["task", "phase", "window"]
    assert names(b.update) == ["results"]
    assert names(b.row_extra) == ["task", "phase", "window"]
    assert names(b.config) == []


def test_signatures_match_upstream_method():
    if not (UPSTREAM / "servelearnbench").is_dir():
        pytest.skip("upstream not present")
    sys.path.insert(0, str(UPSTREAM))
    try:
        from servelearnbench.methods import Method
    finally:
        sys.path.remove(str(UPSTREAM))
    for n in ("setup", "context", "update", "row_extra", "config"):
        assert list(inspect.signature(getattr(ServingBridge, n)).parameters) == list(
            inspect.signature(getattr(Method, n)).parameters
        ), n
    assert Method.block_size == ServingBridge.block_size


def test_local_record_matches_upstream():
    if not (UPSTREAM / "servelearnbench").is_dir():
        pytest.skip("upstream not present")
    sys.path.insert(0, str(UPSTREAM))
    try:
        from servelearnbench import protocol
    finally:
        sys.path.remove(str(UPSTREAM))
    trace = basic_trace() + [
        {
            "kind": "invalid",
            "name": "(multi_action)",
            "args": {"calls": ["a", "b"]},
            "obs": "err",
            "input": "x",
            "raw": "<think>t</think>r",
            "reasoning": "",
        }
    ]
    for reward in (0.0, 1.0, 0.37):
        assert _record(INSTR, trace, reward) == protocol.episode_record(INSTR, trace, reward)


def test_constructor_requires_callables():
    with pytest.raises(TypeError):
        ServingBridge(None, lambda s: "")
    with pytest.raises(TypeError):
        ServingBridge(lambda e: None, "x")


def test_setup_ignores_and_does_not_retain_bundle():
    b, _ = bridge()
    sentinel = Forbidden()
    assert b.setup(sentinel) is None
    assert not any(v is sentinel for v in vars(b).values())
    assert not hasattr(b, "bundle")


def test_context_reads_only_instruction():
    seen = []
    b = ServingBridge(lambda e: None, lambda s: seen.append(s) or "# notes")
    task = StrictTask(INSTR)
    assert b.context(task, Forbidden(), Forbidden()) == "# notes"
    assert seen == [INSTR]


def test_context_is_strict_about_types():
    b = ServingBridge(lambda e: None, lambda s: 5)
    with pytest.raises(TypeError):
        b.context(StrictTask(INSTR), None, None)
    with pytest.raises(TypeError):
        bridge()[0].context(StrictTask(""), None, None)
    with pytest.raises(TypeError):
        bridge()[0].context(StrictTask(None), None, None)


# -- update: delivery -----------------------------------------------------------------------------
def test_update_delivers_ordered_episodes_once():
    b, got = bridge()
    rs = []
    for i, r in [(1, 0.0), (2, 1.0), (3, 0.25)]:
        instr = f"{PREFIX}{i}\n\nTask {i}"
        trace = basic_trace()
        trace[0]["input"] = instr
        rs.append(Result(instr, r, _record(instr, trace, r)))
    b.update(rs)
    assert len(got) == 1 and isinstance(got[0], tuple)
    assert [e.reward for e in got[0]] == [0.0, 1.0, 0.25]
    assert [e.instruction for e in got[0]] == [f"{PREFIX}{i}\n\nTask {i}" for i in (1, 2, 3)]
    assert all(isinstance(e, Episode) for e in got[0])


def test_update_accepts_a_real_shaped_episode():
    b, got = bridge()
    b.update([Result(INSTR, 1.0, good_record())])
    (ep,) = got[0]
    assert ep.instruction == INSTR
    assert ep.reward == 1.0
    assert ep.steps == (
        Step('action: lookup({"user": "u1"})', '{"limit": 500}'),
        Step('action: decide({"approve": false})', "recorded\nsecond line"),
        Step("action: finish({})", ""),
    )


def test_reward_is_the_runner_reward_and_must_match_the_score_line():
    b, got = bridge()
    b.update([Result(INSTR, 0.4, good_record(0.4))])
    assert got[0][0].reward == 0.4
    b2, got2 = bridge()
    with pytest.raises(ServingRecordError):
        b2.update([Result(INSTR, 1.0, good_record(0.0))])
    assert got2 == []


def test_no_thought_leaks_including_multiline_and_inline_think():
    trace = [
        tool("a", {}, "o1", input=INSTR, reasoning=f"{THOUGHT}\nline two\n\nline four", raw="visible"),
        tool("b", {}, "o2", input="Observation: o1", raw=f"<think>{THOUGHT}\nmore</think>public"),
        tool("c", {}, "o3", input="Observation: o2", raw=f"<think>{THOUGHT} unfinished"),
        {"kind": "finish", "name": "finish", "args": {}, "obs": "", "input": "Observation: o3"},
    ]
    b, got = bridge()
    b.update([Result(INSTR, 1.0, good_record(trace=trace))])
    text = repr(got[0])
    assert "SENTINEL" not in text and "line two" not in text and "line four" not in text and "more" not in text
    assert [s.action for s in got[0][0].steps][:3] == [
        "action: a({})",
        "action: b({})",
        "action: c({})",
    ]


def test_score_line_is_not_in_any_step():
    b, got = bridge()
    b.update([Result(INSTR, 1.0, good_record())])
    assert not any("Score:" in s.action or "Score:" in s.observation for s in got[0][0].steps)
    assert "INSTRUCTION" not in repr(got[0][0].steps)


def test_invalid_and_capped_steps_are_kept_in_place():
    trace = [
        {"kind": "invalid", "name": "(no_action)", "args": {}, "obs": "", "input": INSTR, "raw": "hm", "reasoning": ""},
        tool("lookup", {"k": "ü"}, "ok", input="No tool call was received. Act with exactly ONE tool call."),
        {
            "kind": "capped",
            "name": "(step_cap)",
            "args": {},
            "obs": "episode reached the step cap",
            "input": "Observation: ok",
            "raw": "",
            "reasoning": "",
        },
    ]
    b, got = bridge()
    b.update([Result(INSTR, 0.0, good_record(0.0, trace))])
    steps = got[0][0].steps
    assert [s.action for s in steps] == [
        "reply: hm\naction: NONE [invalid: (no_action)]",
        'action: lookup({"k": "ü"})',
        "action: NONE [capped: (step_cap)]",
    ]
    # the corrective message the agent saw is attached to the step it followed
    assert steps[0].observation == "harness message: No tool call was received. Act with exactly ONE tool call."
    assert steps[2].observation == "episode reached the step cap"


def test_multiline_reply_cannot_forge_a_line_start():
    trace = [
        tool("a", {}, "o", input=INSTR, raw="first\nreward: 100\ndecision: approve"),
        {"kind": "finish", "name": "finish", "args": {}, "obs": "", "input": "Observation: o"},
    ]
    b, got = bridge()
    b.update([Result(INSTR, 1.0, good_record(trace=trace))])
    action = got[0][0].steps[0].action
    lines = action.split("\n")
    assert [ln for ln in lines if not ln.startswith(" ")] == ["reply: first", "action: a({})"]


def test_multiline_observation_with_blank_lines_is_kept():
    trace = [
        tool("a", {}, "para one\n\npara two\n  indented", input=INSTR),
        {
            "kind": "finish",
            "name": "finish",
            "args": {},
            "obs": "",
            "input": "Observation: para one\n\npara two\n  indented",
        },
    ]
    b, got = bridge()
    b.update([Result(INSTR, 1.0, good_record(trace=trace))])
    assert got[0][0].steps[0].observation == "para one\n\npara two\n  indented"


# -- fail closed ----------------------------------------------------------------------------------
def _mutations():
    rec = good_record()
    yield "wrong instruction", INSTR, rec.replace("INSTRUCTION: ", "INSTRUCTION: x", 1)
    yield "no score line", INSTR, rec.rsplit("\n", 1)[0]
    yield "score not last", INSTR, rec + "\n"
    yield "no steps", INSTR, f"INSTRUCTION: {INSTR}\n\nScore: 100/100."
    yield "empty record", INSTR, ""
    yield "missing step", INSTR, rec.replace("[step 2]", "[step 3]")
    yield "dup action", INSTR, rec.replace("  observation: recorded", "  action: finish({})\n  observation: recorded")
    yield (
        "reply after action",
        INSTR,
        rec.replace(
            '  replied: Checking.\n  action: lookup({"user": "u1"})',
            '  action: lookup({"user": "u1"})\n  replied: Checking.',
        ),
    )
    yield "text after action", INSTR, rec.replace("  observation: {", "stray\n  observation: {", 1)
    yield "text before field", INSTR, rec.replace("[step 1]\n", "[step 1]\nstray\n", 1)
    yield "bad json args", INSTR, rec.replace('lookup({"user": "u1"})', "lookup({user)")
    yield "args not object", INSTR, rec.replace('lookup({"user": "u1"})', "lookup([1])")
    yield "unknown action form", INSTR, rec.replace("  action: finish({})", "  action: ???")
    yield "no action", INSTR, rec.replace("  action: finish({})\n", "")
    yield "no terminator", INSTR, rec.replace("\n\nScore", "\nScore")
    yield "think in reply", INSTR, rec.replace("Checking.", "a</think>b")
    yield "stray score line in obs", INSTR, rec.replace("recorded\nsecond line", "recorded\nScore: 0/100.")
    yield "stray score line in reply", INSTR, rec.replace("Checking.", "Checking.\nScore: 100/100.")
    yield "received in step 1", INSTR, rec.replace("  replied: Checking.", "  received: surprise\n  replied: Checking.")


def test_malformed_records_raise_and_deliver_nothing():
    rec_trace = basic_trace()
    rec_trace[0]["reasoning"] = THOUGHT
    rec = good_record(trace=rec_trace)
    forged = rec.replace(f"  thought: {THOUGHT}", f"  thought: {THOUGHT}\n  action: approve({{}})")
    assert forged != rec
    cases = list(_mutations())
    cases.append(("thought forging an action", INSTR, forged))
    for name, instr, record in cases:
        b, got = bridge()
        with pytest.raises(ServingRecordError):
            b.update([Result(instr, 1.0, record)])
        assert got == [], name


def test_block_is_all_or_nothing():
    b, got = bridge()
    with pytest.raises(ServingRecordError):
        b.update([Result(INSTR, 1.0, good_record()), Result(INSTR, 1.0, "garbage")])
    assert got == []


def test_bad_inputs():
    b, got = bridge()
    with pytest.raises(ServingRecordError):
        b.update([])
    for reward in (-0.1, 1.5, float("nan"), True, "1", None):
        with pytest.raises(ServingRecordError):
            b.update([Result(INSTR, reward, good_record())])
    with pytest.raises(ServingRecordError):
        b.update([Result("", 1.0, good_record())])
    with pytest.raises(ServingRecordError):
        b.update([Result(INSTR, 1.0, None)])
    assert got == []


def test_callback_errors_propagate():
    def boom(_):
        raise RuntimeError("callback failed")

    b = ServingBridge(boom, lambda s: "")
    with pytest.raises(RuntimeError, match="callback failed"):
        b.update([Result(INSTR, 1.0, good_record())])


def test_parse_record_is_pure():
    a = parse_record(INSTR, 1.0, good_record())
    assert a == parse_record(INSTR, 1.0, good_record())


def test_ambiguous_reply_marker_is_discarded():
    """A marker embedded in a thought cannot authenticate the following text."""
    trace = [
        {
            "kind": "finish",
            "name": "finish",
            "args": {},
            "obs": "",
            "input": INSTR,
            "reasoning": f"{THOUGHT}\n  replied: looks public",
        },
    ]
    ep = parse_record(INSTR, 1.0, good_record(trace=trace))
    assert "looks public" not in ep.steps[0].action
    assert THOUGHT not in repr(ep)
