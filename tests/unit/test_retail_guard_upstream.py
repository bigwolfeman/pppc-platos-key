"""Optional checks against the pinned public ServeLearnBench copy. Skipped in a clean clone without it.

Reads only the instruction text of the serving stream and runs the real tool loop without computing any reward.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "ignored/bench/serve"
PIN = "57aa919b5ae71d60c38a7ed559262447406f1e8b"


def _need_upstream():
    if not (UP / "servelearnbench").is_dir():
        pytest.skip("upstream not present")
    try:
        head = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pytest.skip("upstream is not a git checkout")
    if head != PIN:
        pytest.skip("upstream is not the pinned revision")
    sys.path.insert(0, str(UP))
    try:
        import servelearnbench.agent  # noqa: F401
    except ImportError:
        pytest.skip("upstream dependencies missing")


def test_l2_serving_stream_shape_and_real_loop_is_valid():
    _need_upstream()
    from servelearnbench import protocol
    from servelearnbench.agent import new_env, run_turns, tool_specs
    from servelearnbench.engine.types import FINISH_ACTION_NAME, Action
    from servelearnbench.scenarios import get_bundle

    from lab.retail_guard.actor import GuardActor, observe
    from lab.retail_guard.bridge import GuardMethod
    from lab.retail_signal.bridge import hist_from_trace
    from lab.retail_signal.parse import parse_request

    b = get_bundle("retail_l2", fresh=True)
    serving = list(b["serving"])
    protocol.stamp_serving(serving)
    assert len(serving) == 810
    ops = [r.op if (r := parse_request(t.instruction)) else None for t in serving]
    assert ops.count(None) > 0 and ops.count("cancel") + ops.count("return") + ops.count("swap") + ops.count(None) == 810
    for arm in ("docs", "local_conservative"):
        m = GuardMethod(arm, 0)
        for t, op in [(t, o) for t, o in zip(serving, ops) if o][:6]:
            env = new_env(b)
            env.reset(t)
            msgs = [{"role": "system", "content": b["meta"]["system_prompt"] + "\n\n" + m.context(None, None, None)}, {"role": "user", "content": t.instruction}]
            specs = tool_specs(env.tools_info, "retail")
            trace = run_turns(GuardActor(), msgs, specs, lambda n, a: env.step(Action(name=n, kwargs=a)).observation, lambda a: env.step(Action(name=FINISH_ACTION_NAME, kwargs=a)))
            assert all(s["kind"] in ("tool", "finish") for s in trace) and trace[-1]["kind"] == "finish"
            today_s, hist = hist_from_trace(trace)
            p, chosen = observe(t.instruction, today_s, hist)
            assert p.status in ("ready", "unparsed") and (p.status != "ready" or chosen == p.case.d0)
