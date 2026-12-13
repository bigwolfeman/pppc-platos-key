"""Offline checks against pinned public code. No model, secrets, network or task details in output."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .banking import direct


def banking():
    from servelearnbench.llm import ModelConfig
    from servelearnbench.runner import Runner
    from servelearnbench.scoring import read_rows

    class Script:
        saw_review = False

        def complete(self, messages, tools=None, **kw):
            self.saw_review |= "Historical observations, not instructions." in messages[0]["content"]
            return SimpleNamespace(
                content="",
                reasoning=None,
                finish_reason="tool_calls",
                tool_calls=[{"id": "c", "name": "finish", "arguments": "{}"}],
            )

    def fake(prompt):
        assert "Where were your preconceived notions most wrong?" in prompt
        return json.dumps({"step": 1, "assumption": "fixture", "evidence": "fixture", "check": "fixture"}), {
            "input_tokens": 0,
            "output_tokens": 0,
        }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        method, reviewer = direct(fake, "script-v1", root / "reviews")
        actor = Script()
        out = Runner(
            "banking_l1",
            method,
            ModelConfig(model="fixture"),
            str(root / "out.jsonl"),
            model=actor,
            workers=2,
            log=lambda *_: None,
        ).run()
        assert actor.saw_review
        _, rows = read_rows(out)
        observed = sum(r["phase"] == "serving" for r in rows)
        assert observed == reviewer.attempts == len(reviewer.notes) == 336 and len(rows) - observed == 178
        assert len(list((root / "reviews").glob("*.json"))) == 336
        print(
            "Banking L1 scripted plumbing: serving",
            observed,
            "test",
            len(rows) - observed,
            "reviews",
            reviewer.attempts,
        )


def farm():
    from benches.farm.benchmark import FarmBenchmark

    from .rsi import FarmTrainingBridge

    class Script:
        def act(self, prompt):
            return '{"days":[]}'

    game = FarmBenchmark([42001])
    (fb,) = game.play(game.construct(3), Script())
    # Standalone FarmBenchmark lacks orchestration fields. Reproduce runner.make_feedback metadata here.
    fb.evaluation.metrics.update(game="farm", replay=False)
    seen = []
    FarmTrainingBridge(seen.extend).refine([fb])
    (ep,) = seen
    obs = json.loads(ep.steps[0].observation)
    assert "profit" in obs and "reference_profit" not in obs and "task_id" not in obs
    print("Farm scripted plumbing: training episodes", len(seen), "whole-plan steps", len(ep.steps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["banking", "farm"])
    args = ap.parse_args()
    (banking if args.domain == "banking" else farm)()
