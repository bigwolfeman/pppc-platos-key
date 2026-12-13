"""Banking L1 method factories. Use upstream runner; no benchmark calls at import. See PROTOCOL.md."""

from __future__ import annotations

from .review import WholeEpisode
from .serve import ServingBridge


def direct(ask, version, journal):
    """Return a fresh benchmark method plus its auditable reviewer. ask returns (text, token accounting)."""
    learner = WholeEpisode(ask, version, journal)

    class Direct(ServingBridge):
        name = "pppc_whole_episode"

        def config(self):
            return {**super().config(), "reviewer": version}

    return Direct(learner.update, learner.context), learner


def scored(host, method):
    from .localize import SpanSelector

    selector = SpanSelector(host, method)

    def update(block):
        for ep, step in zip(block, selector.select(block), strict=True):
            if step is not None:
                bank.notes.append((ep, {"step": step}))
        bank.attempts += len(block)

    class Select(ServingBridge):
        name = "pppc_" + method

        def config(self):
            return {**super().config(), "host": host.pin(), "limit": selector.limit}

    from .review import Cards

    bank = Cards()
    return Select(update, bank.context), selector


def same_model(config, version, journal):
    """Pass the same pinned ModelConfig as the actor. Only constructing the caller starts no jobs.

    Use a new journal per run. Review calls are additional to the official acting budget.
    """
    from servelearnbench import llm

    instance = llm.LLM(config)

    def ask(prompt):
        llm.usage_reset()
        result = instance.complete([{"role": "user", "content": prompt}])
        usage = llm.agent_usage()
        if usage["calls"] < 1 or usage["input"] < 1:
            raise ValueError("review token counts unavailable")
        return result.content, {
            "input_tokens": usage["input"],
            "output_tokens": usage["output"],
            "calls": usage["calls"],
        }

    return direct(ask, version, journal)
