"""Method bridge for the four Retail L2 arms (duck-types ``servelearnbench.methods.Method``).

Same information rules as the L1 bridge: ``update`` reads only ``EpisodeResult.instruction``, ``.reward`` and ``.record``;
the training example is rebuilt from the public record (tool replies and the action actually issued). ``context``
ignores task, phase and window. Unsupported episodes (outside the actor's single-operation shapes) are counted and never
trained on.
"""

from __future__ import annotations

from pathlib import Path

from lab.introspection.serve import parse_record
from lab.retail_signal.actor import HEADER
from lab.retail_signal.bridge import dump, fingerprint, hist_from_steps, view_of

from .actor import observe
from .reader import ARMS, GuardReader


class GuardMethod:
    block_size = 12

    def __init__(self, arm: str, seed: int = 0, archive: str | Path | None = None):
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm, self.seed = arm, seed
        self.name = f"retail_guard_{arm}"
        self.learns = arm != "docs"
        spec = ARMS[arm]
        self.reader = None if spec is None else GuardReader(spec[0], seed, kappa=spec[1])
        self.seen = 0
        self.untrained = 0
        self.preq = []  # (op, documented_agrees, p_chosen, reward) before each block's update
        self.blocks = []
        self.archive = Path(archive) if archive else None
        self.state = self.pack()

    def pack(self) -> str:
        return dump({"arm": "docs"}) if self.reader is None else self.reader.dump()

    def setup(self, bundle) -> None:
        if self.seen:
            raise RuntimeError("each run needs an empty memory")

    def config(self) -> dict:
        return {"method": self.name, "block_size": self.block_size, "arm": self.arm, "seed": self.seed, "actor": "retail-guard-v1"}

    def context(self, task, phase, window) -> str:
        return HEADER.lstrip("\n") + self.state

    def row_extra(self, task, phase, window) -> dict:
        return {"snapshot": fingerprint(self.state)}

    def update(self, results) -> None:
        results = list(results)
        if not self.learns or not 1 <= len(results) <= self.block_size:
            raise ValueError("bad update")
        before = fingerprint(self.state)
        frozen = self.reader
        batch, rows = [], []
        for r in results:
            ep = parse_record(r.instruction, r.reward, r.record)
            if ep.reward not in (0, 1):
                raise ValueError("not binary")
            today_s, hist = hist_from_steps(ep.steps)
            p, chosen = observe(r.instruction, today_s, hist)
            self.seen += 1
            if p.status != "ready" or chosen is None or chosen not in p.case.cands:
                self.untrained += 1
                continue
            prob = frozen.prob(p.case, chosen, p.key)
            self.preq.append((p.case.op, int(chosen == p.case.d0), prob, int(ep.reward)))
            batch.append((p.case, chosen, int(ep.reward), p.key))
            if self.archive:
                v = view_of(r.instruction, hist, p)
                v.update(chosen=chosen, p_chosen=round(prob, 6), reward=int(ep.reward), snapshot=before)
                rows.append(v)
        rd = GuardReader(self.reader.arm, self.reader.seed, self.reader.w, self.reader.n, self.reader.kappa)
        for case, chosen, rew, key in batch:
            rd.update(case, chosen, rew, key)
        self.reader = GuardReader.load(rd.dump())  # the portable form is the state, bit for bit
        self.state = self.pack()
        if rows:
            with self.archive.open("a") as f:
                f.write("".join(dump(v) + "\n" for v in rows))
        self.blocks.append({"end": self.seen, "size": len(results), "trained": len(batch), "before": before, "after": fingerprint(self.state), "bytes": len(self.state)})
