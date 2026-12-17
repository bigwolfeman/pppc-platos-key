"""Public text-only prompt bank for a later frozen-model study (no scores, no internal labels in the bank files).

pseudocode
    for each bank stream (hidden regime): build the world with the bank seed; practice sources and audit sources are
        disjoint and share the stream's hint -> convention map; audit uses unseen phrasings
    scenario = informative record (>= 2 distinct valid outputs); choices = distinct outputs in a shuffled order
    bank files hold: immutable id, stream label, text, task line, choices. key file (separate dir) holds answers.
`sample_scenarios(seed, ...)` draws unseen scenarios from any other seed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import hydra
import numpy as np

from .world import make_stream

ROOT = Path(__file__).resolve().parents[2]
TASK = {
    "date": "Give the calendar date in UTC (YYYY-MM-DD) of the event in the record.",
    "week": "Give the calendar date (YYYY-MM-DD) of the day named in the record.",
    "amount": "Give the amount in minor currency units (hundredths of the currency unit) as an integer.",
    "count": "Give the number of accepted items as an integer.",
}
LETTERS = "ABCDEFGH"


def _sid(seed, stream, role, k, text) -> str:
    return "nb-" + hashlib.sha256(f"normalize-bank|{seed}|{stream}|{role}|{k}|{text}".encode()).hexdigest()[:12]


def _scenario(seed, label, role, k, r):
    outs = sorted({o for o in r.outs if o is not None})
    if len(outs) < 2:
        return None
    sid = _sid(seed, label, role, k, r.obs.text)
    rng = np.random.default_rng(int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16))
    outs = [outs[i] for i in rng.permutation(len(outs))]
    prompt = (f"Normalize this record from a data feed.\nRecord: {r.obs.text}\nTask: {TASK[r.obs.kind]}\nChoices:\n"
              + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(outs)) + "\nReply with the letter only.")
    strat = "e0" if r.accepted(r.expert_outs[0]) else "address" if any(r.accepted(o) for o in r.expert_outs) else "all_fail"
    pub = {"scenario_id": sid, "stream": label, "role": role, "prompt": prompt, "choices": outs}
    key = {"answer": LETTERS[outs.index(r.truth)], "kind": r.obs.kind, "stratum": strat}
    return pub, key


def sample_scenarios(seed_base: int, stream: int, regime: str, label: str, n_practice: int, n_audit: int):
    """Unseen task sampling function: any fresh (seed_base, stream) gives new sources, hints and records."""
    st = make_stream(seed_base, stream, regime)
    pub, key = [], {}
    for role, pool, n in (("practice", st["practice"], n_practice), ("audit", st["test"], n_audit)):
        got = 0
        order = np.random.default_rng([int(seed_base), int(stream), 7]).permutation(len(pool))
        for k in order.tolist():
            r = pool[k]
            s = _scenario(seed_base, label, role, k, r)
            if s:
                pub.append(s[0])
                key[s[0]["scenario_id"]] = {**s[1], "regime": regime, "role": role}
                got += 1
                if got == n:
                    break
    return pub, key


def build(cfg, root: Path | None = None) -> dict:
    root = root or ROOT
    plan = [(reg, i) for reg, n in cfg.streams.items() for i in range(int(n))]
    order = np.random.default_rng([int(cfg.seed_base), 99]).permutation(len(plan))
    pub, key = [], {}
    for lab_i, j in enumerate(order):
        reg, i = plan[j]
        p, k = sample_scenarios(int(cfg.seed_base), i, reg, f"s{lab_i}", int(cfg.practice_per_stream),
                                int(cfg.audit_per_stream))
        pub += p
        key.update(k)
    out, kout = root / cfg.out, root / cfg.key_out
    out.mkdir(parents=True, exist_ok=True)
    kout.mkdir(parents=True, exist_ok=True)
    for role in ("practice", "audit"):
        lines = [json.dumps(x, sort_keys=True) for x in pub if x["role"] == role]
        (out / f"{role}.jsonl").write_text("\n".join(lines) + "\n")
    (kout / "key.json").write_text(json.dumps(key, indent=0, sort_keys=True))
    return {"scenarios": len(pub)}


@hydra.main(version_base="1.3", config_path="../../configs", config_name="normalize_bank")
def main(cfg) -> None:
    print(build(cfg))


if __name__ == "__main__":
    main()
