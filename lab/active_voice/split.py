"""Disjoint catalog identities shared by two separate preregistrations. No new task is executed here."""

from pathlib import Path

from lab.committee import data
from lab.voice_transfer.prepare import read

HERE = Path(__file__).parent


def allocate():
    prior = [read(p / "split.json") for p in (data.HERE, HERE.parent / "close_call")]
    excluded = {k for study in prior for m in study.values() for g in m.values() for _, k in g}
    # Reserve exact counts; the earlier allocation helper uses 24 streams, so request a safe whole number.
    blocks = [("train", 3, 9600000, 48, 107), ("standard", 3, 9700000, 4, 6), ("hard", 5, 9800000, 8, 32)]
    raw = data.allocate(blocks, excluded)
    dynamics = {}
    active = {}
    for mode in ("smoke", "trial"):
        a, b, c = (16, 4, 4) if mode == "smoke" else (512, 128, 256)
        d, e = (32, 4) if mode == "smoke" else (2048, 512)
        dynamics[mode] = {
            "train": raw[mode]["train"][:a],
            "standard": raw[mode]["standard"][:b],
            "hard": raw[mode]["hard"][:c],
        }
        active[mode] = {"train": raw[mode]["train"][a : a + d], "hard": raw[mode]["hard"][c : c + e]}
        assert len(active[mode]["train"]) == d and len(active[mode]["hard"]) == e
    return dynamics, active
