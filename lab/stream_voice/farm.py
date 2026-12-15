"""Opt-in adapter for one new public Farm prompt. See STORE.md. No grading, learning, or network calls."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from .memory import Reader

RESULT = Path(__file__).resolve().parents[1] / "experiments/results/2026-12-15-incremental-activation-memory"


def plan(task, reader, encode):
    """encode receives public candidate prompt rows, returns ordered layer-15 vectors, never returns text."""
    from lab.farm_voice import actor

    allowed = {
        "task_id",
        "difficulty",
        "initial_money",
        "farmland_count",
        "duration_days",
        "available_crops",
        "crop_catalog",
        "rules",
    }
    if set(task) != allowed:
        raise ValueError("expected public Farm input only")
    (fork,) = actor.build(task, False)
    rows = actor.questions([fork])
    options = fork["options"]
    if len(rows) < 2:
        return actor.body(task, fork, 0)[0]
    features = encode(rows)
    if len(features) != len(rows):
        raise ValueError("one vector per distinct action required")
    scores = dict(zip([r["id"] for r in rows], reader.score(features), strict=True))
    winner = int(np.argmax([scores[o["id"]] for o in options]))
    return actor.body(task, fork, winner)[0]


def local_encoder():
    # Explicit local opt-in only. Do not silently download weights or change the model revision.
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("set HF_HUB_OFFLINE=1 and cache the pinned weights first")
    from omegaconf import OmegaConf

    from lab.decision_replay.run import REGISTERED, ROOT
    from lab.farm_voice.extract import extract
    from lab.field_views.run import BASE
    from lab.voice_transfer.writer import Engine, frozen_hash
    from platokey.models import load

    spec = OmegaConf.load(ROOT / "configs/models/host_qwen35_9b.yaml").host
    if (spec.name, spec.revision, spec.dtype) != REGISTERED:
        raise ValueError("wrong frozen host")
    host = load(spec)
    if frozen_hash(host) != BASE:
        raise ValueError("weights differ")
    engine = Engine(host)

    def encode(rows):
        return extract(engine, rows)[0][:, 1, 1].float().numpy()

    return encode


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Offline Qwen single-intervention Farm adapter. Supply a public JSON task on stdin."
    )
    parser.add_argument("--reader", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("set HF_HUB_OFFLINE=1")
    from .run import ENCODER

    reader = Reader.load(args.reader, ENCODER)
    task = json.load(sys.stdin)
    print(plan(task, reader, local_encoder()))


if __name__ == "__main__":
    main()
