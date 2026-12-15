import json

import numpy as np
import pytest

from lab.stream_voice import farm
from lab.stream_voice.memory import Reader


def sample():
    return {
        "task_id": "public",
        "difficulty": 3,
        "initial_money": 20,
        "farmland_count": 2,
        "duration_days": 4,
        "available_crops": ["a", "b"],
        "crop_catalog": {
            k: {"seed_price": 10, "maturity_days": 3, "yield_per_harvest": 1, "fruit_price": v}
            for k, v in [("a", 20), ("b", 40)]
        },
        "rules": {},
    }


def test_detached_reader_and_submitted_action():
    task = sample()
    seen = []

    def encode(rows):
        seen.extend(rows)
        return np.array([[1.0, 0.0], [0.0, 1.0]])

    for weight, crop in [([1.0, 0.0], "a"), ([0.0, 1.0], "b")]:
        answer = json.loads(farm.plan(task, Reader(weight, "fixture", 2), encode))
        assert answer["days"][0]["plant"] == [{"crop": crop, "quantity": 2}]
        assert [*answer["days"][0]] == ["day", "harvest", "sell", "buy_seeds", "plant"]
    assert len(seen) == 4 and all(set(r) == {"id", "prompt"} for r in seen)
    with pytest.raises(ValueError):
        farm.plan({**task, "reference_profit": 20}, None, encode)
    with pytest.raises(ValueError):
        farm.plan(task, None, lambda _: np.zeros((1, 1)))


def test_no_automatic_network(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ValueError, match="HF_HUB_OFFLINE"):
        farm.local_encoder()
