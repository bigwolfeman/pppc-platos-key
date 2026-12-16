import numpy as np
import pytest

from lab.active_voice import offline, split
from lab.voice_transfer.prepare import read


def test_disjoint_split():
    first = read(split.HERE.parent / "latent_dynamics/split.json")
    second = read(split.HERE / "split.json")
    values = [k for x in (first, second) for group in x.values() for v in group.values() for _, k in v]
    assert len(values) == len(set(values))
    assert len(second["trial"]["train"]) == 2048 and len(second["trial"]["hard"]) == 512


def test_regenerate_when_pinned_data_installed():
    c = split.data.cohort
    if (
        not (c.farm.UPSTREAM / "benches/farm/crop_data.json").exists()
        or not (c.ROOT / "ignored/experiment-artifacts/field-cb785bc/official.json").exists()
    ):
        pytest.skip("requires pinned Farm catalog and official manifest")
    assert split.allocate() == (read(split.HERE.parent / "latent_dynamics/split.json"), read(split.HERE / "split.json"))


def test_whole_stream_estimates():
    rows = []
    for i in range(512):
        picks = {k: [0, 0] for k in [*offline.KEYS, "rate"]}
        picks["qwen_normalized__qwen"][1] = int(i < 256)
        rows.append(
            {
                "d": 5,
                "id": str(i),
                "stream": i // 16,
                "outcomes": [{"score": x, "profit": x, "success": bool(x), "status": "completed"} for x in [0, 1]],
                "picks": picks,
            }
        )
    report = offline.compare(rows)
    r = report["8"]["contrasts"]["qwen_normalized__qwen-vs-uniform__qwen"]
    assert r["mean"] == 0.5 and r["better"] == 256 and r["worse"] == 0
    vals = np.random.default_rng(0).choice([1] * 16 + [0] * 16, (10000, 32))
    assert np.allclose(np.percentile(vals.mean(1), [2.5, 97.5]), r["ci"])
    assert report["4"]["contrasts"]["qwen_normalized__qwen-vs-uniform__qwen"]["tie"] == 512
    with pytest.raises(ValueError):
        offline.compare(rows[:-1])
