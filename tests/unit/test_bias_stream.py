import numpy as np

from lab.bias_stream import build, core, score
from lab.decision_replay.scorer import digest
from lab.voice_transfer.prepare import read


def test_mappings():
    data, bank = build.generate(True, None)
    assert digest(bank) == read(build.HERE / "lock.json")["smoke"]["bank"]
    t = score.labels(data["practice"], 0, True)
    assert np.array_equal(t[:4], t[4:8]) and np.array_equal(t[8:12], t[12:])
    assert np.array_equal(np.bincount(t[8]), [20, 4, 4, 4])
    assert np.all((t[1] - t[0]) % 4 == 1)


def test_summary_axis():
    n = len(core.NAMES)
    hits = np.zeros((2, 2, n, 16, 32), bool)
    hits[:, :, 1, :4] = True
    learnt = np.zeros((2, n, 16, 32), bool)
    learnt[:, 1, :4, :8] = True
    r = score.report(hits, learnt, (8, 32))
    eff = r["results"]["balanced"]["32"]["effects"]["eps1_zero-eps1"]
    assert (
        eff["wins"] == 256
        and eff["practice"]["mean"] == 0.25
        and eff["ci"] == [1.0, 1.0]
        and r["interaction"]["mean"] == 1
    )
