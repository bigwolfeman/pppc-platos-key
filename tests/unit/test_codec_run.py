import numpy as np
import pytest

from lab.codec_choice import corpus, run, tools
from lab.voice_transfer.prepare import read


@pytest.mark.parametrize(
    "rel,role",
    [
        ("Python-3.12.8/Lib/test/test_math.py", "cpython/python"),
        ("Python-3.12.8/Lib/math.py", "practice"),
        ("Python-3.12.8/Doc/library/a.rst", "cpython/docs"),
        ("Django-5.1.4/django/a/b.py", "django/python"),
        ("Django-5.1.4/docs/a.txt", "django/docs"),
    ],
)
def test_classify(rel, role):
    assert corpus.classify(rel)[0] == role


def test_no_execution_at_prediction(tmp_path, monkeypatch):
    rows, bank, counts = corpus.prepare(tmp_path, True)
    for phase in ("calibrate", "practice", "choose"):
        (tmp_path / phase).mkdir()
    base = run.calibrate(tmp_path / "calibrate", rows, bank, counts)
    training = run.practice(tmp_path / "practice", rows, bank, base)

    def stop(*args):
        raise AssertionError("codec executed at choice time")

    monkeypatch.setattr(tools, "pack", stop)
    result = run.choose(tmp_path / "choose", rows, bank, base, training)
    assert result["n"] == 32
    expected = {r["id"] for r in rows if "/" in r["role"]}
    assert {r["id"] for r in read(tmp_path / "choose/choices.json")} == expected
    assert set(read(tmp_path / "calibrate/assignments.json")).isdisjoint(expected)


def test_no_label_and_direct_ridge(tmp_path):
    rows, bank, counts = corpus.prepare(tmp_path, True)
    for phase in ("calibrate", "practice"):
        (tmp_path / phase).mkdir()
    base = run.calibrate(tmp_path / "calibrate", rows, bank, counts)
    run.practice(tmp_path / "practice", rows, bank, base)
    paid = read(tmp_path / "practice/practice.json")
    assigned = read(tmp_path / "calibrate/assignments.json")
    for arm in run.KINDS:
        x = []
        y = []
        for row in paid:
            h = row["id"]
            a, u, b = assigned[h]
            t = b if arm == "runner" else u
            assert set(map(int, row["sizes"])) == {a, u, b} and a != t
            v = tools.features(bank[h], run.KINDS[arm])
            x.append(v[t] - v[a])
            y.append((row["sizes"][str(a)] - row["sizes"][str(t)]) / row["n"])
        X = np.stack(x)
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * np.mean((X**2).sum(1)), X.T @ np.array(y))
        np.testing.assert_allclose(
            run.Reader.load(tmp_path / "practice" / (arm + ".npz"), run.fingerprint(run.KINDS[arm])).w,
            -w if arm == "inverted" else w,
            atol=1e-10,
        )
