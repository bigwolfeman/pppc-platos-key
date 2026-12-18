"""The disk protocol must behave exactly like a single learner across interrupted sessions."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lab.portable_rehearsal import workspace as ws

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX file locks required")


def test_interrupt_resume_and_final(tmp_path):
    folder = tmp_path / "writer"
    ws.initialize(folder, chunk=3)
    reference = ws.Writer(chunk=3)
    rng = np.random.default_rng(35)
    x = rng.normal(size=(10, 4096))
    for j, row in enumerate(x):
        tag, k = ws.propose(folder, row)
        assert ws.status(folder)["pending"] == tag and reference.choose(row, [0.99, 0.5])[0] == k
        with pytest.raises(RuntimeError):
            ws.propose(folder, row)
        with pytest.raises(ValueError):
            ws.feedback(folder, "stale", "yes")
        with pytest.raises(ValueError):
            ws.export(folder)
        bit = j % 3 == 0
        ws.feedback(folder, tag, "yes" if bit else "no")
        reference.observe([bit])
        assert ws.status(folder)["observed"] == j + 1
        with pytest.raises(ValueError):
            ws.feedback(folder, tag, "yes")
        m, _ = ws.load(folder / "state.npz")
        np.testing.assert_array_equal(m.weight, reference.weight)
        np.testing.assert_array_equal(m.total, reference.total)
    assert ws.status(folder)["buffered"] == 1
    with pytest.raises(ValueError):
        ws.export(folder)
    ws.flush(folder)
    ws.flush(folder)
    reference.flush()
    r = ws.export(folder)
    assert ws.status(folder)["updates"] == 80
    with np.load(r, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["weight"], reference.weight)
        assert set(f.files) == {"weight", "center"}
    reference.export(tmp_path / "read.npz")
    np.testing.assert_array_equal(ws.predict(r, x), ws.predict(tmp_path / "read.npz", x))


def test_skip_and_artifact_integrity(tmp_path):
    folder = tmp_path / "writer"
    ws.initialize(folder)
    with pytest.raises(FileExistsError):
        ws.initialize(folder)
    t, _ = ws.propose(folder, np.ones(4096))
    ws.feedback(folder, t, "skip")
    assert ws.status(folder)["observed"] == 0
    f = folder / "state.npz"
    with np.load(f) as archive:
        values = dict(archive)
    values["sum"][0] = 1
    np.savez(f, **values)
    with pytest.raises(ValueError, match="corrupted"):
        ws.status(folder)


def test_concurrent_feedback_charged_once(tmp_path):
    folder = tmp_path / "workspace"
    ws.initialize(folder)
    tag, _ = ws.propose(folder, np.ones(4096))
    argv = [sys.executable, "-m", "lab.portable_rehearsal.workspace", "feedback", str(folder), tag, "no"]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    jobs = [
        subprocess.Popen(
            argv, cwd=Path(__file__).resolve().parents[2], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        for _ in range(2)
    ]
    out = [s.communicate(timeout=30) for s in jobs]
    assert sorted(j.returncode for j in jobs) == [0, 1], out
    assert ws.status(folder)["observed"] == 1


def test_representations_do_not_mix(tmp_path):
    from lab.portable_rehearsal.lexical import vector

    folder = tmp_path / "a"
    ws.initialize(folder, encoder="lexical")
    x = vector("A request")
    with pytest.raises(ValueError, match="representation"):
        ws.propose(folder, x)
    assert not ws.status(folder)["pending"]
    e, _ = ws.propose(folder, x, encoder="lexical")
    ws.feedback(folder, e, "yes")
    ws.flush(folder)
    assert ws.export(folder).name.startswith("reader-lexical-")
    with pytest.raises(FileExistsError):
        ws.initialize(folder, encoder="qwen")


def test_text_only_end_to_end(tmp_path):
    def cli(*args, stdin=""):
        return subprocess.run(
            [sys.executable, "-m", "lab.portable_rehearsal.workspace", *map(str, args)],
            cwd=Path(__file__).resolve().parents[2],
            input=stdin,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    f = tmp_path / "scratch"
    cli("init", f, "--encoder", "lexical")
    event = cli("propose", f, "--text", stdin="Fix a billing mistake").split()[1]
    cli("feedback", f, event, "yes")
    cli("flush", f)
    reader = Path(cli("export", f).strip().split(" ", 1)[1])
    state = (f / "state.npz").read_bytes()
    assert "read-only index" in cli("read", reader, stdin="Fix an invoice error")
    assert state == (f / "state.npz").read_bytes()
