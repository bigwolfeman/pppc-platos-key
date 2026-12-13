"""Two fresh CPU processes. Test the serialized branch, not task performance. See NOTES.md."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path


def child(mode, path):
    import runpy

    import torch

    from .voice import Voice

    torch.set_num_threads(1)
    fixtures = runpy.run_path(str(Path(__file__).resolve().parents[3] / "tests/conftest.py"))
    torch.manual_seed(9)
    tok = fixtures["_word_tok"]()
    host = replace(fixtures["_loaded"]("random-hybrid", fixtures["_hybrid"](len(tok)), tok), revision="seed-9")
    query = torch.tensor([2, 5, 6, 7])
    site = "model.layers.1.mlp.down_proj"
    baseline = Voice(host, site).logits(host, query)
    if mode == "writer":
        reader = Voice(host, site)
        wake = reader.observe(host, torch.tensor([8, 3, 9, 7]))
        updated = reader.propose(
            host, wake, (wake.prior + 1) % len(tok), verified=True, protected=[torch.tensor([3, 4])]
        )
        assert updated is not None
        updated.save(path)
    elif mode == "reader":
        updated = Voice.load(host, path)
    else:
        raise ValueError("role")
    logits = updated.logits(host, query)
    assert not torch.equal(baseline, logits)
    assert torch.equal(baseline, Voice(host, site).logits(host, query))
    print(hashlib.sha256(logits.numpy().tobytes()).hexdigest())


def main():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "branch.pt"

        def launch(role):
            return (
                subprocess.check_output([sys.executable, "-m", "lab.spikes.fast_voice.reset", role, str(p)], text=True)
                .strip()
                .splitlines()[-1]
            )

        before = launch("writer")
        assert list(p.parent.iterdir()) == [p]
        after = launch("reader")
        assert len(before) == 64 and after == before
        print("reset ok: only branch.pt persisted; exact output digest", after)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        child(sys.argv[1], Path(sys.argv[2]))
