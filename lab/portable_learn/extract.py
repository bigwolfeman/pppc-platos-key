"""Build stream-zero demonstration from the sealed public CPU/GPU archive. PyTorch only here."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parent / "experiments/results"
OLD = ROOT / "2026-12-17-activation-addressing"
STUDY = ROOT / "2026-12-17-return-trained-switch"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(src, dest):
    seal = read(STUDY / "capture-seal.json")
    tasks = read(STUDY / "tasks.json")
    ix = read(STUDY / "log.json")[0]["uniform.16"]["indices"]
    assert ix == sorted(np.random.default_rng(6100).permutation(48)[:16].tolist())
    test = (6 * np.arange(16)[:, None] + np.arange(2)).ravel()
    dest.mkdir(exist_ok=False)

    def export(role, indices):
        f = src / (role + ".pt")
        assert sha(f) == seal["files"][f.name]
        x = torch.load(f, weights_only=True, map_location="cpu")["x"]
        assert x.dtype == torch.bfloat16 and x.shape[1] == 4096
        v = x.view(torch.uint16).numpy().reshape(-1, 2, 4096)[indices]
        np.savez_compressed(dest / (role + ".npz"), bf16=v)

    export("practice", ix)
    export("audit", test)
    old = np.load(OLD / "compiled.npz")
    np.savez_compressed(dest / "prior.npz", gate=old["gate"], values=old["values"][0])

    def params(w, m):
        return [w["n"], w["q"], 100 - w["p"] if m else w["p"], w["seed"]]

    practice = np.array([params(tasks["practice"][i], tasks["practice"][i]["style"]) for i in ix])
    audit = np.array([params(w, m) for w in tasks["audit"][:16] for m in range(2)])
    np.savez(dest / "receipts.npz", jobs=practice, ticks=np.load(STUDY / "feedback.npz")["observations"][ix, :2])
    scores = np.load(STUDY / "scores.npz")
    np.savez_compressed(
        dest / "truth.npz",
        jobs=audit,
        ticks=np.load(STUDY / "cost.npz")["observations"][:16, :, :2].reshape(-1, 2),
        before=scores["frozen"][:16, :2].ravel(),
        after=scores["uniform.16.sign"][:16, :2].ravel(),
        gate=np.load(STUDY / "uniform16.npz")["gates"][0],
    )
    meta = {
        "origin": seal["git"],
        "model_hash": seal["parent"],
        "order": "average of two label exchanges, BF16 bits, layer 15, last token",
        "inputs": seal["files"],
        "stream": 0,
        "practice_indices": ix,
        "audit_indices": test.tolist(),
        "files": {f.name: sha(f) for f in sorted(dest.glob("*.npz"))},
    }
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
