"""Optional exporter from the original archive. The demo itself does not import PyTorch."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(root, dest):
    record = LAB / "experiments/results/2026-12-17-one-bit-intercept"
    meta = read(record / "capture-seal.json")
    lock = read(LAB / "bias_stream/lock.json")["capture"]
    assert meta["bank"] == lock["bank"]
    dest.mkdir(exist_ok=False)
    files = {}
    for role in ("practice", "audit"):
        path = root / "gpujob/farm_voice/capture" / (role + ".pt")
        assert sha(path) == meta["files"][path.name]
        src = torch.load(path, map_location="cpu", weights_only=True)
        assert src.dtype == torch.bfloat16 and src.shape == (616, 4096) and torch.isfinite(src).all()
        bits = src.contiguous().view(torch.uint16).numpy()
        f = dest / (role + ".npz")
        np.savez_compressed(f, bf16=bits)
        assert np.array_equal(np.load(f, allow_pickle=False)["bf16"], bits)
        files[f.name] = sha(f)
        rows = read(root / "trial" / (role + ".json"))
        assert (
            hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
            == lock["hashes"][role]
        )
        assert all(set(r) == {"intent", "source_index", "start"} for r in rows)
        f = dest / (role + ".json")
        f.write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n")
        files[f.name] = sha(f)
    f = dest / "acting.json"
    f.write_bytes((LAB / "spikes/matched-bit-refit/acting.json").read_bytes())
    files[f.name] = sha(f)
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "files": files,
                "origin": meta["git"],
                "parent": meta["parent"],
                "bank": meta["bank"],
                "source_tensor_hashes": {role: meta["files"][role + ".pt"] for role in ["practice", "audit"]},
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "citation": "Casanueva et al. (2020), https://arxiv.org/abs/2003.04807",
                "source": "https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data",
                "transformation": "Selected public train-only requests -> raw pre-head BF16 states; synthetic local deadline simulation. No original text.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
