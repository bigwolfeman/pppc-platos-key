"""Replay small public, already encoded cases. NumPy only; see STORE.md."""

import json
from pathlib import Path

import numpy as np

from .memory import Reader

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[1] / "lab/experiments/results/2026-12-15-incremental-activation-memory"


def replay(root=RESULT):
    info = json.loads((root / "examples.json").read_text())
    encoder = info["encoder"]
    readers = {n: Reader.load(root / f"{n}.npz", encoder) for n in (4, 16, 64)}
    outputs = []
    with np.load(root / "examples.npz", allow_pickle=False) as data:
        for case in info["cases"]:
            # Restore each BF16 bit pattern as a float32 value without requiring PyTorch.
            x = (data[case["id"]].astype(np.uint32) << 16).view(np.float32)
            choices = {n: int(np.argmax(reader.score(x))) for n, reader in readers.items()}
            if choices != {int(k): v for k, v in case["expected"].items()}:
                raise ValueError("reader replay mismatch")
            outputs.append(
                {
                    "id": case["id"],
                    "decisions": {
                        n: {"crop": case["names"][j], "profit": case["profit"][j]} for n, j in choices.items()
                    },
                }
            )
    return outputs


if __name__ == "__main__":
    for row in replay():
        print(row["id"])
        for n, d in row["decisions"].items():
            print(f"  {n:2d} farms: {d['crop']} -> {d['profit']} final profit")
