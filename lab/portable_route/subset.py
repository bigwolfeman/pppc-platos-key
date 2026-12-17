"""The tracked state subset: real frozen layer-15 states (raw bf16 bits) with hash-checked provenance. NumPy only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import STYLES, WIDTH

DATA = Path(__file__).resolve().parent / "data"


def bf16_to_float64(bits: np.ndarray) -> np.ndarray:
    """Exact widening of bfloat16 bit patterns (uint16): bf16 is the top half of a float32."""
    if bits.dtype != np.uint16:
        raise ValueError(f"expected uint16 bit patterns, got {bits.dtype}")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def load_provenance(data_dir=DATA) -> dict:
    return json.loads((Path(data_dir) / "provenance.json").read_text())


def load_states(data_dir=DATA) -> dict:
    """Verify the file hash, then return families, raw bits and two-order mean vectors ``(family, style, 4096)``."""
    data_dir = Path(data_dir)
    prov = load_provenance(data_dir)
    path = data_dir / "states.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != prov["states_sha256"]:
        raise ValueError(f"states.npz hash {digest} differs from provenance {prov['states_sha256']}")
    with np.load(path, allow_pickle=False) as d:
        families, bits = d["families"], d["bf16"]
    if bits.shape != (len(families), len(STYLES), 2, WIDTH) or bits.dtype != np.uint16:
        raise ValueError(f"unexpected states shape/dtype {bits.shape} {bits.dtype}")
    for row in prov["rows"]:
        i = families.tolist().index(row["family"])
        got = hashlib.sha256(bits[i, STYLES.index(row["style"]), row["order"]].tobytes()).hexdigest()
        if got != row["bf16_sha256"]:
            raise ValueError(f"row {row['row']} hash differs from provenance")
    vectors = bf16_to_float64(bits).mean(axis=2)  # both orders, as the committed pipeline did
    return {"families": families, "bits": bits, "vectors": vectors, "provenance": prov}
