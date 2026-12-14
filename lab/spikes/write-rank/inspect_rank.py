"""See NOTES.md. Local-only SVD diagnostic. Never modify a host, checkpoint or served branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def factor(matrix, rank=2):
    require(matrix.ndim == 3 and 0 < rank <= min(matrix.shape[1:]) and matrix.isfinite().all(), "bad input")
    u, s, v = torch.linalg.svd(matrix.double(), full_matrices=False)
    return (u[:, :, :rank] * s[:, None, :rank]).float().contiguous(), v[:, :rank, :].float().contiguous(), s


def apply(left, right, e, c):
    return ((e @ left) * (c @ right.transpose(-1, -2))).sum(-1)


def analyze(matrix, parts):
    a, b = parts
    ref = matrix.double()
    mag = torch.linalg.vector_norm(ref, dim=(1, 2))
    singular = torch.linalg.svdvals(ref)
    stats = {
        "payload_bytes": matrix[0].numel() * 4,
        "rank2_bytes": (a[0].numel() + b[0].numel()) * 4,
        "n": len(a),
        "nonzero": int((mag > 0).sum()),
    }
    share = singular.square()[:, 0] / mag.square().clamp_min(1e-35)
    stats["rank1_energy_median"] = float(share.quantile(0.5))
    stats["rank1_energy_min"] = float(share.min())
    stats["native_numerical_rank"] = torch.linalg.matrix_rank(matrix).tolist()
    for k, left, right in [("one", a[:, :, :1], b[:, :1, :]), ("two", a, b), ("two_bf16", a.bfloat16(), b.bfloat16())]:
        error = ref - left.double() @ right.double()
        relative = error.flatten(1).norm(dim=1) / mag.clamp_min(1e-18)
        bounds = 2 * torch.linalg.svdvals(error)[:, 0]
        stats[k] = {
            "max_relative_frobenius": float(relative.max()),
            "max_gain2_ideal_bound": float(bounds.max()),
            "per_stream_bound": bounds.tolist(),
        }
    return stats


def run(root, dest):
    path = root / "write" / "states.pt"
    meta = read(root / "write/manifest.json")
    require(sha(path) == meta["weights"], "checksum")
    matrices = torch.load(path, map_location="cpu", weights_only=True)["matrices"]
    require(all(x.dtype == torch.float32 and len(x) == 32 for x in matrices.values()), "shape")
    parts = {k: factor(x)[:2] for k, x in matrices.items()}
    if dest:
        with dest.open("xb") as f:
            torch.save(parts, f)
        restored = torch.load(dest, map_location="cpu", weights_only=True)
        require(all(torch.equal(u, v) for k in matrices for u, v in zip(parts[k], restored[k], strict=True)), "reload")
        parts = restored
    return {k: analyze(x, parts[k]) for k, x in matrices.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.save), sort_keys=True, indent=2, allow_nan=False))
