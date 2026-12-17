"""Offline export requires the original pinned archive. Only the reader needs to travel."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from reader import read

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
REF = ROOT / "lab/experiments/results/2026-12-17-public-intent-transfer"


def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def verify(p):
    t = p / "trial"
    src = p / "gpujob/farm_voice/capture"
    manifest = load(REF / "capture-seal.json")
    gather = load(t / "gather.json")
    assert (
        hashlib.sha256(json.dumps(gather, sort_keys=True, allow_nan=False).encode()).hexdigest()
        == load(ROOT / "lab/bank_dates/lock.json")["capture"]["hashes"]["gather"]
    )
    for k in ("fit", "predict"):
        assert filehash(t / k / "16.npz") == load(REF / f"receipts/trial-{k}.json")["files"]["16.npz"]

    def state(role):
        f = src / (role + ".pt")
        assert filehash(f) == manifest["files"][f.name]
        return (
            torch.load(f, map_location="cpu", weights_only=True)["x"][:, 3]
            .double()
            .numpy()
            .reshape(-1, 2, 4096)[gather[role]]
        )

    train, test = state("practice"), state("audit")
    dual = np.load(t / "fit/16.npz")
    forecasts = np.load(t / "predict/16.npz")
    rec = {}
    for name in ["raw", "head"]:
        x, z = (train[:, 0], test[:, 0]) if name == "raw" else (train.mean(1), test.mean(1))
        mu = x.mean(0)
        X = x - mu
        X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
        W = (X.T @ dual[name]).reshape(4096, 128, 4)
        expected = forecasts[name]
        models = []
        pred = {}
        for dtype in [np.float64, np.float32]:
            w = W.astype(dtype)
            m = mu.astype(dtype)
            b = dual["base"].astype(dtype)
            a = z.astype(dtype) - m
            V = a / np.maximum(1e-12, np.linalg.norm(a, axis=1, keepdims=True))
            scores = (V @ w.reshape(4096, -1)).reshape(len(z), 128, 4).transpose(1, 0, 2) + b[:, None, :]
            pred[dtype] = scores.argmax(2)
            models.append({"weight": w[:, 0].copy(), "center": m, "bias": b[0]})
        assert np.array_equal(pred[np.float64], expected)
        mismatch = int((pred[np.float32] != expected).sum())
        model = models[0 if mismatch else 1]
        file = HERE / (name + ".npz")
        np.savez(file, **model)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            shutil.copy(file, d / "weights.npz")
            shutil.copy(HERE / "reader.py", d)
            np.save(d / "features.npy", z, allow_pickle=False)
            txt = subprocess.check_output(
                [sys.executable, "-I", "reader.py", "weights.npz", "features.npy"],
                cwd=d,
                env={"OPENBLAS_NUM_THREADS": "1"},
                text=True,
            )
            out = np.array([int(v) for v in txt.split()])
            np.testing.assert_array_equal(out, expected[0])
            assert np.array_equal([int(read(model, v).argmax()) for v in z], out)
        rec[name] = {
            "parent_state": manifest["parent"],
            "n": expected.size,
            "fp64_changed": 0,
            "fp32_changed": mismatch,
            "first_workspace": len(out),
            "bytes": file.stat().st_size,
            "digest": filehash(file),
            "dtype": str(model["weight"].dtype),
            "label_counts": np.bincount(out, minlength=4).tolist(),
        }
    (HERE / "result.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
