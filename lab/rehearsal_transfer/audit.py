"""Reconstruct each forecast from its lossless two-bit archive and re-score all four conditions.

python -m lab.rehearsal_transfer.audit                 # NumPy-only check of published records
python -m lab.rehearsal_transfer.audit --pack RUN      # optional import of complete local RUN/trial
"""

import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
REPORT = BASE.parent / "experiments/results/2026-12-18-rehearsal-transfer"
SCENES = ("balanced", "balanced_noisy", "skewed", "skewed_noisy")
ARMS = ("once", "immediate", "spaced", "prior", "fixed")
STEPS = (256, 512, 1024, 1232)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack2(arr):
    assert arr.dtype == np.uint8 and np.all(arr < 4) and arr.shape[-1] % 4 == 0
    return arr[..., 0::4] | (arr[..., 1::4] << 2) | (arr[..., 2::4] << 4) | (arr[..., 3::4] << 6)


def unpack2(packed):
    return ((packed[..., None] >> np.array([0, 2, 4, 6], dtype="u1")) & 3).reshape(*packed.shape[:-1], -1)


def load_files(path, prefix):
    prev = None
    receipts = []
    for k in ("fit", "predict", "grade"):
        f = path / (prefix + k + ".json")
        r = read(f)
        assert r["manifest"] == sha(BASE / "data/manifest.json") and r["previous"] == prev and r["cfg"]["stage"] == k
        prev = sha(f)
        receipts.append(r)
    return receipts


def pack(root):
    dest = REPORT
    (dest / "receipts").mkdir(parents=True, exist_ok=False)
    for mode in ("smoke", "trial"):
        p = root / mode
        prev = None
        for k in ("fit", "predict", "grade"):
            f = p / k / "receipt.json"
            rec = read(f)
            assert rec["previous"] == prev and all(sha(p / k / name) == h for name, h in rec["files"].items())
            prev = sha(f)
            assert (p / (k + ".sha")).read_text().strip() == prev
            shutil.copyfile(f, dest / "receipts" / (mode + "-" + k + ".json"))
    for f in ("result.json", "blocks.npz"):
        shutil.copyfile(p / "grade" / f, dest / f)
    # Preserve exact forecasts and all received bits without retaining the bulky writer snapshots.
    y = np.stack([np.load(p / "predict" / f"{i}.npy", allow_pickle=False) for i in range(32)])
    observed = []
    bits = []
    for i in range(32):
        with np.load(p / f"fit/{i}/ledger.npz", allow_pickle=False) as f:
            observed.append(f["actions"])
            bits.append(f["bits"])
    np.savez_compressed(
        dest / "forecasts.npz",
        choices=pack2(y),
        actions=pack2(np.stack(observed)),
        bits=np.packbits(np.stack(bits), axis=-1),
    )


def targets(ids, i):
    perm = np.random.default_rng([20261801, i]).permutation(77)
    ans = []
    for boundaries in ([20, 39, 58], [50, 59, 68]):
        y = np.digitize(perm[ids], boundaries)
        ans.extend([(y + j) % 4 for j in range(4)] * 2)
    return np.stack(ans)


def check(root=REPORT):
    load_files(root / "receipts", "smoke-")
    fit, pred, grade = load_files(root / "receipts", "trial-")
    assert grade["git"] == pred["git"] == fit["git"]
    for f, digest in grade["files"].items():
        assert sha(root / f) == digest
    meta = read(BASE / "data/manifest.json")
    assert all(sha(BASE / "data" / f) == digest for f, digest in meta["files"].items())
    ids = {s: np.array([v["intent"] for v in read(BASE / f"data/{s}.json")]) for s in ["practice", "audit"]}
    with np.load(root / "forecasts.npz", allow_pickle=False) as f:
        choices = unpack2(f["choices"])
        actions = unpack2(f["actions"])
        bits = np.unpackbits(f["bits"], axis=-1)
    assert choices.shape == (32, 4, 5, 16, 3080) and actions.shape == bits.shape == (32, 4, 16, 1232)
    with np.load(root / "blocks.npz", allow_pickle=False) as f:
        held = np.unpackbits(f["hits"], axis=-1).astype(bool)
        practice = np.unpackbits(f["practice"], axis=-1).astype(bool)
        rare = np.unpackbits(f["rare"], axis=-1).astype(bool)
        sr = np.unpackbits(f["served_rare"], axis=-1).astype(bool)
    for i in range(32):
        buf = io.BytesIO()
        np.save(buf, choices[i], allow_pickle=False)
        assert hashlib.sha256(buf.getvalue()).hexdigest() == pred["files"][f"{i}.npy"]
        test = targets(ids["audit"], i)
        order = np.random.default_rng([20261802, i]).permutation(len(ids["practice"]))
        truth = targets(ids["practice"], i)[:, order]
        u = np.random.default_rng([20261803, i]).random((len(order), 3))
        noise = u[None, :, 2] < np.tile([0.0] * 4 + [0.1] * 4, 2)[:, None]
        modal = np.tile(np.arange(4), 4)[:, None]
        assert np.array_equal(held[i], choices[i] == test)
        assert np.array_equal(rare[i], test != modal)
        assert np.array_equal(sr[i], truth != modal)
        assert np.array_equal(practice[i, :4], actions[i] == truth)
        assert np.array_equal(practice[i, 4], truth == 0)
        assert np.array_equal(bits[i], (actions[i] == truth) ^ noise)
        assert np.array_equal(actions[i, 0, :, :256], actions[i, 2, :, :256])
        assert not choices[i, :, 4].any()
        assert np.array_equal(actions[i, 3, :, :4], np.tile(np.arange(4), (16, 1)))
        for j, step in enumerate(STEPS):
            a, b = actions[i, 3, :, :step], bits[i, 3, :, :step]
            means = np.stack([(1 + (b * (a == k)).sum(1)) / (4 + (a == k).sum(1)) for k in range(4)], axis=1)
            assert np.all(choices[i, j, 3] == means.argmax(1)[:, None])
    report = read(root / "result.json")
    draws = np.random.default_rng(0).integers(0, 32, (10000, 32))
    for l, scene in enumerate(SCENES):
        s = slice(l * 4, l * 4 + 4)
        assert int((~rare[:, s]).sum()) == 128 * 40 * (20 if l < 2 else 50)
        for j, k in enumerate(STEPS):
            t = report[scene][str(k)]
            for phase, h, mask in [
                ("test", held[:, j, :, s], rare[:, s]),
                ("practice", practice[:, :, s, :k], sr[:, s, :k]),
            ]:
                for arm, name in enumerate(ARMS):
                    ok = h[:, arm]
                    counts = t["arms"][name]
                    assert (
                        int(ok.sum()) == counts[phase]
                        and int((ok & mask).sum()) == counts["rare" if phase == "test" else "practice_rare"]
                    )
                    if name == "spaced":
                        continue
                    e = t[phase + "_vs"][name]
                    a = h[:, 2].astype(int) - ok
                    v = a.reshape(32, -1).mean(1)
                    assert int((a > 0).sum()) == e["wins"] and int((a < 0).sum()) == e["losses"]
                    np.testing.assert_allclose(e["mean"], v.mean(), atol=1e-12)
                    np.testing.assert_allclose(e["ci"], np.quantile(v[draws].mean(1), [0.025, 0.975]), atol=1e-12)
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not run under -O; integrity checks use asserts")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.pack:
        pack(args.pack)
    report = check()
    print("Verified 32 sealed forecast files, all practice bits, date labels, counts and paired intervals.")
    for scene in SCENES:
        r = report[scene]["1232"]
        print(scene, {k: (t["test"], t["practice"]) for k, t in r["arms"].items()})
