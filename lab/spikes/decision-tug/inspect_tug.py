"""Label-constrained last-state intervention. Pseudocode and selection caveats: NOTES.md."""

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "lab/experiments/results/2026-12-11-project-decision-transfer"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
URL = f"https://huggingface.co/Qwen/Qwen3.5-9B/resolve/{REV}/model.safetensors-00001-of-00004.safetensors"
# Tokenizer checked on the pinned host, including the trailing Answer: boundary.
IDS = [357, 417, 351]  # space A, space B, space C


def read_range(start, n):
    r = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + n - 1}"})
    with urllib.request.urlopen(r, timeout=25) as f:
        if f.status != 206 or not f.headers["Content-Range"].startswith(f"bytes {start}-{start + n - 1}/"):
            raise ValueError("unexpected byte range")
        data = f.read(n)
    if len(data) != n:
        raise ValueError("incomplete range")
    return data


def head():
    raw = read_range(0, 8)
    size = struct.unpack("<Q", raw)[0]
    if not 0 < size < 2**20:
        raise ValueError("unexpected header")
    spec = json.loads(read_range(8, size))["lm_head.weight"]
    if spec["shape"] != [248320, 4096] or spec["dtype"] != "BF16":
        raise ValueError("wrong model head")
    data = b"".join(read_range(8 + size + spec["data_offsets"][0] + idx * 8192, 8192) for idx in IDS)
    rows = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4").reshape(3, -1).astype(float)
    return rows, hashlib.sha256(data).hexdigest()


def prob(z):
    p = np.exp(z - np.max(z))
    return p / p.sum()


def tug(w, z, g, level):
    # Constrain the two relative log odds. The least-norm solution has no component in the null space.
    p = prob(z)[g]
    shift = np.log(level / (1 - level)) - np.log(p / (1 - p))
    a = w[g] - np.delete(w, g, axis=0)
    return a.T @ np.linalg.solve(a @ a.T, np.full(2, shift))


def main():
    rows = [json.loads(l) for l in (RUN / "rows.jsonl").read_text().splitlines()]
    group = [r for r in rows if r["arm"] == "automatic" and r["group"] == "ordinary"]
    if not all(r["pred"] == np.argmax(r["logits_abc"]) for r in group):
        raise ValueError("not a greedy record")
    source = max((r for r in group if not r["ok"]), key=lambda r: max(prob(r["logits_abc"])))
    z = np.asarray(source["logits_abc"])
    g = source["gold"]
    w, h = head()
    dh = tug(w, z, g, 0.8)
    delta = w @ dh
    np.testing.assert_allclose(prob(z + delta)[g], 0.8, atol=1e-10)
    print("source", source["id"], "rows sha256", h, "before", prob(z), "after", prob(z + delta))
    print("hidden L2", np.linalg.norm(dh), "logit shift", delta, "log odds change", delta[g] - delta[source["pred"]])
    for label in ["ordinary", "exception", "reversed", "retained"]:
        rest = [r for r in rows if r["arm"] == "automatic" and r["group"] == label and r != source]
        old = np.array([r["ok"] for r in rest], bool)
        new = np.array([np.argmax(r["logits_abc"] + delta) == r["gold"] for r in rest])
        print(
            label, len(rest), "correct", old.sum(), "->", new.sum(), "fixed", sum(~old & new), "broke", sum(old & ~new)
        )


if __name__ == "__main__":
    main()
