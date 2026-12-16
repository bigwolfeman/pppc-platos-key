"""Serve-time features: the file length and cheap byte statistics. No compressor, no grade, no name.

Pseudocode:
    size_row(n)    = [x, x^2, 64/n] + onehot(clip(floor(log2 n), 6, 16))     x = log2(n) / 16
    content_row(d) = eleven statistics of the first 4096 bytes, each in [0, 1]:
                     entropy/8, printable, newline, space, digit, upper, high-bit, zero,
                     distinct bytes/256, repeated-4-gram fraction, mean |successive difference|/255
    features(d)    = size_row(len d) ++ content_row(d)
"""

from __future__ import annotations

import math

import numpy as np

SAMPLE = 4096
BINS = tuple(range(6, 17))
N_SIZE = 3 + len(BINS)
N_CONTENT = 11


def size_bin(n: int) -> int:
    return min(BINS[-1], max(BINS[0], n.bit_length() - 1))


def size_row(n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("length must be positive")
    x = math.log2(n) / 16
    row = np.zeros(N_SIZE)
    row[0], row[1], row[2] = x, x * x, min(1.0, 64 / n)
    row[3 + size_bin(n) - BINS[0]] = 1.0
    return row


def content_row(data: bytes) -> np.ndarray:
    s = data[:SAMPLE]
    if not s:
        raise ValueError("empty sample")
    a = np.frombuffer(s, dtype=np.uint8)
    counts = np.bincount(a, minlength=256).astype(float)
    p = counts[counts > 0] / len(a)
    entropy = float(-(p * np.log2(p)).sum()) / 8
    printable = float(((a >= 32) & (a < 127)).sum() + (counts[[9, 10, 13]]).sum()) / len(a)
    seen, repeats = set(), 0
    for i in range(len(s) - 3):
        g = s[i : i + 4]
        repeats += g in seen
        seen.add(g)
    grams = max(1, len(s) - 3)
    smooth = float(np.abs(np.diff(a.astype(np.int16))).mean()) / 255 if len(a) > 1 else 0.0
    return np.array(
        [
            entropy,
            printable,
            counts[10] / len(a),
            counts[32] / len(a),
            counts[48:58].sum() / len(a),
            counts[65:91].sum() / len(a),
            counts[128:].sum() / len(a),
            counts[0] / len(a),
            float((counts > 0).sum()) / 256,
            repeats / grams,
            smooth,
        ]
    )


def features(data: bytes) -> np.ndarray:
    return np.concatenate([size_row(len(data)), content_row(data)])
