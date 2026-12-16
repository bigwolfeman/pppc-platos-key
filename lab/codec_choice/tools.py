"""Codec packing and context features for choosing a compression method.

Pseudocode:
    pack(data, i)      = byte(i) + CODEC_i(data)           # zlib 9, bz2 9, xz preset 6
    unpack(blob)       = CODEC_{blob[0]}^-1(blob[1:])
    features(data, k)  = kron(eye(3), row_k(data))         # one shared row per arm
    row_action         = [1]
    row_size           = [1, clip(log2(n)/10, 0, 2), onehot14(floor(log2 n) in 5..18), frac(log2 n)]
    row_content        = row_size + 14 byte statistics of data[:4096], each in [0, 1]
No filename, trial compression or grade enters a feature. Fabricated tests only: tests/unit/test_codec_tools.py.
"""

from __future__ import annotations

import bz2
import itertools
import lzma
import math
import zlib

import numpy as np

CODECS = ("zlib", "bz2", "xz")
SAMPLE = 4096
LINE_CAP = 128
SIZE_BINS = range(5, 19)
KINDS = ("action", "size", "content")

_PACK = (
    lambda d: zlib.compress(d, 9),
    lambda d: bz2.compress(d, 9),
    lambda d: lzma.compress(d, format=lzma.FORMAT_XZ, preset=6),
)
_UNPACK = (
    zlib.decompress,
    bz2.decompress,
    lambda b: lzma.decompress(b, format=lzma.FORMAT_XZ),
)


def _check_index(index) -> int:
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(CODECS):
        raise ValueError(f"codec index must be an int in 0..{len(CODECS) - 1}, got {index!r}")
    return index


def pack(data: bytes, index: int) -> bytes:
    """One method-index byte, then the standard library encoding."""
    index = _check_index(index)
    return bytes([index]) + _PACK[index](bytes(data))


def unpack(blob: bytes) -> bytes:
    if len(blob) < 1:
        raise ValueError("empty blob has no method byte")
    index = _check_index(blob[0])
    return _UNPACK[index](bytes(blob[1:]))


def verified_size(data: bytes, index: int) -> int:
    """Size of the packed blob, after an exact round trip."""
    blob = pack(data, index)
    if unpack(blob) != data:
        raise AssertionError(f"round trip failed for codec {CODECS[index]}")
    return len(blob)


def _size_row(n: int) -> list[float]:
    lg = math.log2(max(1, n))
    floor = max(1, n).bit_length() - 1
    onehot = [0.0] * len(SIZE_BINS)
    onehot[min(max(floor, SIZE_BINS[0]), SIZE_BINS[-1]) - SIZE_BINS[0]] = 1.0
    return [1.0, min(max(lg / 10, 0.0), 2.0), *onehot, lg % 1.0]


def _content_row(data: bytes) -> list[float]:
    sample = data[:SAMPLE]
    n = len(sample)
    if n == 0:
        return [0.0] * 14
    arr = np.frombuffer(sample, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    p = counts[counts > 0] / n
    entropy = float(-(p * np.log2(p)).sum()) / 8
    ws = counts[[9, 10, 11, 12, 13, 32]].sum()
    digit = counts[48:58].sum()
    lower = counts[97:123].sum()
    upper = counts[65:91].sum()
    punct = counts[33:48].sum() + counts[58:65].sum() + counts[91:97].sum() + counts[123:127].sum()
    nonascii = counts[128:].sum()
    repeat = float((arr[1:] == arr[:-1]).sum()) / (n - 1) if n > 1 else 0.0
    bigrams = len(set(itertools.pairwise(sample))) / (n - 1) if n > 1 else 0.0
    trigrams = len(set(zip(sample, sample[1:], sample[2:]))) / (n - 2) if n > 2 else 0.0
    lines = sample.split(b"\n")
    if len(lines) > 1 and not lines[-1]:
        lines.pop()
    lengths = np.minimum([len(x) for x in lines], LINE_CAP) / LINE_CAP
    extras = [
        entropy,
        np.count_nonzero(counts) / 256,
        counts[10] / n,
        ws / n,
        digit / n,
        lower / n,
        upper / n,
        punct / n,
        nonascii / n,
        repeat,
        bigrams,
        trigrams,
        float(lengths.mean()),
        float(lengths.std()),
    ]
    return [min(max(float(x), 0.0), 1.0) for x in extras]


def features(data: bytes, kind: str) -> np.ndarray:
    """Block-diagonal float64 features, shape (3, 3 * d): one block per codec."""
    if kind == "action":
        row = [1.0]
    elif kind == "size":
        row = _size_row(len(data))
    elif kind == "content":
        row = _size_row(len(data)) + _content_row(data)
    else:
        raise ValueError(f"unknown feature kind {kind!r}; expected one of {KINDS}")
    return np.kron(np.eye(len(CODECS)), np.asarray(row, dtype=np.float64)[None, :])
