"""Fabricated bytes only. No corpus, benchmark, network or measurement."""

import bz2
import lzma
import math
import random
import zlib

import numpy as np
import pytest

from lab.codec_choice.tools import CODECS, features, pack, unpack, verified_size

TEXT = b"The quick brown fox jumps over the lazy dog.\nLine 2: 12345!\n" * 20
CASES = [b"", b"a", b"\x00" * 100, bytes(range(256)) * 3, TEXT, random.Random(7).randbytes(3000)]
DECODERS = [zlib.decompress, bz2.decompress, lambda b: lzma.decompress(b, format=lzma.FORMAT_XZ)]


@pytest.mark.parametrize("data", CASES)
@pytest.mark.parametrize("index", range(3))
def test_envelope_and_independent_decompression(data, index):
    blob = pack(data, index)
    assert blob[0] == index
    assert DECODERS[index](blob[1:]) == data
    assert unpack(blob) == data
    assert pack(data, index) == blob
    assert verified_size(data, index) == len(blob)


def test_codec_settings():
    assert CODECS == ("zlib", "bz2", "xz")
    assert pack(TEXT, 0)[1:] == zlib.compress(TEXT, 9)
    assert pack(TEXT, 1)[1:] == bz2.compress(TEXT, 9)
    assert pack(TEXT, 2)[1:] == lzma.compress(TEXT, format=lzma.FORMAT_XZ, preset=6)


@pytest.mark.parametrize("bad", [-1, 3, True, 1.0, "0", None])
def test_pack_rejects_bad_index(bad):
    with pytest.raises(ValueError):
        pack(b"x", bad)


@pytest.mark.parametrize("blob", [b"", b"\x03abc", b"\xff"])
def test_unpack_rejects_bad_method(blob):
    with pytest.raises(ValueError):
        unpack(blob)


def test_unpack_rejects_wrong_codec_payload():
    with pytest.raises((zlib.error, OSError, lzma.LZMAError, ValueError)):
        unpack(b"\x01" + zlib.compress(b"hello"))


def test_action_features():
    f = features(b"anything", "action")
    assert f.dtype == np.float64
    assert np.array_equal(f, np.eye(3))


def block(f):
    assert f.shape[0] == 3 and f.shape[1] % 3 == 0
    d = f.shape[1] // 3
    rows = [f[i, i * d : (i + 1) * d] for i in range(3)]
    assert all(np.array_equal(r, rows[0]) for r in rows)
    off = f.copy()
    for i in range(3):
        off[i, i * d : (i + 1) * d] = 0
    assert not off.any()
    return rows[0]


@pytest.mark.parametrize(
    "n,bin_,frac",
    [
        (0, 0, 0.0),
        (1, 0, 0.0),
        (31, 0, math.log2(31) % 1),
        (32, 0, 0.0),
        (1000, 4, math.log2(1000) % 1),
        (2**18, 13, 0.0),
        (2**25 + 5, 13, math.log2(2**25 + 5) % 1),
    ],
)
def test_size_features(n, bin_, frac):
    row = block(features(b"x" * n, "size"))
    assert len(row) == 17
    assert row[0] == 1.0
    assert row[1] == pytest.approx(min(math.log2(max(1, n)) / 10, 2.0))
    assert row[2:16].tolist() == [1.0 if i == bin_ else 0.0 for i in range(14)]
    assert row[16] == pytest.approx(frac)


def test_size_uses_true_length_not_prefix():
    short = features(b"x" * 5000, "size")
    long = features(b"x" * 100000, "size")
    assert not np.array_equal(short, long)
    # content extras read only the first 4096 bytes, size part still sees the true length
    head = TEXT * 4
    assert len(head) >= 4096
    head = head[:4096]
    a = features(head + b"A" * 10, "content")
    b = features(head + b"B" * 10, "content")
    assert np.array_equal(a, b)
    c = features(head + b"B" * 5000, "content")
    assert not np.array_equal(a, c)
    assert np.array_equal(c[0, 17:31], a[0, 17:31])


def test_content_features_bounded_and_prefix_only():
    for data in CASES:
        row = block(features(data, "content"))
        assert len(row) == 17 + 14
        assert np.array_equal(row[:17], block(features(data, "size")))
        assert ((row[17:] >= 0) & (row[17:] <= 1)).all()


def test_content_values():
    row = block(features(b"ab\nAB\n12 .\xff", "content"))[17:]
    n = 11
    entropy = -(2 / n * math.log2(2 / n) + 9 * (1 / n) * math.log2(1 / n)) / 8
    assert row[0] == pytest.approx(entropy)
    assert row[1] == pytest.approx(10 / 256)
    assert row[2] == pytest.approx(2 / n)
    assert row[3] == pytest.approx(3 / n)
    assert row[4:9] == pytest.approx([2 / n, 2 / n, 2 / n, 1 / n, 1 / n])
    assert row[9] == 0.0
    assert row[10] == pytest.approx(1.0) and row[11] == pytest.approx(1.0)
    assert row[12] == pytest.approx((2 + 2 + 5) / 3 / 128)
    uniform = block(features(bytes(range(256)) * 4, "content"))[17:]
    assert uniform[0] == pytest.approx(1.0) and uniform[1] == pytest.approx(1.0)
    assert block(features(b"aaaa", "content"))[17 + 9] == 1.0


def test_line_length_cap():
    row = block(features(b"x" * 1000 + b"\n" + b"y" * 4, "content"))[17:]
    assert row[12] == pytest.approx((1 + 4 / 128) / 2)
    assert row[13] == pytest.approx((1 - 4 / 128) / 2)


@pytest.mark.parametrize("kind", ["action", "size", "content"])
def test_deterministic_all_cases(kind):
    rng = random.Random(11)
    for data in CASES + [rng.randbytes(rng.randrange(0, 9000)) for _ in range(5)]:
        a, b = features(data, kind), features(bytes(data), kind)
        assert a.dtype == np.float64 and a.shape[0] == 3
        assert np.array_equal(a, b)
        assert np.isfinite(a).all()


def test_unknown_kind():
    with pytest.raises(ValueError):
        features(b"x", "grade")
