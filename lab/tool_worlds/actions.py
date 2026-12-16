"""Six real encodings of one file and exact decoder-side resource accounting.

Pseudocode:
    encode(data, a) = byte(a) + CODEC_a(data)
        0 store             raw bytes
        1 zlib_sized        zlib level 9, window 2^clip(ceil(log2 n), 9, 15)
        2 zlib_w9           zlib level 9, fixed 512 byte window
        3 bz2_1             bzip2 block size 100k
        4 xz_sized          xz preset 6 with dictionary max(4096, 2^ceil(log2 n))
        5 xz_4k             xz preset 6 with a 4096 byte dictionary
    decode_cost(blob) = (decoded digest, peak decoder memory in KiB)
        store: 0 KiB
        zlib, xz: tracemalloc peak while a streaming decoder with 256 byte output steps runs; the C
                  libraries allocate through PyMem_RawMalloc, so tracemalloc sees every state byte
        bz2: the bzip2(1) manual formula 100000 + 4 * 100000 * level read from the stream header
             (the Python bz2 module does not use the traced allocator)
    world cost = shipped bytes + price * memory KiB         # no clock is used anywhere
Fabricated tests only: tests/unit/test_tool_worlds.py. Protocol: lab/tool_worlds/PROTOCOL.md.
"""

from __future__ import annotations

import bz2
import hashlib
import lzma
import tracemalloc
import zlib

ACTIONS = ("store", "zlib_sized", "zlib_w9", "bz2_1", "xz_sized", "xz_4k")
STEP = 256
IN_STEP = 64


def _ceil_log2(n: int) -> int:
    return max(0, (n - 1).bit_length())


def _zlib(data: bytes, wbits: int) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, wbits)
    return c.compress(data) + c.flush()


def _xz(data: bytes, dict_size: int) -> bytes:
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": dict_size}]
    return lzma.compress(data, format=lzma.FORMAT_XZ, filters=filters)


def encode(data: bytes, action: int) -> bytes:
    if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < len(ACTIONS):
        raise ValueError(f"action must be an int in 0..{len(ACTIONS) - 1}, got {action!r}")
    n = len(data)
    if action == 0:
        body = data
    elif action == 1:
        body = _zlib(data, min(15, max(9, _ceil_log2(n))))
    elif action == 2:
        body = _zlib(data, 9)
    elif action == 3:
        body = bz2.compress(data, 1)
    elif action == 4:
        body = _xz(data, max(4096, 1 << _ceil_log2(n)))
    else:
        body = _xz(data, 4096)
    return bytes([action]) + body


def _stream(make, body: bytes):
    """Yield decoded chunks of at most STEP bytes; input arrives IN_STEP bytes at a time.

    Small slices keep the library's internal input copies tiny, so a traced peak is decoder state
    (window, tables, dictionary) plus at most one step of buffers.
    """
    dec = make()
    for i in range(0, len(body), IN_STEP):
        data = body[i : i + IN_STEP]
        while True:
            out = dec.decompress(data, STEP)
            if out:
                yield out
            if dec.eof:
                return
            if hasattr(dec, "needs_input"):
                if dec.needs_input:
                    break
                data = b""
            else:
                data = dec.unconsumed_tail
                if not data and len(out) < STEP:
                    break
    raise ValueError("truncated stream")


def bz2_decoder_bytes(body: bytes) -> int:
    if body[:3] != b"BZh" or not body[3:4].isdigit() or not b"1" <= body[3:4] <= b"9":
        raise ValueError("not a bzip2 stream")
    return 100_000 + 4 * 100_000 * int(body[3:4])


def decode_cost(blob: bytes) -> tuple[str, int, float]:
    """Return (sha256 of decoded bytes, decoded length, peak decoder memory in KiB). Library errors become ValueError."""
    try:
        return _decode_cost(blob)
    except (OSError, EOFError, zlib.error, lzma.LZMAError) as exc:
        raise ValueError(f"invalid stream: {exc}") from exc


def _decode_cost(blob: bytes) -> tuple[str, int, float]:
    if not blob:
        raise ValueError("empty blob")
    action, body = blob[0], blob[1:]
    if action == 0:
        return hashlib.sha256(body).hexdigest(), len(body), 0.0
    if action == 3:
        h, n = hashlib.sha256(), 0
        for part in _stream(bz2.BZ2Decompressor, body):
            h.update(part)
            n += len(part)
        return h.hexdigest(), n, bz2_decoder_bytes(body) / 1024
    if action in (1, 2):
        wbits = 15
    elif action in (4, 5):
        wbits = None
    else:
        raise ValueError(f"unknown action {action}")
    make = (lambda: zlib.decompressobj(0)) if wbits else (lambda: lzma.LZMADecompressor(format=lzma.FORMAT_XZ))
    was = tracemalloc.is_tracing()
    if was:
        raise RuntimeError("decode_cost must own tracemalloc")
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        h, n = hashlib.sha256(), 0
        for part in _stream(make, body):
            h.update(part)
            n += len(part)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    return h.hexdigest(), n, peak / 1024


def measure(data: bytes) -> dict:
    """Encode with every action, decode twice, verify identity and equal accounting; fail loud otherwise."""
    digest = hashlib.sha256(data).hexdigest()
    sizes, mems = [], []
    for a in range(len(ACTIONS)):
        blob = encode(data, a)
        first = decode_cost(blob)
        second = decode_cost(blob)
        if first != second:
            raise ValueError(f"nondeterministic decoder accounting for action {a}")
        if first[0] != digest or first[1] != len(data):
            raise ValueError(f"round trip failed for action {ACTIONS[a]}")
        sizes.append(len(blob))
        mems.append(first[2])
    return {"b": sizes, "m": mems}
