"""Optional raw text feature map: independent of the corpus, calendar, actions and policy."""

import hashlib
import re

import numpy as np


def vector(text):
    if not isinstance(text, str) or len(text) > 8192 or not text.strip():
        raise ValueError("one nonempty request, at most 8192 characters")
    s = " ".join(text.casefold().split())
    words = re.findall(r"[^\W_]+", s)
    x = np.zeros((2, 2048), dtype=np.float64)
    terms = (
        [" ".join(words[i : i + k]) for k in (1, 2) for i in range(len(words) - k + 1)],
        [s[i : i + k] for k in (3, 4, 5) for i in range(len(s) - k + 1)],
    )
    for channel, group in enumerate(terms):
        for term in group:
            h = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "little")
            x[channel, h & 2047] += -1 if h & 2048 else 1
        x[channel] /= max(np.linalg.norm(x[channel]), 1.0e-12)
    length = np.linalg.norm(x)
    if not length:
        raise ValueError("no supported words or trigram features")
    return (x.ravel() / length).astype("f")
