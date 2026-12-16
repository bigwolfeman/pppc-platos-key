"""Strict parser from a Farm actor prompt to the engine's raw state and 17 features (offline, CPU only).

Home: ``lab/state_map``. The prompt text is the one produced by ``lab.farm_voice.actor.prompt_for``. The parser reads
the prompt text only: no task, id, metadata, label, reward or model. It makes no game, network or GPU call and holds no
randomness. The text templates and the feature formulas below are written out independently of ``actor`` and
``engine``; the unit tests compare them with those modules on invented cases.

Pseudocode:
    parse(text):
        lines = text.split("\\n"); require exactly 4 lines: Crop / Situation / Question / Assessment:
        require every fixed word of the Crop and Situation lines to match the template character for character
        read seed, days, gross, remaining, cash, free, pending as canonical base-10 integers (no sign, no zeros prefix)
        read the catalog: sorted list of (seed, days, gross); require the Crop triple to be in it
        check_raw(raw)                                   # legal engine state, see below
        return float64 [seed, days, gross, remaining, cash, free, pending]

    check_raw(raw):  shape (7,), real dtype, finite, whole numbers in [0, 2**53] (float64 holds them exactly)
        seed >= 1, days >= 1, gross > seed (the engine only offers crops with net > 0),
        days <= remaining (it ripens by the last day), free >= 1, cash >= seed (one seed is affordable), pending >= 0

    engineer(raw):
        check_raw(raw); convert the whole numbers to Python ints (no rounding: a non-whole value is an error)
        net = gross - seed; maxqty = min(free, cash // seed)
        return the 17 engine features with ``math.log`` and integer ``//`` and ``%``, same order and operations as
        ``lab.farm_search.engine._features``: 7 action-only, then 10 context columns

    transplant(left, right):                                   # diagnostic intervention, not a selection rule
        require both (2, 17) finite float64 arrays; the action columns may differ (separate estimates; the caller
        checks that rows name the same actions)
        return copy of left with columns [:, 7:] taken from right
"""

from __future__ import annotations

import math
import re

import numpy as np

RAW_DIM = 7
DIM = 17
ACTION_DIM = 7
MAX_EXACT = 2**53  # every integer in [0, 2**53] is exact in float64

_INT = r"(0|[1-9][0-9]*)"
_TRIPLE = rf"\({_INT}, {_INT}, {_INT}\)"
_QUESTION = "Question: How promising is planting the largest affordable batch of this crop now for final cash?"
_CROP = re.compile(
    rf"Crop: seed cost {_INT} per plot, matures {_INT} days after planting, gross {_INT} per plot at harvest\.",
    re.ASCII,
)
_SITUATION = re.compile(
    rf"Situation: {_INT} days remain after today, cash is {_INT}, {_INT} plots are free, and the pending harvest "
    rf"already planted is expected to sell for {_INT} in total\. The crop catalog lists "
    rf"\(seed cost, maturity days, gross per plot\) for every crop: ({_TRIPLE}(?:, {_TRIPLE})*)\. "
    r"Planting one crop on one free plot costs its seed cost, ripens on day planted plus maturity, and sells for its "
    r"gross; a crop can only be planted if it ripens by the last day, and a batch fills as many free plots as cash "
    r"allows\. Each later planting follows one fixed routine: whenever a plot and cash are free, it plants the "
    r"eligible crop with the best return rate \(gross minus seed cost, per seed cost, per maturity day\), and every "
    r"harvest is sold at once\.",
    re.ASCII,
)
_TRIPLE_ONLY = re.compile(_TRIPLE, re.ASCII)
_ASSESSMENT = "Assessment:"


def _check_ints(seed: int, days: int, gross: int, remaining: int, cash: int, free: int, pending: int) -> None:
    values = (seed, days, gross, remaining, cash, free, pending)
    if any(v > MAX_EXACT for v in values):
        raise ValueError(f"a raw number exceeds 2**53 and would not be exact in float64: {values}")
    if seed < 1 or days < 1:
        raise ValueError(f"seed cost and maturity days must be at least 1: seed={seed}, days={days}")
    if gross <= seed:
        raise ValueError(f"gross must exceed seed cost (net > 0): gross={gross}, seed={seed}")
    if days > remaining:
        raise ValueError(f"the crop cannot ripen by the last day: maturity {days} > remaining {remaining}")
    if free < 1:
        raise ValueError(f"at least one plot must be free: free={free}")
    if cash < seed:
        raise ValueError(f"cash cannot buy one seed: cash={cash}, seed={seed}")
    if pending < 0:
        raise ValueError(f"pending gross must be non-negative: {pending}")


def _ints(raw: object) -> tuple[int, ...]:
    """Validate a raw vector and return its seven values as Python ints; never round."""
    if not isinstance(raw, np.ndarray):
        raise TypeError(f"raw must be a numpy array, got {type(raw).__name__}")
    if raw.shape != (RAW_DIM,):
        raise ValueError(f"raw must have shape ({RAW_DIM},), got {raw.shape}")
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"raw must have an integer or float dtype, got {raw.dtype}")
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"raw must be finite: {raw}")
        if np.any(raw != np.floor(raw)):
            raise ValueError(f"raw must hold whole numbers: {raw}")
    if np.any(raw < 0) or np.any(raw > MAX_EXACT):
        raise ValueError(f"raw numbers must lie in [0, 2**53]: {raw}")
    values = tuple(int(x) for x in raw.tolist())
    _check_ints(*values)
    return values


def parse(text: str) -> np.ndarray:
    """Strictly read the seven public raw numbers; raise ``ValueError`` on any deviation from the prompt template."""
    if not isinstance(text, str):
        raise TypeError(f"prompt must be a str, got {type(text).__name__}")
    lines = text.split("\n")
    if len(lines) != 4:
        raise ValueError(f"prompt must have exactly 4 lines, got {len(lines)}")
    crop, situation, question, assessment = lines
    if question != _QUESTION:
        raise ValueError(f"unexpected Question line: {question!r}")
    if assessment != _ASSESSMENT:
        raise ValueError(f"unexpected last line: {assessment!r}")
    m = _CROP.fullmatch(crop)
    if m is None:
        raise ValueError(f"malformed Crop line: {crop!r}")
    seed, days, gross = (int(g) for g in m.groups())
    s = _SITUATION.fullmatch(situation)
    if s is None:
        raise ValueError("malformed Situation line")
    remaining, cash, free, pending = (int(g) for g in s.groups()[:4])
    catalog = [tuple(int(x) for x in t) for t in _TRIPLE_ONLY.findall(s.group(5))]
    if catalog != sorted(catalog):
        raise ValueError(f"catalog is not sorted: {catalog}")
    if any(a < 1 or b < 1 for a, b, _ in catalog):
        raise ValueError(f"catalog entries need seed cost and maturity of at least 1: {catalog}")
    if (seed, days, gross) not in catalog:
        raise ValueError(f"the Crop triple {(seed, days, gross)} is not in the catalog")
    _check_ints(seed, days, gross, remaining, cash, free, pending)
    return np.array([seed, days, gross, remaining, cash, free, pending], dtype=np.float64)


def engineer(raw: np.ndarray) -> np.ndarray:
    """The 17 engine features of one raw state, from public numbers; exact, no rounding or truncation."""
    seed, days, gross, remaining, cash, free, pending = _ints(raw)
    net = gross - seed
    maxqty = min(free, cash // seed)
    return np.array(
        [
            math.log(seed / 50),
            math.log(days / 5),
            math.log(gross / 100),
            math.log(net / 50),
            math.log(gross / seed),
            math.log(net / days),
            math.log(net / (days * seed)),
            remaining / 24,
            free / 24,
            math.log(cash / (free * 50)),
            days / remaining,
            (remaining // days) / 6,
            (remaining % days) / days,
            maxqty / free,
            maxqty * seed / cash,
            math.log(1 + cash / (free * seed)),
            math.log(1 + pending / (cash + 1)),
        ],
        dtype=np.float64,
    )


def _pair(x: object, name: str) -> np.ndarray:
    if not isinstance(x, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(x).__name__}")
    if x.dtype != np.float64 or x.shape != (2, DIM):
        raise ValueError(f"{name} must be float64 with shape (2, {DIM}), got {x.dtype} {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")
    return x


def transplant(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Diagnostic: left's action columns [:, :7] with right's context columns [:, 7:], as a new array.

    Both inputs hold the two actions in the same row order, which the caller checks. Their action columns may differ
    (separate estimates), so nothing is compared.
    """
    a, b = _pair(left, "left"), _pair(right, "right")
    out = a.copy()
    out[:, ACTION_DIM:] = b[:, ACTION_DIM:]
    return out
