"""Reusable reader for the compiled paired route. NumPy only.

Input: ONE unbatched 4096-vector, the mean over both option orders of the frozen layer-15 state of a prompt.
Activation extraction is not reimplemented here; it needs the frozen host (see README, "Pipeline assumptions").

Pseudocode (same arithmetic as ``lab.paired_route.run.deploy``, written for one vector)::

    g    = gate . x + gate_bias               # one gate shared by all streams
    pos  = values[s, 0] . x + bias            # positive-meaning branch margin
    neg  = values[s, 1] . x + bias            # inverted-meaning branch margin
    fire = g > 0                              # the switch picks the negative branch
    margin = neg if fire else pos
    plan   = "index" (East) if margin > 0 else "scan" (North)

The 32 streams are 32 separately fitted learned readers, not an ensemble: a vector is read by exactly one stream and
margins are never averaged across streams. The committed run assigned families 16*s .. 16*s+15 to stream s.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from . import FAMILIES_PER_STREAM, STREAMS, WIDTH

Branch = Literal["positive", "negative"]
BRANCHES = ("positive", "negative")


class ReaderError(ValueError):
    """Invalid weights, stream, vector or branch. Never swallowed."""


@dataclass(frozen=True)
class Reading:
    stream: int
    gate_score: float
    fires: bool  # the original switch chose the negative branch
    margin_positive: float
    margin_negative: float
    branch: str  # branch actually used: the switch's choice, or the forced one
    forced: bool
    margin: float  # margin of the used branch
    plan: str  # "index" (East) if margin > 0 else "scan" (North)

    @property
    def opposite_margin(self) -> float:
        """Margin of the branch the switch did not choose."""
        return self.margin_positive if self.fires else self.margin_negative


def stream_for_family(family: int) -> int:
    """Stream that read this audit family in the committed run (a coupling of the run, not a rule of the reader)."""
    if isinstance(family, bool) or not isinstance(family, (int, np.integer)) or not 0 <= family < STREAMS * 16:
        raise ReaderError(f"family must be an int in [0, {STREAMS * FAMILIES_PER_STREAM})")
    return int(family) // FAMILIES_PER_STREAM


def two_order_mean(first, second) -> np.ndarray:
    """Average the states of the two option orders of one prompt, in float64, as the committed pipeline did."""
    a, b = _vector(first), _vector(second)
    return (a + b) / 2


def _vector(x) -> np.ndarray:
    arr = np.asarray(x)
    if (
        arr.dtype == object
        or arr.dtype == bool
        or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer))
    ):
        raise ReaderError(f"vector dtype must be real floating or integer, got {arr.dtype}")
    if arr.shape != (WIDTH,):
        raise ReaderError(f"vector must be unbatched with shape ({WIDTH},), got {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ReaderError("vector has NaN or infinite entries")
    return arr


class PortableRoute:
    """Immutable compiled switch: one shared gate and a (positive, negative) value pair for each of 32 streams."""

    def __init__(self, gate, values):
        g, v = np.array(gate, dtype=np.float64), np.array(values, dtype=np.float64)  # copies
        if g.shape != (WIDTH + 1,) or v.shape != (STREAMS, 2, WIDTH + 1):
            raise ReaderError(
                f"expected gate ({WIDTH + 1},) and values ({STREAMS}, 2, {WIDTH + 1}); got {g.shape}, {v.shape}"
            )
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(v))):
            raise ReaderError("weights have NaN or infinite entries")
        g.setflags(write=False)
        v.setflags(write=False)
        self._gate, self._values = g, v

    @classmethod
    def from_npz(cls, path) -> PortableRoute:
        """Load ``compiled.npz`` (arrays ``gate`` and ``values``)."""
        with np.load(Path(path), allow_pickle=False) as d:
            if set(d.files) != {"gate", "values"}:
                raise ReaderError(f"compiled file must hold exactly gate and values, found {sorted(d.files)}")
            return cls(d["gate"], d["values"])

    @property
    def gate(self) -> np.ndarray:
        return self._gate  # read-only

    @property
    def values(self) -> np.ndarray:
        return self._values  # read-only

    def read(self, vector, stream: int, force: Branch | None = None) -> Reading:
        """Read one unbatched vector with one stream. ``force`` overrides the switch with a branch (an intervention)."""
        if isinstance(stream, bool) or not isinstance(stream, (int, np.integer)) or not 0 <= stream < STREAMS:
            raise ReaderError(f"stream must be an int in [0, {STREAMS})")
        if force is not None and force not in BRANCHES:
            raise ReaderError(f"force must be None, 'positive' or 'negative', got {force!r}")
        x = _vector(vector)
        g = float(x @ self._gate[:-1] + self._gate[-1])
        pos, neg = (float(x @ w[:-1] + w[-1]) for w in self._values[int(stream)])
        fires = g > 0
        branch = force or ("negative" if fires else "positive")
        margin = neg if branch == "negative" else pos
        return Reading(
            int(stream), g, bool(fires), pos, neg, branch, force is not None, margin, "index" if margin > 0 else "scan"
        )
