"""Hand-engineered Farm priorities: four closed-form corrections for the frozen constructor.

Role: an arithmetic expert to compare against a neural policy. It plugs into ``lab.farm_search.engine`` only through
``engine.rollout(task, head, adjust=lambda x: expert.adjust(head, x))``. It adds one offset per candidate crop to the
log priority, so ``score = prior + offset``. It never changes which crops are legal, how many seeds are bought, the
number of rollouts, or the tie rule. It reads only the 17 engine features: no crop name, task id, label, data, seed,
model, fit, generated case, search tree or memory between calls. Each candidate's offset depends on that candidate's
own row (rows do not see each other), so the outcome does not depend on which other crops were offered.

Rationale (why not just the four prior heads):
    The priors rank crops by one fixed rate. The game has two regimes. While cash is short (batch q = cash // seed is
    below the free plots), money compounds: a crop's ROI per cycle (gross/seed) is reinvested each harvest. Once the
    plots are full, land is the limit and only net per plot-cycle counts, whatever the seed price. The switch happens
    when compounded capital reaches the plots, so a crop that grows capital fastest early can be a poor land crop. The
    horizon also cuts cycles: a crop makes floor(T / days) cycles, and the leftover T mod days is mostly idle plot time.
    So every head scores a crop by an estimate of final cash for "plant this batch now, then keep planting the same
    crop", in closed form (a fluid model, geometric growth until the plot cap, then constant profit per cycle). The four
    heads differ in the assumptions that are unknown at decision time (how much pending cash returns and is reinvested,
    how many plots exist, how well the leftover tail is filled), which spreads the four proposals over the plausible
    regimes. The best of the four is picked later by the harness, so diversity is the goal, not one forecast.

Decoded state (exact: features are logs of integers, so rounding recovers them):
    seed s = 50 e^f0, days d = 5 e^f1, gross g = 100 e^f2, remaining T = 24 f7, free plots F = 24 f8,
    cash C = F * 50 e^f9, pending gross Gp = (e^f16 - 1)(C + 1), net = g - s,
    q = min(F, C // s) (the batch the engine will buy), n = T // d >= 1 cycles, tail = (T - n d) / d in [0, 1),
    r = g / s > 1.

Pseudocode:
    decode (s, d, g, T, F, C, Gp) from the feature row; q, n, tail, r as above
    plots P = F if Gp == 0 (nothing planted yet: every plot is free)    else max(smallest public size in (16, 24, 28)
              >= F, floor from T: 28 if T >= 24, 24 if T >= 16)         # same P for every crop of the decision
    cap = max(P, F, q)                                                   # plots one crop line can fill
    (the horizon D is never needed: only T = remaining enters, so 16, 24 and 28 day farms use the same code)
    fluid(u0, cap, eta):                                                 # final cash of a crop line
        m = min(n, ceil(log(cap / u0) / log r)) if u0 < cap else 0       # harvests until the line fills the plots
        end = u0 s r^m + (n - m) cap net                                 # compound, then constant profit per cycle
        return end + eta * tail * min(cap, u0 r^m) * net                 # eta = credit for the idle tail
    head 0  balanced     : W = C - q s + fluid(q + 0.5 Gp / s, cap, 0.35) # half the pending cash is reinvested
    head 1  land hold    : W = C + q net (n + 0.5 tail)                   # no growth: this batch only, plots stay as is
    head 2  scarce cash  : W = C - q s + fluid(q,              cap, 0.0)  # pending cash is not reinvested; no tail credit
    head 3  rich pending : W = C - q s + fluid(q + 1.0 Gp / s, cap, 0.75) # all pending cash reinvested; generous tail
    target = log W - 1e-9 * (index of the candidate)                      # first index wins exact ties (alphabetical)
    offset = target - prior_head(row)                                     # prior rederived from the same row, so
                                                                          # prior + offset = target
Prior (engine): head 0 log(net/d), 1 log(net/(s d)), 2 log(log(g/s)/d), 3 log(net n / s).
"""

from __future__ import annotations

import numpy as np

DIM = 17
HEADS = (0, 1, 2, 3)

# (pending cash share reinvested into the crop line, credit for the idle tail) per head; head 1 uses no growth.
_PENDING = {0: 0.5, 2: 0.0, 3: 1.0}
_TAIL = {0: 0.35, 1: 0.5, 2: 0.0, 3: 0.75}
_SIZES = (16.0, 24.0, 28.0)  # public farm sizes (16 or 24 plots; the secondary cohort has 28)
_TIE = 1e-9
_CEIL_EPS = 1e-9


def _check(head: object, features: object) -> tuple[int, np.ndarray]:
    if isinstance(head, bool) or not isinstance(head, (int, np.integer)) or int(head) not in HEADS:
        raise ValueError(f"head must be an int in {HEADS}, got {head!r}")
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != DIM or x.shape[0] < 1:
        raise ValueError(f"features must have shape (n, {DIM}) with n >= 1, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must be finite")
    return int(head), x


def decode(x: np.ndarray) -> dict[str, np.ndarray]:
    """Recover the integer game state of every row from the 17 features (see module docstring)."""
    s = np.rint(50.0 * np.exp(x[:, 0]))
    d = np.rint(5.0 * np.exp(x[:, 1]))
    g = np.rint(100.0 * np.exp(x[:, 2]))
    horizon = np.rint(24.0 * x[:, 7])
    free = np.rint(24.0 * x[:, 8])
    cash = np.rint(free * 50.0 * np.exp(x[:, 9]))
    pending = np.rint((np.exp(x[:, 16]) - 1.0) * (cash + 1.0))
    if np.any(s < 1) or np.any(d < 1) or np.any(g <= s) or np.any(free < 1) or np.any(cash < s):
        raise ValueError("features do not describe an eligible crop (seed, days, gross, free plots or cash)")
    cycles = np.floor(horizon / d)
    if np.any(cycles < 1):
        raise ValueError("features describe a crop that cannot mature before the horizon")
    batch = np.minimum(free, np.floor(cash / s))
    return {
        "seed": s,
        "days": d,
        "gross": g,
        "net": g - s,
        "remaining": horizon,
        "free": free,
        "cash": cash,
        "pending": pending,
        "batch": batch,
        "cycles": cycles,
        "tail": (horizon - cycles * d) / d,
        "ratio": g / s,
    }


def prior(head: int, state: dict[str, np.ndarray]) -> np.ndarray:
    """The engine's log priority for ``head``, rederived from the decoded integers."""
    s, d, net, n = state["seed"], state["days"], state["net"], state["cycles"]
    if head == 0:
        return np.log(net / d)
    if head == 1:
        return np.log(net / (s * d))
    if head == 2:
        return np.log(np.log(state["gross"] / s) / d)
    return np.log(net * n / s)


def _plots(state: dict[str, np.ndarray]) -> np.ndarray:
    """Plots one crop line can fill, the same for every crop of a decision (only F, T and pending > 0 are used).

    Blank farm (no pending cash): every plot is free, so F. Otherwise the smallest public size (16, 24, 28) that fits F,
    raised by a soft floor from the remaining time: a farm with T >= 16 days left lasts at least 17 days (24 plots in
    the public rules) and T >= 24 means a 28 day farm (28 plots). The floor only matters once some plots are busy.
    """
    free, horizon = state["free"], state["remaining"]
    snapped = np.ceil(free - 1e-9)  # larger than every public size: take it as is
    for size in reversed(_SIZES):
        snapped = np.where(free <= size + 1e-9, size, snapped)
    floor = np.where(horizon >= 24, 28.0, np.where(horizon >= 16, 24.0, 0.0))
    plots = np.where(state["pending"] <= 0, free, np.maximum(snapped, floor))
    return np.maximum(np.maximum(plots, free), state["batch"])


def _fluid(state: dict[str, np.ndarray], units: np.ndarray, cap: np.ndarray, tail_credit: float) -> np.ndarray:
    """Final cash of a crop line that starts with ``units`` seeds: compound to ``cap`` plots, then constant profit."""
    n, net, seed = state["cycles"], state["net"], state["seed"]
    log_r = np.log(state["ratio"])
    filling = np.log(np.maximum(cap / units, 1.0)) / log_r
    harvests = np.minimum(n, np.maximum(np.ceil(filling - _CEIL_EPS), 0.0))
    growth = np.exp(harvests * log_r)
    cash = units * seed * growth + (n - harvests) * cap * net
    return cash + tail_credit * state["tail"] * np.minimum(cap, units * growth) * net


def final_cash(head: int, state: dict[str, np.ndarray]) -> np.ndarray:
    """Estimated final cash (>0) of 'plant the batch now, repeat the crop' under the head's assumptions."""
    cash, batch, seed, net = state["cash"], state["batch"], state["seed"], state["net"]
    if head == 1:
        return cash + batch * net * (state["cycles"] + _TAIL[1] * state["tail"])
    units = batch + _PENDING[head] * state["pending"] / seed
    return cash - batch * seed + _fluid(state, units, _plots(state), _TAIL[head])


def adjust(head: int, features: np.ndarray) -> np.ndarray:
    """Additive offsets to the engine's log priority: ``prior + offset = log(final cash) - tiny tie bias``."""
    head, x = _check(head, features)
    state = decode(x)
    target = np.log(final_cash(head, state)) - _TIE * np.arange(len(x))
    offset = target - prior(head, state)
    if not np.all(np.isfinite(offset)):
        raise ValueError("non-finite offset; features are outside the game's range")
    return offset


def describe() -> dict[int, str]:
    """Head names, for reports."""
    return {0: "balanced fluid", 1: "land hold", 2: "scarce cash compounding", 3: "rich pending fluid"}


__all__ = ["DIM", "HEADS", "adjust", "decode", "describe", "final_cash", "prior"]
