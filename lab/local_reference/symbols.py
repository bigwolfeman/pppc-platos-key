"""32 checkable rule families over eight categorical symbols (see the local-reference-transfer plan).

``x`` is a list of eight independent symbols, each uniform over "a", "b", "c", "d". Every rule maps it to a plain
int. Displayed expressions use builtins only. ``compute`` mirrors the displayed expression; ``check`` is an
independent implementation using different logic. Bin edges were frozen from development data only
(``dev_inputs``, its own ``random.Random(418)``); no model output or future draw was consulted.
"""

# ruff: noqa: RUF007  (displayed expressions cannot import itertools.pairwise)
import random
from collections.abc import Callable

from lab.local_reference.rules import Rule

SYMBOLS = "abcd"
LENGTH = 8
DEV_SEED = 418


def dev_inputs(n: int) -> list[list[str]]:
    """First ``n`` development inputs from the private development stream."""
    rng = random.Random(DEV_SEED)
    return [[rng.choice(SYMBOLS) for _ in range(LENGTH)] for _ in range(n)]


def _after_first(x: list[str]) -> int:
    order = "abcd"
    start = 0
    while order[start] != x[0]:
        start += 1
    target = order[(start + 1) % 4]
    return len([c for c in x if c == target])


def _cycle_steps(x: list[str]) -> int:
    nxt = {"a": "b", "b": "c", "c": "d", "d": "a"}
    return len([i for i in range(7) if nxt[x[i]] == x[i + 1]])


def _turning(x: list[str]) -> int:
    signs = [(x[i + 1] > x[i]) - (x[i + 1] < x[i]) for i in range(7)]
    return len([i for i in range(6) if signs[i] * signs[i + 1] == -1])


def _monotone_triples(x: list[str]) -> int:
    signs = [(x[i + 1] > x[i]) - (x[i + 1] < x[i]) for i in range(7)]
    return len([i for i in range(6) if signs[i] == signs[i + 1] != 0])


def _repeat_runs(x: list[str]) -> int:
    total, i = 0, 0
    while i < 8:
        j = i
        while j + 1 < 8 and x[j + 1] == x[i]:
            j += 1
        total += j > i
        i = j + 1
    return total


def _longest_equal_run(x: list[str]) -> int:
    best = run = 1
    for i in range(1, 8):
        run = run + 1 if x[i] == x[i - 1] else 1
        best = max(best, run)
    return best


def _first_descent(x: list[str]) -> int:
    i = 1
    while i < 8 and x[i] >= x[i - 1]:
        i += 1
    return i


def _half_crossings(x: list[str]) -> int:
    side = [c in "cd" for c in x]
    return sum(1 for i in range(7) if side[i] ^ side[i + 1])


def _distinct_moves(x: list[str]) -> int:
    seen: set[str] = set()
    for i in range(7):
        if x[i] != x[i + 1]:
            seen.add(x[i] + x[i + 1])
    return len(seen)


def _repeated_bigrams(x: list[str]) -> int:
    seen: set[str] = set()
    total = 0
    for i in range(7):
        pair = x[i] + x[i + 1]
        total += pair in seen
        seen.add(pair)
    return total


def _aba(x: list[str]) -> int:
    return len([i for i in range(6) if x[i] == x[i + 2] and x[i + 1] != x[i]])


def _triple_windows(x: list[str]) -> int:
    total = 0
    for i in range(6):
        a, b, c = x[i : i + 3]
        total += a != b and b != c and a != c
    return total


def _max_autocorr(x: list[str]) -> int:
    best = 0
    for lag in range(1, 5):
        best = max(best, len([i for i in range(8 - lag) if x[i] == x[i + lag]]))
    return best


def _mirror(x: list[str]) -> int:
    return len([i for i in range(8) if i < 7 - i and x[i] == x[7 - i]])


def _pair_count(x: list[str]) -> int:
    return sum(n * (n - 1) // 2 for n in (len([c for c in x if c == s]) for s in SYMBOLS))


def _singletons(x: list[str]) -> int:
    return len([s for s in SYMBOLS if len([c for c in x if c == s]) == 1])


def _half_overlap(x: list[str]) -> int:
    total = 0
    for s in SYMBOLS:
        left = len([c for c in x[:4] if c == s])
        right = len([c for c in x[4:] if c == s])
        total += min(left, right)
    return total


def _first_repeat(x: list[str]) -> int:
    seen: set[str] = set()
    for i, c in enumerate(x):
        if c in seen:
            return i
        seen.add(c)
    return 8


def _first_symbol_last(x: list[str]) -> int:
    i = 7
    while x[i] != x[0]:
        i -= 1
    return i


def _inversions(x: list[str]) -> int:
    total = 0
    for j in range(1, 8):
        total += len([c for c in x[:j] if c > x[j]])
    return total


def _misplaced(x: list[str]) -> int:
    ordered = [s for s in SYMBOLS for c in x if c == s]
    return 8 - len([i for i in range(8) if ordered[i] == x[i]])


def _cross_half(x: list[str]) -> int:
    wins = losses = 0
    for d in x[4:]:
        wins += len([c for c in x[:4] if c > d])
        losses += len([c for c in x[:4] if c < d])
    return wins - losses


def _records(x: list[str]) -> int:
    top, total = "", 0
    for c in x:
        if c > top:
            total += 1
            top = c
    return total


def _below_mode(x: list[str]) -> int:
    counts = {s: len([c for c in x if c == s]) for s in SYMBOLS}
    best = max(counts.values())
    mode = next(c for c in x if counts[c] == best)
    return len([c for c in x if c < mode])


def _below_upper_median(x: list[str]) -> int:
    ordered = [s for s in SYMBOLS for c in x if c == s]
    pivot = ordered[4]
    return len([c for c in x if c < pivot])


def _new_in_second_half(x: list[str]) -> int:
    return len([s for s in SYMBOLS if s in x[4:] and s not in x[:4]])


def _parity_split(x: list[str]) -> int:
    return len([s for s in SYMBOLS if (s in x[0::2]) != (s in x[1::2])])


def _first_symbol_positions(x: list[str]) -> int:
    total = 0
    for i in range(8):
        if x[i] == x[0]:
            total += i
    return total


def _longest_two_symbol(x: list[str]) -> int:
    best = 0
    for i in range(8):
        seen: set[str] = set()
        for j in range(i, 8):
            seen.add(x[j])
            if len(seen) > 2:
                break
            best = max(best, j - i + 1)
    return best


def _novel_within_two(x: list[str]) -> int:
    total = 1
    for i in range(1, 8):
        total += x[i] != x[i - 1] and (i < 2 or x[i] != x[i - 2])
    return total


def _count_spread(x: list[str]) -> int:
    counts = [len([c for c in x if c == s]) for s in SYMBOLS]
    counts.sort()
    return counts[-1] - counts[0]


def _last_max_index(x: list[str]) -> int:
    top = next(s for s in "dcba" if s in x)
    return max(i for i in range(8) if x[i] == top)


_SPECS: tuple[tuple[str, str, Callable[[list[str]], int], Callable[[list[str]], int]], ...] = (
    (
        "successor_of_first",
        'sum(c == dict(zip("abcd", "bcda"))[x[0]] for c in x)',
        lambda x: sum(c == dict(zip("abcd", "bcda"))[x[0]] for c in x),
        _after_first,
    ),
    (
        "turning_triples",
        "sum(x[i] < x[i + 1] > x[i + 2] or x[i] > x[i + 1] < x[i + 2] for i in range(6))",
        lambda x: sum(x[i] < x[i + 1] > x[i + 2] or x[i] > x[i + 1] < x[i + 2] for i in range(6)),
        _turning,
    ),
    (
        "monotone_triples",
        "sum(x[i] < x[i + 1] < x[i + 2] or x[i] > x[i + 1] > x[i + 2] for i in range(6))",
        lambda x: sum(x[i] < x[i + 1] < x[i + 2] or x[i] > x[i + 1] > x[i + 2] for i in range(6)),
        _monotone_triples,
    ),
    (
        "repeat_runs",
        "sum(x[i] == x[i + 1] and (i == 0 or x[i - 1] != x[i]) for i in range(7))",
        lambda x: sum(x[i] == x[i + 1] and (i == 0 or x[i - 1] != x[i]) for i in range(7)),
        _repeat_runs,
    ),
    (
        "longest_equal_run",
        "max(k for k in range(1, 9) for i in range(9 - k) if x[i:i + k] == [x[i]] * k)",
        lambda x: max(k for k in range(1, 9) for i in range(9 - k) if x[i : i + k] == [x[i]] * k),
        _longest_equal_run,
    ),
    (
        "novel_within_two",
        "sum(x[i] not in x[max(0, i - 2):i] for i in range(8))",
        lambda x: sum(x[i] not in x[max(0, i - 2) : i] for i in range(8)),
        _novel_within_two,
    ),
    (
        "first_descent",
        "next((i for i in range(1, 8) if x[i] < x[i - 1]), 8)",
        lambda x: next((i for i in range(1, 8) if x[i] < x[i - 1]), 8),
        _first_descent,
    ),
    (
        "cycle_steps",
        'sum((a, b) in {("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")} for a, b in zip(x, x[1:]))',
        lambda x: sum((a, b) in {("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")} for a, b in zip(x, x[1:])),
        _cycle_steps,
    ),
    (
        "half_crossings",
        'sum((a < "c") != (b < "c") for a, b in zip(x, x[1:]))',
        lambda x: sum((a < "c") != (b < "c") for a, b in zip(x, x[1:])),
        _half_crossings,
    ),
    (
        "distinct_moves",
        "len({(a, b) for a, b in zip(x, x[1:]) if a != b})",
        lambda x: len({(a, b) for a, b in zip(x, x[1:]) if a != b}),
        _distinct_moves,
    ),
    (
        "repeated_bigrams",
        "sum((x[i], x[i + 1]) in list(zip(x, x[1:]))[:i] for i in range(7))",
        lambda x: sum((x[i], x[i + 1]) in list(zip(x, x[1:]))[:i] for i in range(7)),
        _repeated_bigrams,
    ),
    (
        "aba_motifs",
        "sum(x[i] == x[i + 2] != x[i + 1] for i in range(6))",
        lambda x: sum(x[i] == x[i + 2] != x[i + 1] for i in range(6)),
        _aba,
    ),
    (
        "triple_windows",
        "sum(len(set(x[i:i + 3])) == 3 for i in range(6))",
        lambda x: sum(len(set(x[i : i + 3])) == 3 for i in range(6)),
        _triple_windows,
    ),
    (
        "count_spread",
        'max(map(x.count, "abcd")) - min(map(x.count, "abcd"))',
        lambda x: max(map(x.count, "abcd")) - min(map(x.count, "abcd")),
        _count_spread,
    ),
    (
        "max_autocorrelation",
        "max(sum(a == b for a, b in zip(x, x[k:])) for k in range(1, 5))",
        lambda x: max(sum(a == b for a, b in zip(x, x[k:])) for k in range(1, 5)),
        _max_autocorr,
    ),
    (
        "symbol_mirror_matches",
        "sum(x[i] == x[7 - i] for i in range(4))",
        lambda x: sum(x[i] == x[7 - i] for i in range(4)),
        _mirror,
    ),
    (
        "equal_pairs",
        "sum(x[i] == x[j] for i in range(8) for j in range(i))",
        lambda x: sum(x[i] == x[j] for i in range(8) for j in range(i)),
        _pair_count,
    ),
    (
        "singleton_symbols",
        "sum(x.count(c) == 1 for c in x)",
        lambda x: sum(x.count(c) == 1 for c in x),
        _singletons,
    ),
    (
        "half_overlap",
        'sum(min(x[:4].count(c), x[4:].count(c)) for c in "abcd")',
        lambda x: sum(min(x[:4].count(c), x[4:].count(c)) for c in "abcd"),
        _half_overlap,
    ),
    (
        "last_max_index",
        "7 - x[::-1].index(max(x))",
        lambda x: 7 - x[::-1].index(max(x)),
        _last_max_index,
    ),
    (
        "first_repeat_index",
        "next((i for i in range(1, 8) if x[i] in x[:i]), 8)",
        lambda x: next((i for i in range(1, 8) if x[i] in x[:i]), 8),
        _first_repeat,
    ),
    (
        "longest_two_symbol_run",
        "max(k for k in range(1, 9) for i in range(9 - k) if len(set(x[i:i + k])) < 3)",
        lambda x: max(k for k in range(1, 9) for i in range(9 - k) if len(set(x[i : i + k])) < 3),
        _longest_two_symbol,
    ),
    (
        "first_symbol_last_index",
        "7 - x[::-1].index(x[0])",
        lambda x: 7 - x[::-1].index(x[0]),
        _first_symbol_last,
    ),
    (
        "inversions",
        "sum(x[i] > x[j] for i in range(8) for j in range(i + 1, 8))",
        lambda x: sum(x[i] > x[j] for i in range(8) for j in range(i + 1, 8)),
        _inversions,
    ),
    (
        "misplaced_vs_sorted",
        "sum(a != b for a, b in zip(x, sorted(x)))",
        lambda x: sum(a != b for a, b in zip(x, sorted(x))),
        _misplaced,
    ),
    (
        "cross_half_dominance",
        "sum((c > d) - (c < d) for c in x[:4] for d in x[4:])",
        lambda x: sum((c > d) - (c < d) for c in x[:4] for d in x[4:]),
        _cross_half,
    ),
    (
        "prefix_records",
        'sum(c > max(x[:i], default="") for i, c in enumerate(x))',
        lambda x: sum(c > max(x[:i], default="") for i, c in enumerate(x)),
        _records,
    ),
    (
        "below_modal_symbol",
        "sum(c < max(x, key=x.count) for c in x)",
        lambda x: sum(c < max(x, key=x.count) for c in x),
        _below_mode,
    ),
    (
        "below_upper_median",
        "sum(c < sorted(x)[4] for c in x)",
        lambda x: sum(c < sorted(x)[4] for c in x),
        _below_upper_median,
    ),
    (
        "new_in_second_half",
        "len(set(x[4:]) - set(x[:4]))",
        lambda x: len(set(x[4:]) - set(x[:4])),
        _new_in_second_half,
    ),
    (
        "parity_split",
        "len(set(x[::2]) ^ set(x[1::2]))",
        lambda x: len(set(x[::2]) ^ set(x[1::2])),
        _parity_split,
    ),
    (
        "first_symbol_positions",
        "sum(i for i, c in enumerate(x) if c == x[0])",
        lambda x: sum(i for i, c in enumerate(x) if c == x[0]),
        _first_symbol_positions,
    ),
)

# key -> (low, high): inclusive middle bin; below low is bin 0, above high is bin 2. Frozen from
# ``dev_inputs(20000)`` by maximizing the smallest bin mass (all bins >= 11%); each rule also admits one-cell edits
# that stay in and that leave the bin (checked on the same development stream).
_BINS: dict[str, tuple[int, int]] = {
    "successor_of_first": (2, 2),
    "turning_triples": (3, 3),
    "monotone_triples": (1, 1),
    "repeat_runs": (1, 1),
    "longest_equal_run": (2, 2),
    "novel_within_two": (5, 5),
    "first_descent": (2, 2),
    "cycle_steps": (2, 2),
    "half_crossings": (4, 4),
    "distinct_moves": (5, 5),
    "repeated_bigrams": (1, 1),
    "aba_motifs": (1, 1),
    "triple_windows": (2, 2),
    "count_spread": (3, 3),
    "max_autocorrelation": (3, 3),
    "symbol_mirror_matches": (1, 1),
    "equal_pairs": (6, 7),
    "singleton_symbols": (1, 1),
    "half_overlap": (2, 2),
    "last_max_index": (5, 6),
    "first_repeat_index": (2, 2),
    "longest_two_symbol_run": (4, 4),
    "first_symbol_last_index": (4, 6),
    "inversions": (9, 12),
    "misplaced_vs_sorted": (5, 5),
    "cross_half_dominance": (-2, 3),
    "prefix_records": (2, 2),
    "below_modal_symbol": (2, 3),
    "below_upper_median": (3, 3),
    "new_in_second_half": (1, 1),
    "parity_split": (2, 2),
    "first_symbol_positions": (5, 8),
}

RULES: tuple[Rule, ...] = tuple(Rule(key, expr, compute, check, *_BINS[key]) for key, expr, compute, check in _SPECS)
