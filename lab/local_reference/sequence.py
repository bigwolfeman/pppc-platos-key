"""32 authored rules over six integer readings. Expressions are display text only; nothing is evaluated.

Input ``x`` is a list of six integers, each independently uniform on 0..9. Each spec is
``(key, expression, compute, check)``. ``compute`` repeats the expression as a lambda with the
same syntax tree; ``check`` uses different logic (loops, counting, sorting by hand, identities).

``_BOUNDS`` freezes ``(low, high)``: the middle bin is ``low <= y <= high`` and the outer bins
are ``y < low`` and ``y > high``. They were chosen once from development data only
(``random.Random(418)``, 20000 draws): each bin at least ~15% of draws, bins as even as
possible, and a single-cell edit must both stay in and cross out of its bin often enough
(see tests). The grid search is not shipped; the frozen numbers below are the record.
"""
# ruff: noqa: RUF007  (zip(x, x[1:]) keeps displayed expressions builtins-only; pairwise needs an import)

from lab.local_reference.rules import Rule


def _selection_sorted(x: list[int]) -> list[int]:
    rest, out = list(x), []
    while rest:
        m = rest[0]
        for v in rest:
            m = min(m, v)
        rest.remove(m)
        out.append(m)
    return out


def _counts(x: list[int]) -> list[int]:
    c = [0] * 10
    for v in x:
        c[v] += 1
    return c


def _check_middle_pair(x: list[int]) -> int:
    s = _selection_sorted(x)
    return s[2] + s[3]


def _check_gap(x: list[int]) -> int:
    present = [d for d, c in enumerate(_counts(x)) if c]
    return max([b - a for a, b in zip(present, present[1:], strict=False)] or [0])


def _check_prefix_reach(x: list[int]) -> int:
    s = 0
    for i, v in enumerate(x):
        s += v
        if s >= 15:
            return i
    return 6


def _check_prefix_digits(x: list[int]) -> int:
    s = total = 0
    for v in x:
        s += v
        total += s % 10
    return total


def _check_steps(x: list[int]) -> tuple[list[int], list[int]]:
    d = [x[i + 1] - x[i] for i in range(5)]
    return d, [abs(t) for t in d]


def _check_curvature(x: list[int]) -> int:
    d = _check_steps(x)[0]
    return sum(abs(d[i + 1] - d[i]) for i in range(4))


def _check_max_step(x: list[int]) -> int:
    best = 0
    for t in _check_steps(x)[1]:
        best = max(best, t)
    return best


def _check_squared_steps(x: list[int]) -> int:
    return sum(t * t for t in _check_steps(x)[1])


def _check_variance(x: list[int]) -> int:
    pair_total = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair_total += (x[i] - x[j]) ** 2
    return pair_total // 36


def _check_concat(x: list[int]) -> int:
    r = 0
    for v in x:
        r = (r * 10 + v) % 97
    return r


def _first_where(x: list[int], target: int) -> int:
    for i, v in enumerate(x):
        if v == target:
            return i
    raise AssertionError("unreachable")


def _check_extreme_distance(x: list[int]) -> int:
    lo, hi = _first_where(x, min(x)), _first_where(x, max(x))
    return hi - lo if hi >= lo else lo - hi


def _check_top_half(x: list[int]) -> int:
    rest, total = list(x), sum(x)
    for _ in range(3):
        m = min(rest)
        rest.remove(m)
        total -= m
    return total


def _check_chase(x: list[int]) -> int:
    i = x[0] % 6
    j = x[i] % 6
    return x[j]


def _check_above_mean(x: list[int]) -> int:
    mean = sum(x) / 6
    return len([v for v in x if v > mean])


def _check_big_jumps(x: list[int]) -> int:
    return len([t for t in _check_steps(x)[1] if t >= 4])


def _check_inner_spread(x: list[int]) -> int:
    s = _selection_sorted(x)
    return s[4] - s[1]


def _check_max_product(x: list[int]) -> int:
    best = 0
    for i in range(5):
        best = max(best, x[i] * x[i + 1])
    return best


def _check_median_dev(x: list[int]) -> int:
    pivot = _selection_sorted(x)[3]
    return sum(max(v, pivot) - min(v, pivot) for v in x)


def _check_square_mass(x: list[int]) -> int:
    squares = sum(v**2 for v in x)
    return squares // (1 + sum(x))


def _check_window3(x: list[int]) -> int:
    return max(sum(x[i : i + 3]) for i in range(4))


def _check_ramp(x: list[int]) -> int:
    total = 0
    for i in range(6):
        if x[i] > i:
            total += x[i] - i
    return total


_SPECS = (
    (
        "total_variation",
        "sum(abs(a - b) for a, b in zip(x, x[1:]))",
        lambda x: sum(abs(a - b) for a, b in zip(x, x[1:])),
        lambda x: sum(_check_steps(x)[1]),
    ),
    (
        "big_jump_count",
        "sum(abs(a - b) > 3 for a, b in zip(x, x[1:]))",
        lambda x: sum(abs(a - b) > 3 for a, b in zip(x, x[1:])),
        _check_big_jumps,
    ),
    (
        "clipped_position_sum",
        "sum(min(v, i + 2) for i, v in enumerate(x))",
        lambda x: sum(min(v, i + 2) for i, v in enumerate(x)),
        lambda x: sum(v - max(0, v - (i + 2)) for i, v in enumerate(x)),
    ),
    (
        "inner_spread",
        "sorted(x)[4] - sorted(x)[1]",
        lambda x: sorted(x)[4] - sorted(x)[1],
        _check_inner_spread,
    ),
    (
        "position_weighted_sum",
        "sum(i * v for i, v in enumerate(x, 1))",
        lambda x: sum(i * v for i, v in enumerate(x, 1)),
        lambda x: sum(sum(x[k:]) for k in range(6)),
    ),
    (
        "alternating_sum",
        "sum(v * (-1) ** i for i, v in enumerate(x))",
        lambda x: sum(v * (-1) ** i for i, v in enumerate(x)),
        lambda x: sum(x[0::2]) - sum(x[1::2]),
    ),
    (
        "middle_pair_sum",
        "sum(sorted(x)[2:4])",
        lambda x: sum(sorted(x)[2:4]),
        _check_middle_pair,
    ),
    (
        "square_mass_ratio",
        "sum(v * v for v in x) // (sum(x) + 1)",
        lambda x: sum(v * v for v in x) // (sum(x) + 1),
        _check_square_mass,
    ),
    (
        "ramp_excess",
        "sum(v - i for i, v in enumerate(x) if v > i)",
        lambda x: sum(v - i for i, v in enumerate(x) if v > i),
        _check_ramp,
    ),
    (
        "lag3_products",
        "sum(a * b for a, b in zip(x, x[3:]))",
        lambda x: sum(a * b for a, b in zip(x, x[3:])),
        lambda x: x[0] * x[3] + x[1] * x[4] + x[2] * x[5],
    ),
    (
        "prefix_reach_fifteen",
        "next((i for i in range(6) if sum(x[: i + 1]) >= 15), 6)",
        lambda x: next((i for i in range(6) if sum(x[: i + 1]) >= 15), 6),
        _check_prefix_reach,
    ),
    (
        "squared_steps",
        "sum((a - b) ** 2 for a, b in zip(x, x[1:]))",
        lambda x: sum((a - b) ** 2 for a, b in zip(x, x[1:])),
        _check_squared_steps,
    ),
    (
        "above_mean_count",
        "sum(v * 6 > sum(x) for v in x)",
        lambda x: sum(v * 6 > sum(x) for v in x),
        _check_above_mean,
    ),
    (
        "max_adjacent_product",
        "max(a * b for a, b in zip(x, x[1:]))",
        lambda x: max(a * b for a, b in zip(x, x[1:])),
        _check_max_product,
    ),
    (
        "adjacent_max_sum",
        "sum(map(max, x, x[1:]))",
        lambda x: sum(map(max, x, x[1:])),
        lambda x: sum((x[i] + x[i + 1] + abs(x[i] - x[i + 1])) // 2 for i in range(5)),
    ),
    (
        "window3_max_sum",
        "max(a + b + c for a, b, c in zip(x, x[1:], x[2:]))",
        lambda x: max(a + b + c for a, b, c in zip(x, x[1:], x[2:])),
        _check_window3,
    ),
    (
        "concat_mod_97",
        'int("".join(map(str, x))) % 97',
        lambda x: int("".join(map(str, x))) % 97,
        _check_concat,
    ),
    (
        "rank_weighted_sum",
        "sum(i * v for i, v in enumerate(sorted(x)))",
        lambda x: sum(i * v for i, v in enumerate(sorted(x))),
        lambda x: sum(i * v for i, v in enumerate(_selection_sorted(x))),
    ),
    (
        "largest_sorted_gap",
        "max(b - a for a, b in zip(sorted(x), sorted(x)[1:]))",
        lambda x: max(b - a for a, b in zip(sorted(x), sorted(x)[1:])),
        _check_gap,
    ),
    (
        "pair_sum_over_nine",
        "sum(a + b > 9 for a, b in zip(x, x[1:]))",
        lambda x: sum(a + b > 9 for a, b in zip(x, x[1:])),
        lambda x: len([i for i in range(5) if x[i] + x[i + 1] >= 10]),
    ),
    (
        "rise_landing_sum",
        "sum(b for a, b in zip(x, x[1:]) if b > a)",
        lambda x: sum(b for a, b in zip(x, x[1:]) if b > a),
        lambda x: sum(x[i + 1] * (x[i + 1] > x[i]) for i in range(5)),
    ),
    (
        "max_step",
        "max(abs(a - b) for a, b in zip(x, x[1:]))",
        lambda x: max(abs(a - b) for a, b in zip(x, x[1:])),
        _check_max_step,
    ),
    (
        "top_half_sum",
        "sum(sorted(x)[3:])",
        lambda x: sum(sorted(x)[3:]),
        _check_top_half,
    ),
    (
        "curvature_total",
        "sum(abs(a - 2 * b + c) for a, b, c in zip(x, x[1:], x[2:]))",
        lambda x: sum(abs(a - 2 * b + c) for a, b, c in zip(x, x[1:], x[2:])),
        _check_curvature,
    ),
    (
        "mirror_dot_product",
        "sum(a * b for a, b in zip(x, x[::-1]))",
        lambda x: sum(a * b for a, b in zip(x, x[::-1])),
        lambda x: 2 * (x[0] * x[5] + x[1] * x[4] + x[2] * x[3]),
    ),
    (
        "mod3_position_matches",
        "sum(v % 3 == i % 3 for i, v in enumerate(x))",
        lambda x: sum(v % 3 == i % 3 for i, v in enumerate(x)),
        lambda x: len([1 for v, want in zip(x, (0, 1, 2, 0, 1, 2), strict=True) if v % 3 == want]),
    ),
    (
        "parity_switches",
        "sum(a % 2 != b % 2 for a, b in zip(x, x[1:]))",
        lambda x: sum(a % 2 != b % 2 for a, b in zip(x, x[1:])),
        lambda x: len([i for i in range(5) if (x[i] + x[i + 1]) % 2 == 1]),
    ),
    (
        "prefix_sum_digit_total",
        "sum(sum(x[:i]) % 10 for i in range(1, 7))",
        lambda x: sum(sum(x[:i]) % 10 for i in range(1, 7)),
        _check_prefix_digits,
    ),
    (
        "extreme_distance",
        "abs(x.index(max(x)) - x.index(min(x)))",
        lambda x: abs(x.index(max(x)) - x.index(min(x))),
        _check_extreme_distance,
    ),
    (
        "pointer_chase",
        "x[x[x[0] % 6] % 6]",
        lambda x: x[x[x[0] % 6] % 6],
        _check_chase,
    ),
    (
        "variance_floor",
        "(6 * sum(v * v for v in x) - sum(x) ** 2) // 36",
        lambda x: (6 * sum(v * v for v in x) - sum(x) ** 2) // 36,
        _check_variance,
    ),
    (
        "median_deviation_total",
        "sum(abs(v - sorted(x)[3]) for v in x)",
        lambda x: sum(abs(v - sorted(x)[3]) for v in x),
        _check_median_dev,
    ),
)

_BOUNDS: dict[str, tuple[int, int]] = {
    "window3_max_sum": (16, 19),
    "ramp_excess": (13, 17),
    "big_jump_count": (2, 2),
    "clipped_position_sum": (17, 20),
    "inner_spread": (4, 5),
    "square_mass_ratio": (5, 5),
    "lag3_products": (42, 72),
    "max_adjacent_product": (32, 49),
    "median_deviation_total": (12, 14),
    "total_variation": (14, 18),
    "position_weighted_sum": (82, 106),
    "alternating_sum": (-2, 3),
    "middle_pair_sum": (8, 10),
    "prefix_reach_fifteen": (3, 3),
    "squared_steps": (55, 95),
    "above_mean_count": (3, 3),
    "adjacent_max_sum": (29, 34),
    "concat_mod_97": (32, 63),
    "rank_weighted_sum": (86, 101),
    "largest_sorted_gap": (3, 3),
    "pair_sum_over_nine": (2, 2),
    "rise_landing_sum": (12, 16),
    "max_step": (6, 7),
    "top_half_sum": (19, 22),
    "curvature_total": (18, 26),
    "mirror_dot_product": (84, 146),
    "mod3_position_matches": (2, 2),
    "parity_switches": (3, 3),
    "prefix_sum_digit_total": (24, 29),
    "extreme_distance": (2, 2),
    "pointer_chase": (3, 6),
    "variance_floor": (5, 7),
}

RULES = tuple(Rule(key, expr, fn, chk, *_BOUNDS[key]) for key, expr, fn, chk in _SPECS)
