"""32 authored integer rules. Expressions are display text only; nothing is evaluated.

Each spec is (key, expression, compute, check). ``check`` uses a different route
than ``compute``. Bounds and input pairs in ``_PLACEMENT`` were found once by a
bounded, deterministic search over x in 0..40. To avoid repeated pairs, replace collisions in family order
with the nearest unused crossing by |dx|, then |dy|, then numeric order.
"""

import math
from collections.abc import Callable

from lab.invariance.rules import Rule


def _digits(n: int) -> list[int]:
    """Decimal digits, least significant first (0 -> [0])."""
    out = [n % 10]
    n //= 10
    while n:
        out.append(n % 10)
        n //= 10
    return out


def _factor_exponents(n: int) -> list[int]:
    out, p = [], 2
    while n > 1:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if e:
            out.append(e)
        p += 1
    return out


def _sigma(n: int) -> int:
    """Sum of all divisors via the multiplicative prime-power formula."""
    total, p = 1, 2
    while n > 1:
        term = 1
        while n % p == 0:
            n //= p
            term = term * p + 1
        total *= term
        p += 1
    return total


def _mod(n: int, m: int) -> int:
    while n >= m:
        n -= m
    return n


def _kernighan(n: int) -> int:
    count = 0
    while n:
        n &= n - 1
        count += 1
    return count


def _isqrt(n: int) -> int:
    lo, hi = 0, n + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if mid * mid <= n else (lo, mid)
    return lo


def _count_primes(n: int) -> int:
    sieve = [True] * (n + 1)
    for i in range(2, n + 1):
        if sieve[i]:
            for j in range(i * i, n + 1, i):
                sieve[j] = False
    return sum(sieve[2:])


def _gcd12(x: int) -> int:
    a, b = x, 12
    while b:
        a, b = b, a % b
    return a


def _lowbit(x: int) -> int:
    if x == 0:
        return 0
    bit = 1
    while x % 2 == 0:
        x //= 2
        bit *= 2
    return bit


def _gray(x: int) -> int:
    return sum(((x >> i ^ x >> (i + 1)) & 1) << i for i in range(x.bit_length()))


def _reverse(x: int) -> int:
    r = 0
    for d in _digits(x):
        r = r * 10 + d
    return r


def _digit_set_size(x: int) -> int:
    mask = 0
    for d in _digits(x):
        mask |= 1 << d
    return _kernighan(mask)


def _fives(x: int) -> int:
    total = 0
    for n in range(1, x + 1):
        while n % 5 == 0:
            n //= 5
            total += 1
    return total


def _square_mod17(x: int) -> int:
    total = 0
    for i in range(x):  # x^2 = 1 + 3 + ... + (2x - 1)
        total = (total + 2 * i + 1) % 17
    return total


def _bit_length(x: int) -> int:
    k = 0
    while 2**k <= x:
        k += 1
    return k


def _num_digits(n: int) -> int:
    count = 1
    while n >= 10:
        n //= 10
        count += 1
    return count


_SPECS: tuple[tuple[str, str, Callable[[int], int], Callable[[int], int]], ...] = (
    ("square_plus_3", "x * x + 3", lambda x: x * x + 3, lambda x: 3 + sum(2 * i + 1 for i in range(x))),
    ("triangular", "x * (x + 1) // 2", lambda x: x * (x + 1) // 2, lambda x: sum(range(x + 1))),
    (
        "nearest_dozen",
        "min(x % 12, (-x) % 12)",
        lambda x: min(x % 12, (-x) % 12),
        lambda x: min(abs(x - i) for i in range(0, x + 13, 12)),
    ),
    ("reverse_digits", "int(str(x)[::-1])", lambda x: int(str(x)[::-1]), _reverse),
    ("popcount", 'bin(x).count("1")', lambda x: bin(x).count("1"), _kernighan),  # noqa: FURB161
    ("bit_length", "x.bit_length()", lambda x: x.bit_length(), _bit_length),
    ("cube_mod_11", "x ** 3 % 11", lambda x: x**3 % 11, lambda x: ((x % 11) * (x % 11) % 11) * (x % 11) % 11),
    ("odd_sum_to_x", "sum(range(1, x + 1, 2))", lambda x: sum(range(1, x + 1, 2)), lambda x: ((x + 1) // 2) ** 2),
    (
        "divisor_count",
        "sum(x % d == 0 for d in range(1, x + 1))",
        lambda x: sum(x % d == 0 for d in range(1, x + 1)),
        lambda x: 0 if x == 0 else math.prod(e + 1 for e in _factor_exponents(x)),
    ),
    (
        "proper_divisor_sum",
        "sum(d for d in range(1, x) if x % d == 0)",
        lambda x: sum(d for d in range(1, x) if x % d == 0),
        lambda x: 0 if x == 0 else _sigma(x) - x,
    ),
    (
        "gcd_with_12",
        "max(d for d in range(1, 13) if x % d == 0 and 12 % d == 0)",
        lambda x: max(d for d in range(1, 13) if x % d == 0 and 12 % d == 0),
        _gcd12,
    ),
    (
        "prime_count",
        "sum(all(n % p for p in range(2, n)) for n in range(2, x + 1))",
        lambda x: sum(all(n % p for p in range(2, n)) for n in range(2, x + 1)),
        _count_primes,
    ),
    ("gray_code", "x ^ (x >> 1)", lambda x: x ^ (x >> 1), _gray),
    ("lowest_set_bit", "x & -x", lambda x: x & -x, _lowbit),
    ("times_37_mod_100", "x * 37 % 100", lambda x: x * 37 % 100, lambda x: _mod(sum([x] * 37), 100)),
    (
        "multiples_3_or_5",
        "x // 3 + x // 5 - x // 15",
        lambda x: x // 3 + x // 5 - x // 15,
        lambda x: sum(1 for n in range(1, x + 1) if n % 3 == 0 or n % 5 == 0),
    ),
    ("max_digit", "int(max(str(x)))", lambda x: int(max(str(x))), lambda x: max(_digits(x))),
    ("square_length", "len(str(x * x))", lambda x: len(str(x * x)), lambda x: _num_digits(x * x)),
    (
        "weighted_digits",
        "sum(i * int(d) for i, d in enumerate(str(x)))",
        lambda x: sum(i * int(d) for i, d in enumerate(str(x))),
        lambda x: sum(i * d for i, d in enumerate(reversed(_digits(x)))),
    ),
    ("square_last_digit", "x * x % 10", lambda x: x * x % 10, lambda x: (0, 1, 4, 9, 6, 5, 6, 9, 4, 1)[x % 10]),
    (
        "sum_of_squares",
        "sum(i * i for i in range(x + 1))",
        lambda x: sum(i * i for i in range(x + 1)),
        lambda x: x * (x + 1) * (2 * x + 1) // 6,
    ),
    (
        "choose_3",
        "x * (x - 1) * (x - 2) // 6",
        lambda x: x * (x - 1) * (x - 2) // 6,
        lambda x: sum(i * (i - 1) // 2 for i in range(x)),
    ),
    (
        "mod_3_5_7_sum",
        "x % 3 + x % 5 + x % 7",
        lambda x: x % 3 + x % 5 + x % 7,
        lambda x: _mod(x, 3) + _mod(x, 5) + _mod(x, 7),
    ),
    (
        "distinct_square_digits",
        "len(set(str(x * x)))",
        lambda x: len(set(str(x * x))),
        lambda x: _digit_set_size(x * x),
    ),
    (
        "digit_square_sum",
        "sum(int(d) ** 2 for d in str(x))",
        lambda x: sum(int(d) ** 2 for d in str(x)),
        lambda x: sum(d * d for d in _digits(x)),
    ),
    (
        "abs_x_times_x_minus_10",
        "abs(x * (x - 10))",
        lambda x: abs(x * (x - 10)),
        lambda x: x * (x - 10) if x >= 10 else x * (10 - x),
    ),
    (
        "factorial_fives",
        "sum(x // 5 ** k for k in range(1, 6))",
        lambda x: sum(x // 5**k for k in range(1, 6)),
        _fives,
    ),
    (
        "pentagonal",
        "x * (3 * x - 1) // 2",
        lambda x: x * (3 * x - 1) // 2,
        lambda x: sum(3 * i + 1 for i in range(x)),
    ),
    (
        "twos_in_factorial",
        "sum(x >> k for k in range(1, 8))",
        lambda x: sum(x >> k for k in range(1, 8)),
        lambda x: x - _kernighan(x),
    ),
    ("square_mod_17", "x * x % 17", lambda x: x * x % 17, _square_mod17),
    (
        "pair_sums",
        "sum(1 for a in range(x + 1) for b in range(a, x + 1) if a + b == x)",
        lambda x: sum(1 for a in range(x + 1) for b in range(a, x + 1) if a + b == x),
        lambda x: x // 2 + 1,
    ),
    (
        "floor_sqrt",
        "sum(1 for k in range(1, x + 1) if k * k <= x)",
        lambda x: sum(1 for k in range(1, x + 1) if k * k <= x),
        _isqrt,
    ),
)

# key -> (low, high, pairs crossing bins (0,1), (1,2), (0,2)).
_PLACEMENT: dict[str, tuple[int, int, tuple[tuple[int, int], ...]]] = {
    "square_plus_3": (172, 679, ((11, 13), (26, 27), (12, 28))),
    "triangular": (91, 351, ((12, 13), (25, 27), (11, 28))),
    "nearest_dozen": (2, 4, ((0, 2), (4, 5), (7, 11))),
    "reverse_digits": (9, 51, ((8, 9), (15, 16), (19, 20))),
    "popcount": (2, 2, ((2, 3), (10, 11), (31, 32))),
    "bit_length": (5, 5, ((14, 16), (30, 32), (15, 33))),
    "cube_mod_11": (3, 6, ((18, 19), (5, 6), (28, 29))),
    "odd_sum_to_x": (49, 169, ((12, 14), (26, 28), (11, 27))),
    "divisor_count": (3, 4, ((3, 4), (20, 21), (11, 12))),
    "proper_divisor_sum": (3, 15, ((6, 7), (33, 34), (17, 18))),
    "gcd_with_12": (2, 3, ((1, 2), (27, 28), (16, 17))),
    "prime_count": (6, 9, ((11, 14), (27, 29), (12, 30))),
    "gray_code": (13, 26, ((8, 10), (23, 24), (15, 18))),
    "lowest_set_bit": (2, 2, ((13, 14), (4, 6), (35, 36))),
    "times_37_mod_100": (33, 66, ((0, 1), (34, 35), (36, 37))),
    "multiples_3_or_5": (6, 12, ((10, 12), (25, 28), (11, 29))),
    "max_digit": (4, 6, ((32, 34), (39, 40), (29, 30))),
    "square_length": (3, 3, ((9, 11), (31, 33), (8, 32))),
    "weighted_digits": (1, 4, ((30, 31), (14, 15), (18, 20))),
    "square_last_digit": (4, 5, ((21, 22), (24, 25), (7, 9))),
    "sum_of_squares": (819, 6201, ((10, 13), (24, 27), (12, 29))),
    "choose_3": (286, 2600, ((12, 15), (26, 29), (10, 27))),
    "mod_3_5_7_sum": (6, 7, ((22, 23), (24, 26), (37, 38))),
    "distinct_square_digits": (3, 3, ((25, 26), (33, 35), (36, 38))),
    "digit_square_sum": (13, 37, ((21, 23), (34, 36), (28, 30))),
    "abs_x_times_x_minus_10": (39, 416, ((9, 13), (23, 27), (10, 28))),
    "factorial_fives": (3, 6, ((13, 15), (29, 31), (14, 30))),
    "pentagonal": (247, 1001, ((10, 14), (24, 28), (12, 27))),
    "twos_in_factorial": (11, 23, ((13, 16), (27, 30), (12, 31))),
    "square_mod_17": (4, 9, ((32, 33), (38, 39), (6, 8))),
    "pair_sums": (8, 14, ((11, 15), (25, 29), (13, 28))),
    "floor_sqrt": (3, 4, ((6, 9), (23, 25), (8, 26))),
}

RULES: tuple[Rule, ...] = tuple(
    Rule(key, expr, compute, check, *_PLACEMENT[key]) for key, expr, compute, check in _SPECS
)
