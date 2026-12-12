# ruff: noqa: RUF007, RUF017
# The displayed builtins-only expressions (and the lambdas mirroring them) cannot import pairwise/reduce.
"""Thirty-two checkable spatial-relation rules over 3x3 integer grids.

Each rule maps a nested list ``x`` (3 rows by 3 columns, cells 0 through 4) to a plain
int. The displayed expression uses builtins only and is never executed by this module:
the ``compute`` lambdas mirror the expression AST and ``check`` uses independent logic
(coordinate dictionaries, explicit scans, flattened indexing, explicit kernels).
The (low, high) middle bins are frozen constants chosen on development draws from
``random.Random(418)`` (see ``tests/unit/test_local_grid.py``).
"""

from collections import Counter
from collections.abc import Callable
from itertools import product

from lab.local_reference.rules import Rule

_DIRS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_KNIGHT = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
_CELLS = tuple(product(range(3), repeat=2))


def _g(x):
    """Coordinate dictionary of the grid."""
    return {(r, c): x[r][c] for r, c in _CELLS}


def _lines(x):
    """Three rows then three columns as lists."""
    g = _g(x)
    return [[g[r, c] for c in range(3)] for r in range(3)] + [[g[r, c] for r in range(3)] for c in range(3)]


def _check_diag_diff(x):
    f = [v for row in x for v in row]
    return (f[0] + f[4] + f[8]) - (f[2] + f[4] + f[6])


def _check_row_col_gap(x):
    rows = [sum(row) for row in x]
    cols = [sum(x[r][c] for r in range(3)) for c in range(3)]
    return max(rows) - min(cols)


def _check_equal_orth(x):
    g = _g(x)
    return sum(1 for (r, c), v in g.items() for dr, dc in ((0, 1), (1, 0)) if g.get((r + dr, c + dc)) == v)


def _check_orth_variation(x):
    g = _g(x)
    total = 0
    for (r, c), v in g.items():
        for dr, dc in ((0, 1), (1, 0)):
            if (r + dr, c + dc) in g:
                total += max(v, g[r + dr, c + dc]) - min(v, g[r + dr, c + dc])
    return total


def _check_strict_peaks(x):
    g = _g(x)
    count = 0
    for (r, c), v in g.items():
        around = [g[r + dr, c + dc] for dr, dc in _DIRS4 if (r + dr, c + dc) in g]
        count += v > max(around)
    return count


def _check_top_row(x):
    sums = [x[0][0] + x[0][1] + x[0][2], x[1][0] + x[1][1] + x[1][2], x[2][0] + x[2][1] + x[2][2]]
    best = 0
    for i in (1, 2):
        if sums[i] > sums[best]:
            best = i
    return best


def _check_transpose_gap(x):
    return sum(abs(x[r][c] - x[c][r]) for r in range(3) for c in range(r + 1, 3))


def _check_rot90_overlap(x):
    turned = [list(row) for row in zip(*x[::-1])]
    return sum(x[r][c] * turned[r][c] for r, c in _CELLS)


def _check_equal_diag(x):
    g = _g(x)
    return sum(1 for (r, c), v in g.items() for dr, dc in ((1, 1), (1, -1)) if g.get((r + dr, c + dc)) == v)


def _windows(x):
    g = _g(x)
    return [sum(g[r + a, c + b] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))) for r in (0, 1) for c in (0, 1)]


def _check_window_max(x):
    return max(_windows(x))


def _check_window_spread(x):
    w = _windows(x)
    return max(w) - min(w)


def _check_row_col_peaks(x):
    g = _g(x)
    row_top = {r: max(g[r, c] for c in range(3)) for r in range(3)}
    col_top = {c: max(g[r, c] for r in range(3)) for c in range(3)}
    return sum(1 for (r, c), v in g.items() if v == row_top[r] and v == col_top[c])


def _check_saddles(x):
    g = _g(x)
    count = 0
    for (r, c), v in g.items():
        in_row = [g[r, k] for k in range(3)]
        in_col = [g[k, c] for k in range(3)]
        if v >= max(in_row) and v <= min(in_col):
            count += 1
    return count


def _check_record_highs(x):
    total = 0
    for line in _lines(x):
        best = -1
        for v in line:
            if v > best:
                total += 1
                best = v
    return total


def _check_knight_gap(x):
    g = _g(x)
    return sum(abs(v - g[r + dr, c + dc]) for (r, c), v in g.items() for dr, dc in _KNIGHT if (r + dr, c + dc) in g)


def _check_centre_moment(x):
    return sum(v * (abs(r - 1) + abs(c - 1)) for (r, c), v in _g(x).items())


def _check_shear_moment(x):
    g = _g(x)
    return sum(r * v for (r, c), v in g.items()) - sum(c * v for (r, c), v in g.items())


def _check_rising_run(x):
    total = 0
    for line in _lines(x):
        longest = run = 1
        for a, b in zip(line, line[1:]):
            run = run + 1 if b > a else 1
            longest = max(longest, run)
        total += longest
    return total


def _check_monotone_lines(x):
    count = 0
    for line in _lines(x):
        steps = [b - a for a, b in zip(line, line[1:])]
        if all(s > 0 for s in steps) or all(s < 0 for s in steps):
            count += 1
    return count


def _check_variety_gap(x):
    cross, plus = set(), set()
    for k in range(3):
        cross.update((x[k][k], x[k][2 - k]))
        plus.update((x[1][k], x[k][1]))
    return len(cross) - len(plus)


def _check_equal_sums(x):
    rows = Counter(sum(row) for row in x)
    cols = Counter(sum(col) for col in zip(*x))
    return sum(n * cols[s] for s, n in rows.items())


def _first_where(f, target):
    for k, v in enumerate(f):
        if v == target:
            return k
    raise AssertionError


def _check_cross_of_max(x):
    f = [x[r][c] for r, c in _CELLS]
    r0, c0 = divmod(_first_where(f, max(f)), 3)
    return sum(x[r0]) + sum(x[r][c0] for r in range(3)) - x[r0][c0]


def _check_max_min_distance(x):
    f = [x[r][c] for r, c in _CELLS]
    (r1, c1), (r2, c2) = divmod(_first_where(f, max(f)), 3), divmod(_first_where(f, min(f)), 3)
    return abs(r1 - r2) + abs(c1 - c2)


def _check_plus_sum_peak(x):
    g = _g(x)
    best = -1
    for (r, c), v in g.items():
        best = max(best, v + sum(g[n] for n in ((r + dr, c + dc) for dr, dc in _DIRS4) if n in g))
    return best


def _check_spiral_rises(x):
    order = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (1, 1)]
    walk = [x[r][c] for r, c in order]
    return sum(1 for k in range(8) if walk[k + 1] > walk[k])


def _check_snake_turns(x):
    order = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]
    walk = [x[r][c] for r, c in order]
    sign = [(b > a) - (b < a) for a, b in zip(walk, walk[1:])]
    return sum(1 for p, q in zip(sign, sign[1:]) if p * q == -1)


def _check_reflection_ties(x):
    views = [
        [list(col) for col in zip(*x)],
        [[x[2 - c][2 - r] for c in range(3)] for r in range(3)],
        [row[::-1] for row in x],
        x[::-1],
    ]
    return sum(1 for view in views for r, c in _CELLS if view[r][c] == x[r][c])


def _check_rook_repeats(x):
    g = _g(x)
    count = 0
    for (r, c), v in g.items():
        peers = [g[r, k] for k in range(3) if k != c] + [g[k, c] for k in range(3) if k != r]
        count += v in peers
    return count


def _check_dominance_flips(x):
    count = 0
    for p, q in product(_CELLS, repeat=2):
        if q[0] > p[0] and q[1] > p[1] and x[p[0]][p[1]] > x[q[0]][q[1]]:
            count += 1
    return count


def _check_sobel(x):
    kx = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
    ky = ((-1, -2, -1), (0, 0, 0), (1, 2, 1))
    gx = sum(kx[r][c] * x[r][c] for r, c in _CELLS)
    gy = sum(ky[r][c] * x[r][c] for r, c in _CELLS)
    return abs(gx) + abs(gy)


def _check_big_block(x):
    best = 0
    for r0, r1, c0, c1 in product(range(3), repeat=4):
        solid = all(x[r][c] > 2 for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
        if r1 >= r0 and c1 >= c0 and solid:
            best = max(best, (r1 - r0 + 1) * (c1 - c0 + 1))
    return best


def _check_max_box(x):
    top = max(max(row) for row in x)
    hits = [(r, c) for r, c in _CELLS if x[r][c] == top]
    rows = [r for r, _ in hits]
    cols = [c for _, c in hits]
    return (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)


_SPECS: tuple[tuple[str, str, Callable, Callable], ...] = (
    (
        "diag_minus_anti",
        "sum(x[i][i] - x[i][2 - i] for i in range(3))",
        lambda x: sum(x[i][i] - x[i][2 - i] for i in range(3)),
        _check_diag_diff,
    ),
    (
        "row_col_sum_gap",
        "max(map(sum, x)) - min(map(sum, zip(*x)))",
        lambda x: max(map(sum, x)) - min(map(sum, zip(*x))),
        _check_row_col_gap,
    ),
    (
        "equal_orthogonal_pairs",
        "sum(x[i][j] == x[i + a][j + 1 - a] for i in range(3) for j in range(3) for a in (0, 1) if i + a < 3 and j + 1 - a < 3)",
        lambda x: sum(
            x[i][j] == x[i + a][j + 1 - a]
            for i in range(3)
            for j in range(3)
            for a in (0, 1)
            if i + a < 3 and j + 1 - a < 3
        ),
        _check_equal_orth,
    ),
    (
        "orthogonal_variation",
        "sum(abs(x[i][j] - x[i + a][j + 1 - a]) for i in range(3) for j in range(3) for a in (0, 1) if i + a < 3 and j + 1 - a < 3)",
        lambda x: sum(
            abs(x[i][j] - x[i + a][j + 1 - a])
            for i in range(3)
            for j in range(3)
            for a in (0, 1)
            if i + a < 3 and j + 1 - a < 3
        ),
        _check_orth_variation,
    ),
    (
        "strict_local_peaks",
        "sum(all(x[i][j] > x[a][b] for a in range(3) for b in range(3) if abs(a - i) + abs(b - j) == 1) for i in range(3) for j in range(3))",
        lambda x: sum(
            all(x[i][j] > x[a][b] for a in range(3) for b in range(3) if abs(a - i) + abs(b - j) == 1)
            for i in range(3)
            for j in range(3)
        ),
        _check_strict_peaks,
    ),
    (
        "heaviest_row_index",
        "x.index(max(x, key=sum))",
        lambda x: x.index(max(x, key=sum)),
        _check_top_row,
    ),
    (
        "transpose_gap",
        "sum(abs(x[i][j] - x[j][i]) for i in range(3) for j in range(i))",
        lambda x: sum(abs(x[i][j] - x[j][i]) for i in range(3) for j in range(i)),
        _check_transpose_gap,
    ),
    (
        "rotation_overlap",
        "sum(x[i][j] * x[2 - j][i] for i in range(3) for j in range(3))",
        lambda x: sum(x[i][j] * x[2 - j][i] for i in range(3) for j in range(3)),
        _check_rot90_overlap,
    ),
    (
        "equal_diagonal_pairs",
        "sum(x[i][j] == x[i + 1][j + 1] for i in range(2) for j in range(2)) + sum(x[i][j + 1] == x[i + 1][j] for i in range(2) for j in range(2))",
        lambda x: (
            sum(x[i][j] == x[i + 1][j + 1] for i in range(2) for j in range(2))
            + sum(x[i][j + 1] == x[i + 1][j] for i in range(2) for j in range(2))
        ),
        _check_equal_diag,
    ),
    (
        "best_2x2_window",
        "max(x[i][j] + x[i][j + 1] + x[i + 1][j] + x[i + 1][j + 1] for i in range(2) for j in range(2))",
        lambda x: max(x[i][j] + x[i][j + 1] + x[i + 1][j] + x[i + 1][j + 1] for i in range(2) for j in range(2)),
        _check_window_max,
    ),
    (
        "window_sum_spread",
        "next(max(w) - min(w) for w in [[x[i][j] + x[i][j + 1] + x[i + 1][j] + x[i + 1][j + 1] for i in range(2) for j in range(2)]])",
        lambda x: next(
            max(w) - min(w)
            for w in [[x[i][j] + x[i][j + 1] + x[i + 1][j] + x[i + 1][j + 1] for i in range(2) for j in range(2)]]
        ),
        _check_window_spread,
    ),
    (
        "row_and_column_peaks",
        "sum(x[i][j] == max(x[i]) == max(r[j] for r in x) for i in range(3) for j in range(3))",
        lambda x: sum(x[i][j] == max(x[i]) == max(r[j] for r in x) for i in range(3) for j in range(3)),
        _check_row_col_peaks,
    ),
    (
        "saddle_cells",
        "sum(max(x[i]) == x[i][j] == min(r[j] for r in x) for i in range(3) for j in range(3))",
        lambda x: sum(max(x[i]) == x[i][j] == min(r[j] for r in x) for i in range(3) for j in range(3)),
        _check_saddles,
    ),
    (
        "line_record_highs",
        "sum(v > max(l[:j], default=-1) for l in (*x, *zip(*x)) for j, v in enumerate(l))",
        lambda x: sum(v > max(l[:j], default=-1) for l in (*x, *zip(*x)) for j, v in enumerate(l)),
        _check_record_highs,
    ),
    (
        "knight_move_variation",
        "sum(abs(x[i][j] - x[a][b]) for i in range(3) for j in range(3) for a in range(3) for b in range(3) if abs(i - a) * abs(j - b) == 2)",
        lambda x: sum(
            abs(x[i][j] - x[a][b])
            for i in range(3)
            for j in range(3)
            for a in range(3)
            for b in range(3)
            if abs(i - a) * abs(j - b) == 2
        ),
        _check_knight_gap,
    ),
    (
        "centre_distance_moment",
        "sum(x[i][j] * (abs(i - 1) + abs(j - 1)) for i in range(3) for j in range(3))",
        lambda x: sum(x[i][j] * (abs(i - 1) + abs(j - 1)) for i in range(3) for j in range(3)),
        _check_centre_moment,
    ),
    (
        "shear_moment",
        "sum((i - j) * x[i][j] for i in range(3) for j in range(3))",
        lambda x: sum((i - j) * x[i][j] for i in range(3) for j in range(3)),
        _check_shear_moment,
    ),
    (
        "rising_run_total",
        "sum(3 if l[0] < l[1] < l[2] else 2 if l[0] < l[1] or l[1] < l[2] else 1 for l in (*x, *zip(*x)))",
        lambda x: sum(3 if l[0] < l[1] < l[2] else 2 if l[0] < l[1] or l[1] < l[2] else 1 for l in (*x, *zip(*x))),
        _check_rising_run,
    ),
    (
        "monotone_line_count",
        "sum(l[0] < l[1] < l[2] or l[0] > l[1] > l[2] for l in (*x, *zip(*x)))",
        lambda x: sum(l[0] < l[1] < l[2] or l[0] > l[1] > l[2] for l in (*x, *zip(*x))),
        _check_monotone_lines,
    ),
    (
        "diagonal_vs_plus_variety",
        "len({x[i][i] for i in range(3)} | {x[i][2 - i] for i in range(3)}) - len({x[1][i] for i in range(3)} | {x[i][1] for i in range(3)})",
        lambda x: (
            len({x[i][i] for i in range(3)} | {x[i][2 - i] for i in range(3)})
            - len({x[1][i] for i in range(3)} | {x[i][1] for i in range(3)})
        ),
        _check_variety_gap,
    ),
    (
        "row_column_sum_matches",
        "sum(sum(r) == sum(c) for r in x for c in zip(*x))",
        lambda x: sum(sum(r) == sum(c) for r in x for c in zip(*x)),
        _check_equal_sums,
    ),
    (
        "cross_through_first_max",
        "next(sum(f[i] for i in range(9) if i // 3 == k // 3 or i % 3 == k % 3) for f in [sum(x, [])] for k in [f.index(max(f))])",
        lambda x: next(
            sum(f[i] for i in range(9) if i // 3 == k // 3 or i % 3 == k % 3)
            for f in [sum(x, [])]
            for k in [f.index(max(f))]
        ),
        _check_cross_of_max,
    ),
    (
        "max_to_min_distance",
        "next(abs(a // 3 - b // 3) + abs(a % 3 - b % 3) for f in [sum(x, [])] for a in [f.index(max(f))] for b in [f.index(min(f))])",
        lambda x: next(
            abs(a // 3 - b // 3) + abs(a % 3 - b % 3)
            for f in [sum(x, [])]
            for a in [f.index(max(f))]
            for b in [f.index(min(f))]
        ),
        _check_max_min_distance,
    ),
    (
        "plus_neighbourhood_peak",
        "max(sum(x[a][b] for a in range(3) for b in range(3) if abs(a - i) + abs(b - j) < 2) for i in range(3) for j in range(3))",
        lambda x: max(
            sum(x[a][b] for a in range(3) for b in range(3) if abs(a - i) + abs(b - j) < 2)
            for i in range(3)
            for j in range(3)
        ),
        _check_plus_sum_peak,
    ),
    (
        "spiral_rises",
        "sum(a < b for s in [(*x[0], x[1][2], *x[2][::-1], x[1][0], x[1][1])] for a, b in zip(s, s[1:]))",
        lambda x: sum(a < b for s in [(*x[0], x[1][2], *x[2][::-1], x[1][0], x[1][1])] for a, b in zip(s, s[1:])),
        _check_spiral_rises,
    ),
    (
        "snake_turns",
        "sum((b - a) * (c - b) < 0 for s in [(*x[0], *x[1][::-1], *x[2])] for a, b, c in zip(s, s[1:], s[2:]))",
        lambda x: sum((b - a) * (c - b) < 0 for s in [(*x[0], *x[1][::-1], *x[2])] for a, b, c in zip(s, s[1:], s[2:])),
        _check_snake_turns,
    ),
    (
        "reflection_agreements",
        "sum(x[i][j] == t for i in range(3) for j in range(3) for t in (x[j][i], x[2 - j][2 - i], x[i][2 - j], x[2 - i][j]))",
        lambda x: sum(
            x[i][j] == t
            for i in range(3)
            for j in range(3)
            for t in (x[j][i], x[2 - j][2 - i], x[i][2 - j], x[2 - i][j])
        ),
        _check_reflection_ties,
    ),
    (
        "rook_repeat_cells",
        "sum(x[i][j] in x[i][:j] + x[i][j + 1:] + [r[j] for r in x[:i] + x[i + 1:]] for i in range(3) for j in range(3))",
        lambda x: sum(
            x[i][j] in x[i][:j] + x[i][j + 1 :] + [r[j] for r in x[:i] + x[i + 1 :]] for i in range(3) for j in range(3)
        ),
        _check_rook_repeats,
    ),
    (
        "southeast_inversions",
        "sum(x[i][j] > x[a][b] for i in range(3) for j in range(3) for a in range(i + 1, 3) for b in range(j + 1, 3))",
        lambda x: sum(
            x[i][j] > x[a][b] for i in range(3) for j in range(3) for a in range(i + 1, 3) for b in range(j + 1, 3)
        ),
        _check_dominance_flips,
    ),
    (
        "sobel_gradient",
        "abs(sum(w * (r[2] - r[0]) for w, r in zip((1, 2, 1), x))) + abs(sum(w * (x[2][j] - x[0][j]) for w, j in zip((1, 2, 1), range(3))))",
        lambda x: (
            abs(sum(w * (r[2] - r[0]) for w, r in zip((1, 2, 1), x)))
            + abs(sum(w * (x[2][j] - x[0][j]) for w, j in zip((1, 2, 1), range(3))))
        ),
        _check_sobel,
    ),
    (
        "largest_high_rectangle",
        "max(((b - i) * (d - j) for i in range(3) for j in range(3) for b in range(i + 1, 4) for d in range(j + 1, 4) if min(sum([r[j:d] for r in x[i:b]], [])) > 2), default=0)",
        lambda x: max(
            (
                (b - i) * (d - j)
                for i in range(3)
                for j in range(3)
                for b in range(i + 1, 4)
                for d in range(j + 1, 4)
                if min(sum([r[j:d] for r in x[i:b]], [])) > 2
            ),
            default=0,
        ),
        _check_big_block,
    ),
    (
        "max_cells_bounding_box",
        "next((max(a) - min(a) + 1) * (max(b) - min(b) + 1) for f in [sum(x, [])] for a, b in [zip(*[divmod(k, 3) for k in range(9) if f[k] == max(f)])])",
        lambda x: next(
            (max(a) - min(a) + 1) * (max(b) - min(b) + 1)
            for f in [sum(x, [])]
            for a, b in [zip(*[divmod(k, 3) for k in range(9) if f[k] == max(f)])]
        ),
        _check_max_box,
    ),
)

# Frozen inclusive middle bin per rule: output < low is bin 0, > high is bin 2.
# Chosen on 20000 development draws of random.Random(418): every bin >= 12% there.
_PLACEMENT: dict[str, tuple[int, int]] = {
    "diag_minus_anti": (-1, 1),
    "row_col_sum_gap": (4, 4),
    "equal_orthogonal_pairs": (2, 2),
    "orthogonal_variation": (18, 21),
    "strict_local_peaks": (2, 2),
    "heaviest_row_index": (1, 1),
    "transpose_gap": (4, 5),
    "rotation_overlap": (29, 44),
    "equal_diagonal_pairs": (2, 2),
    "best_2x2_window": (10, 11),
    "window_sum_spread": (4, 5),
    "row_and_column_peaks": (3, 3),
    "saddle_cells": (1, 1),
    "line_record_highs": (10, 10),
    "knight_move_variation": (24, 28),
    "centre_distance_moment": (22, 26),
    "shear_moment": (-2, 2),
    "rising_run_total": (11, 11),
    "monotone_line_count": (1, 1),
    "diagonal_vs_plus_variety": (0, 0),
    "row_column_sum_matches": (1, 1),
    "cross_through_first_max": (10, 12),
    "max_to_min_distance": (2, 2),
    "plus_neighbourhood_peak": (11, 12),
    "spiral_rises": (3, 3),
    "snake_turns": (3, 3),
    "reflection_agreements": (16, 16),
    "rook_repeat_cells": (5, 6),
    "southeast_inversions": (3, 4),
    "sobel_gradient": (6, 8),
    "largest_high_rectangle": (2, 2),
    "max_cells_bounding_box": (2, 4),
}

RULES: tuple[Rule, ...] = tuple(
    Rule(key, expr, compute, check, *_PLACEMENT[key]) for key, expr, compute, check in _SPECS
)
