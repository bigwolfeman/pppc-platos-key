import ast
import builtins
import itertools
import random
from pathlib import Path

from lab.invariance import integer, string
from lab.local_reference import sequence
from lab.local_reference.sequence import _BOUNDS, _SPECS, RULES

SOURCE = Path(sequence.__file__)


def _bin(rule, y):
    return 0 if y < rule.low else 1 if y <= rule.high else 2


def _draws(seed, n):
    rng = random.Random(seed)
    return [[rng.randrange(10) for _ in range(6)] for _ in range(n)]


def _edit(x, rng):
    cell = rng.randrange(6)
    new = rng.choice([d for d in range(10) if d != x[cell]])
    return [*x[:cell], new, *x[cell + 1 :]]


def test_inventory_is_32_distinct_compact_rules():
    assert len(RULES) == len(_SPECS) == 32
    assert tuple(r.key for r in RULES) == tuple(s[0] for s in _SPECS)
    assert len({r.key for r in RULES}) == 32
    assert len({r.expression for r in RULES}) == 32
    assert set(_BOUNDS) == {r.key for r in RULES}
    for r in RULES:
        assert 0 < len(r.expression) <= 130, r.key
        assert r.low <= r.high, r.key
        assert r.key.isidentifier()
        assert not r.expression.startswith("y")
        assert callable(r.compute) and callable(r.check)
        assert r.compute is not r.check


def test_expressions_are_single_builtins_only_expressions():
    for r in RULES:
        tree = ast.parse(r.expression, mode="eval")
        bound = {"x"}
        for node in ast.walk(tree):
            assert not isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield)), r.key
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id in bound or hasattr(builtins, node.id), (r.key, node.id)
                assert node.id not in {"eval", "exec", "compile", "open", "__import__"}


def test_expression_shapes_are_structurally_distinct():
    def shape(expr):
        # Names and constants are blanked out, so a new rule can't differ only by constants or index swaps.
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                node.value = 0
            elif isinstance(node, ast.Name) and node.id not in dir(builtins):
                node.id = "v"
        return ast.dump(tree)

    shapes = {r.key: shape(r.expression) for r in RULES}
    assert len(set(shapes.values())) == 32, "two rules differ only in constants or variable names"


def test_lambdas_mirror_displayed_expressions_by_syntax_tree():
    module = ast.parse(SOURCE.read_text())
    specs = next(
        n.value
        for n in module.body
        if isinstance(n, ast.AnnAssign | ast.Assign)
        and "_SPECS" in {getattr(t, "id", None) for t in (n.targets if isinstance(n, ast.Assign) else [n.target])}
    )
    assert len(specs.elts) == 32
    for spec in specs.elts:
        key, expr, fn = spec.elts[:3]
        assert isinstance(key, ast.Constant) and isinstance(expr, ast.Constant)
        assert isinstance(fn, ast.Lambda), key.value
        assert [a.arg for a in fn.args.args] == ["x"]
        shown = ast.parse(expr.value, mode="eval").body
        assert ast.dump(fn.body) == ast.dump(shown), key.value


def test_source_never_evaluates_text_or_uses_models():
    module = ast.parse(SOURCE.read_text())
    for node in ast.walk(module):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec", "compile", "__import__"}
        if isinstance(node, ast.Import):
            raise TypeError("no plain imports expected")
        if isinstance(node, ast.ImportFrom):
            assert node.module == "lab.local_reference.rules"
    assert "random" not in SOURCE.read_text().replace("random.Random(418)", "")


def test_checkers_agree_on_300_random_inputs_and_return_plain_ints():
    for x in _draws(20261212, 300):
        for r in RULES:
            before = list(x)
            value = r.compute(x)
            assert type(value) is int, (r.key, x)
            assert type(r.check(x)) is int, (r.key, x)
            assert r.check(x) == value, (r.key, x)
            assert x == before, r.key


def test_checkers_agree_on_structured_edge_inputs():
    for digits in ((0, 9), (0, 1, 9), (0, 3, 6, 9)):
        for x in map(list, itertools.product(digits, repeat=6)):
            for r in RULES:
                assert r.compute(x) == r.check(x), (r.key, x)
    for x in ([0] * 6, [9] * 6, [0, 1, 2, 3, 4, 5], [9, 8, 7, 6, 5, 4], [5, 5, 5, 5, 5, 5], [0, 9, 0, 9, 0, 9]):
        for r in RULES:
            assert r.compute(x) == r.check(x), (r.key, x)


def test_known_values():
    by_key = {r.key: r for r in RULES}
    x = [0, 2, 7, 1, 6, 8]
    expected = {
        "total_variation": 2 + 5 + 6 + 5 + 2,
        "big_jump_count": 3,
        "inner_spread": 7 - 1,
        "clipped_position_sum": 0 + 2 + 4 + 1 + 6 + 7,
        "lag3_products": 0 * 1 + 2 * 6 + 7 * 8,
        "max_adjacent_product": 8 * 6,
        "median_deviation_total": 6 + 4 + 1 + 5 + 0 + 2,
        "square_mass_ratio": (0 + 4 + 49 + 1 + 36 + 64) // 25,
        "position_weighted_sum": 0 + 4 + 21 + 4 + 30 + 48,
        "alternating_sum": 0 - 2 + 7 - 1 + 6 - 8,
        "middle_pair_sum": 2 + 6,
        "ramp_excess": 1 + 5 + 2 + 3,
        "prefix_reach_fifteen": 4,
        "extreme_distance": 5,
        "pointer_chase": 0,
        "window3_max_sum": 1 + 6 + 8,
    }
    for key, value in expected.items():
        assert by_key[key].compute(x) == value, key


def test_frozen_bins_are_balanced_on_fresh_data():
    # Fresh seed: the bounds were chosen on Random(418), so this is a held-out sanity check.
    xs = _draws(777, 4000)
    for r in RULES:
        counts = [0, 0, 0]
        for x in xs:
            counts[_bin(r, r.compute(x))] += 1
        assert min(counts) >= 0.10 * len(xs), (r.key, counts)


def test_single_cell_edits_both_stay_and_cross_in_both_directions():
    rng = random.Random(9)
    pairs = [(x, _edit(x, rng)) for x in _draws(31, 3000)]
    for r in RULES:
        kinds = {"stay": 0, "01": 0, "12": 0, "02": 0}
        for x, y in pairs:
            a, b = _bin(r, r.compute(x)), _bin(r, r.compute(y))
            kinds["stay" if a == b else "".join(map(str, sorted((a, b))))] += 1
        n = len(pairs)
        assert kinds["stay"] >= 0.25 * n, (r.key, kinds)
        assert kinds["01"] >= 0.02 * n and kinds["12"] >= 0.02 * n, (r.key, kinds)


def test_every_rule_depends_on_inputs_and_uses_wide_enough_output():
    xs = _draws(5, 1000)
    for r in RULES:
        values = {r.compute(x) for x in xs}
        assert len(values) >= 5, r.key


def test_operation_coverage_across_requested_themes():
    text = " ".join(r.expression for r in RULES)
    for needle in ("zip(x, x[1:])", "sorted(", "enumerate(", "index(", "max(", "min(", "abs(", "% "):
        assert needle in text, needle
    # Several rules use three-way windows, ordered statistics, or counted patterns.
    assert sum("x[2:]" in r.expression for r in RULES) >= 2
    assert sum("sorted(" in r.expression for r in RULES) >= 4


def test_catalogue_is_new_relative_to_invariance_rules():
    old = {r.key for r in integer.RULES} | {r.key for r in string.RULES}
    old_expr = {r.expression for r in integer.RULES} | {r.expression for r in string.RULES}
    for r in RULES:
        assert r.key not in old
        assert r.expression not in old_expr
