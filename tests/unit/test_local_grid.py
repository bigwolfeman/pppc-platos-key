import ast
import random
from collections import Counter
from pathlib import Path

from lab.invariance import integer as inv_integer
from lab.invariance import string as inv_string
from lab.local_reference import grid
from lab.local_reference.grid import RULES
from lab.local_reference.rules import Rule

SOURCE = Path(grid.__file__).read_text()
DEV = random.Random(418)  # development stream: the same draws that fixed the placements
DEV_GRIDS = [[[DEV.randrange(5) for _ in range(3)] for _ in range(3)] for _ in range(3000)]
CHECK = random.Random(20261212)  # independent stream for agreement tests
CHECK_GRIDS = [[[CHECK.randrange(5) for _ in range(3)] for _ in range(3)] for _ in range(300)]
BOUNDARY_GRIDS = [[[v] * 3 for _ in range(3)] for v in range(5)]
BOUNDARY_GRIDS += [[[0, 4, 0], [4, 0, 4], [0, 4, 0]], [[0, 1, 2], [1, 2, 3], [2, 3, 4]]]
BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, type(ast)) else set(__builtins__)


def _bin(rule, y):
    return 0 if y < rule.low else 1 if y <= rule.high else 2


def _body(source):
    return ast.parse(source, mode="eval").body


def _spec_nodes():
    tree = ast.parse(SOURCE)
    (assign,) = [n for n in tree.body if isinstance(n, ast.AnnAssign | ast.Assign) and _target(n) == "_SPECS"]
    return assign.value.elts


def _target(node):
    target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
    return getattr(target, "id", None)


def test_inventory_is_thirty_two_distinct_frozen_rules():
    assert isinstance(RULES, tuple) and len(RULES) == 32
    assert all(type(r) is Rule for r in RULES)
    assert len({r.key for r in RULES}) == 32
    assert len({r.expression for r in RULES}) == 32
    assert [r.key for r in RULES] == [s[0] for s in grid._SPECS]
    for r in RULES:
        assert type(r.low) is int and type(r.high) is int and r.low <= r.high
    old = {r.key for r in (*inv_integer.RULES, *inv_string.RULES)}
    assert old.isdisjoint(r.key for r in RULES)
    assert {r.expression for r in (*inv_integer.RULES, *inv_string.RULES)}.isdisjoint(r.expression for r in RULES)


def test_specs_are_literal_tuples_of_key_expression_lambda_checker():
    nodes = _spec_nodes()
    assert len(nodes) == 32
    for node in nodes:
        assert isinstance(node, ast.Tuple) and len(node.elts) == 4
        key, expr, fn, checker = node.elts
        assert isinstance(key, ast.Constant) and isinstance(key.value, str)
        assert isinstance(expr, ast.Constant) and isinstance(expr.value, str)
        assert isinstance(fn, ast.Lambda) and [a.arg for a in fn.args.args] == ["x"]
        assert not isinstance(checker, ast.Lambda) or ast.dump(checker.body) != ast.dump(fn.body)


def test_lambdas_mirror_displayed_expression_ast_exactly():
    for node in _spec_nodes():
        key, expr, fn, _ = node.elts
        assert ast.dump(_body(expr.value)) == ast.dump(fn.body), key.value


def test_expressions_are_single_builtin_only_expressions():
    lengths = []
    for r in RULES:
        tree = ast.parse(r.expression, mode="eval")  # parsed, never executed
        assert not r.expression.lstrip().startswith("y") and "\n" not in r.expression
        bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for n in ast.walk(tree):
            assert not isinstance(n, ast.Import | ast.ImportFrom | ast.Lambda | ast.Await | ast.Yield), r.key
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                assert n.id in bound | {"x"} or n.id in BUILTINS, (r.key, n.id)
            if isinstance(n, ast.Attribute):
                assert not n.attr.startswith("_"), r.key
        assert "x" in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        lengths.append(len(r.expression))
    assert max(lengths) <= 170
    assert sum(n <= 130 for n in lengths) >= 16


def test_module_is_model_free_and_never_evaluates_text():
    tree = ast.parse(SOURCE)
    modules = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            modules.update(a.name.split(".")[0] for a in n.names)
        if isinstance(n, ast.ImportFrom):
            modules.add(n.module.split(".")[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            assert n.func.id not in {"eval", "exec", "compile", "__import__", "open"}
    assert modules <= {"collections", "itertools", "lab"}
    assert not {"random", "torch", "transformers", "numpy"} & modules


def test_compute_and_independent_checker_agree_on_300_random_grids():
    for r in RULES:
        for x in CHECK_GRIDS + BOUNDARY_GRIDS:
            snapshot = [row[:] for row in x]
            value, other = r.compute(x), r.check(x)
            assert x == snapshot, r.key  # inputs are never mutated
            assert type(value) is int and type(other) is int, (r.key, x)
            assert value == other, (r.key, x)


def test_rules_are_distinct_computations_not_relabelled_copies():
    columns = [tuple(r.compute(x) for x in CHECK_GRIDS) for r in RULES]
    assert len(set(columns)) == 32
    for r, col in zip(RULES, columns, strict=True):
        assert len(set(col)) >= 3, r.key


def test_frozen_bins_cover_all_three_outcomes_on_development_draws():
    for r in RULES:
        counts = Counter(_bin(r, r.compute(x)) for x in DEV_GRIDS)
        for b in range(3):
            assert counts[b] / len(DEV_GRIDS) >= 0.10, (r.key, dict(counts))


def test_single_cell_edits_can_both_stay_and_cross_bins():
    for r in RULES:
        outcomes = Counter()
        for x in DEV_GRIDS[:150]:
            before = _bin(r, r.compute(x))
            for i in range(3):
                for j in range(3):
                    old = x[i][j]
                    for v in range(5):
                        if v != old:
                            x[i][j] = v
                            after = _bin(r, r.compute(x))
                            x[i][j] = old
                            outcomes["stay" if after == before else frozenset((before, after))] += 1
        assert outcomes["stay"] > 0, r.key
        assert outcomes[frozenset((0, 1))] > 0 and outcomes[frozenset((1, 2))] > 0, (r.key, outcomes)
        assert sum(v for k, v in outcomes.items() if k != "stay") / sum(outcomes.values()) >= 0.15, r.key


def test_known_values_pin_representative_semantics():
    by_key = {r.key: r for r in RULES}
    grid_a = [[0, 1, 2], [3, 4, 0], [1, 2, 3]]
    assert by_key["diag_minus_anti"].compute(grid_a) == (0 + 4 + 3) - (2 + 4 + 1)
    assert by_key["heaviest_row_index"].compute(grid_a) == 1
    assert by_key["transpose_gap"].compute(grid_a) == 2 + 1 + 2
    assert by_key["max_cells_bounding_box"].compute([[4, 0, 0], [0, 0, 0], [0, 0, 4]]) == 9
    assert by_key["largest_high_rectangle"].compute([[3, 4, 0], [4, 3, 0], [0, 0, 0]]) == 4
    assert by_key["largest_high_rectangle"].compute([[0] * 3] * 3) == 0
    assert by_key["sobel_gradient"].compute([[0, 0, 4], [0, 0, 4], [0, 0, 4]]) == 16
