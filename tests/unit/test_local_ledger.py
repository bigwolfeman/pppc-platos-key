import ast
import builtins
import inspect
import random
from collections import Counter

from lab.local_reference import ledger
from lab.local_reference.ledger import _BOUNDS, _SPECS, RULES
from lab.local_reference.rules import Rule

VALUES = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
DEV_SEED = 418  # the only stream used to choose thresholds; tests reuse it, never a fresh seed


def _dev(n: int) -> list[list[int]]:
    rng = random.Random(DEV_SEED)
    return [[rng.choice(VALUES) for _ in range(7)] for _ in range(n)]


def _bin(rule: Rule, y: int) -> int:
    return 0 if y < rule.low else 1 if y <= rule.high else 2


def test_inventory_is_32_distinct_rules():
    assert len(RULES) == 32 and len(_SPECS) == 32
    assert all(isinstance(r, Rule) for r in RULES)
    assert len({r.key for r in RULES}) == 32
    assert len({r.expression for r in RULES}) == 32
    assert set(_BOUNDS) == {r.key for r in RULES}
    for r in RULES:
        assert r.low <= r.high and type(r.low) is int and type(r.high) is int
        assert not r.expression.startswith("y")
        assert len(r.expression) <= 130, r.key
        ast.parse(r.expression, mode="eval")  # one expression; never executed


def test_expressions_use_only_builtins_and_x():
    allowed = set(dir(builtins))
    banned = {"eval", "exec", "compile", "__import__", "open", "globals", "locals", "getattr", "input"}
    for r in RULES:
        tree = ast.parse(r.expression, mode="eval")
        bound = {"x"}
        for node in ast.walk(tree):
            if isinstance(node, ast.comprehension):
                bound |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
            elif isinstance(node, ast.Lambda):
                bound |= {a.arg for a in node.args.args}
            assert not isinstance(node, ast.NamedExpr), r.key
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id in bound or (node.id in allowed and node.id not in banned), (r.key, node.id)
            if isinstance(node, ast.Attribute):
                assert node.attr == "index", (r.key, node.attr)  # only list.index on x


def test_compute_lambdas_mirror_displayed_expressions():
    module = ast.parse(inspect.getsource(ledger))
    specs = next(
        n.value
        for n in module.body
        if (isinstance(n, ast.Assign) and n.targets[0].id == "_SPECS")
        or (isinstance(n, ast.AnnAssign) and n.target.id == "_SPECS")
    )
    assert len(specs.elts) == 32
    for elt, (key, expression, compute, check) in zip(specs.elts, _SPECS, strict=True):
        assert isinstance(elt, ast.Tuple) and len(elt.elts) == 4
        key_node, display_node, lam, _ = elt.elts
        assert isinstance(key_node, ast.Constant) and key_node.value == key
        assert isinstance(display_node, ast.Constant) and display_node.value == expression
        assert isinstance(lam, ast.Lambda) and [a.arg for a in lam.args.args] == ["x"]
        assert ast.dump(lam.body) == ast.dump(ast.parse(expression, mode="eval").body), key
        assert compute is not check


def test_operations_are_structurally_distinct():
    def shape(expr: str) -> str:
        class Strip(ast.NodeTransformer):
            def visit_Constant(self, node):
                return ast.Constant(0) if isinstance(node.value, int) else node

        return ast.dump(Strip().visit(ast.parse(expr, mode="eval")))

    assert len({shape(r.expression) for r in RULES}) == 32  # not merely new constants


def test_source_has_no_randomness_eval_or_model_imports():
    tree = ast.parse(inspect.getsource(ledger))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            assert isinstance(node, ast.ImportFrom) and node.module == "lab.local_reference.rules"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec", "compile", "__import__"}


def test_checkers_agree_with_compute_on_300_random_inputs_and_edges():
    edges = [
        [1] * 7,
        [-1] * 7,
        [5] * 7,
        [-5] * 7,
        [5, -5] * 3 + [5],
        [-5, 5] * 3 + [-5],
        [1, 1, 1, -5, -5, 5, 5],
        [-5, -5, -5, 5, 5, 5, -1],
    ]
    for x in _dev(300) + edges:
        for r in RULES:
            before = list(x)
            value = r.compute(x)
            assert type(value) is int, (r.key, x)
            assert r.check(x) == value, (r.key, x)
            assert x == before, r.key  # neither implementation mutates its input


def test_dev_stream_covers_three_bins_without_tiny_classes():
    dev = _dev(3000)  # prefix of the 20000-draw development stream used to freeze the bounds
    for r in RULES:
        counts = Counter(_bin(r, r.compute(x)) for x in dev)
        assert set(counts) == {0, 1, 2}, r.key
        assert min(counts.values()) / len(dev) >= 0.10, (r.key, counts)
        assert max(counts.values()) / len(dev) <= 0.60, (r.key, counts)


def test_one_cell_change_can_both_stay_and_cross_between_every_bin_pair():
    dev = _dev(250)
    for r in RULES:
        seen = set()
        for x in dev:
            b0 = _bin(r, r.compute(x))
            for i in range(7):
                for v in VALUES:
                    if v != x[i]:
                        y = list(x)
                        y[i] = v
                        b1 = _bin(r, r.compute(y))
                        seen.add("stay" if b1 == b0 else tuple(sorted((b0, b1))))
        assert seen == {"stay", (0, 1), (1, 2), (0, 2)}, (r.key, seen)
