import ast
import builtins
import inspect
from collections import Counter
from pathlib import Path

import pytest

import lab.local_reference.symbols as symbols_module
from lab.local_reference.rules import Rule
from lab.local_reference.symbols import _BINS, _SPECS, RULES, SYMBOLS, dev_inputs

KEYS = [
    "successor_of_first",
    "turning_triples",
    "monotone_triples",
    "repeat_runs",
    "longest_equal_run",
    "novel_within_two",
    "first_descent",
    "cycle_steps",
    "half_crossings",
    "distinct_moves",
    "repeated_bigrams",
    "aba_motifs",
    "triple_windows",
    "count_spread",
    "max_autocorrelation",
    "symbol_mirror_matches",
    "equal_pairs",
    "singleton_symbols",
    "half_overlap",
    "last_max_index",
    "first_repeat_index",
    "longest_two_symbol_run",
    "first_symbol_last_index",
    "inversions",
    "misplaced_vs_sorted",
    "cross_half_dominance",
    "prefix_records",
    "below_modal_symbol",
    "below_upper_median",
    "new_in_second_half",
    "parity_split",
    "first_symbol_positions",
]
DEV = dev_inputs(5000)
EDGES = [list(s) for s in ("aaaaaaaa", "abcdabcd", "dcbadcba", "abababab", "dddddddd", "aabbccdd", "abcdddda")]


def bin_of(y: int, low: int, high: int) -> int:
    return 0 if y < low else 1 if y <= high else 2


def ids(rules):
    return [r.key for r in rules]


def spec_nodes():
    tree = ast.parse(inspect.getsource(symbols_module))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if target is not None and getattr(target, "id", "") == "_SPECS":
            return node.value.elts
    raise AssertionError("_SPECS literal not found")


def test_inventory_and_structure():
    assert isinstance(RULES, tuple) and len(RULES) == 32
    assert all(isinstance(r, Rule) for r in RULES)
    assert [r.key for r in RULES] == KEYS
    assert len({r.expression for r in RULES}) == 32
    assert set(_BINS) == set(KEYS)
    assert [s[0] for s in _SPECS] == KEYS
    for r in RULES:
        assert (r.low, r.high) == _BINS[r.key]
        assert type(r.low) is int and type(r.high) is int and r.low <= r.high


def test_expressions_are_plain_builtin_python_over_x():
    for r in RULES:
        assert len(r.expression) <= 130, r.key
        tree = ast.parse(r.expression, mode="eval")
        assert not r.expression.lstrip().startswith("y")
        stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        assert "x" in loaded and "x" not in stored, r.key
        assert not (loaded - stored - {"x"}) - set(dir(builtins)), r.key
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)]
        assert not any(
            isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("eval", "exec") for n in ast.walk(tree)
        )


def test_expressions_have_distinct_operation_shapes():
    class Mask(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.Constant(value=0)

        def visit_Name(self, node):
            return ast.Name(id="_", ctx=node.ctx)

        def visit_arg(self, node):
            return ast.arg(arg="_")

    shapes = Counter(ast.dump(Mask().visit(ast.parse(r.expression, mode="eval"))) for r in RULES)
    assert len(shapes) == 32


def test_compute_mirrors_displayed_expression_ast():
    elts = spec_nodes()
    assert len(elts) == 32
    for key, node in zip(KEYS, elts, strict=True):
        key_node, expr_node, lam, _ = node.elts
        assert key_node.value == key
        assert isinstance(lam, ast.Lambda) and [a.arg for a in lam.args.args] == ["x"]
        shown = ast.parse(expr_node.value, mode="eval").body
        assert ast.dump(shown) == ast.dump(lam.body), key


def test_module_is_offline_and_never_executes_text():
    source = inspect.getsource(symbols_module)
    assert "eval(" not in source and "exec(" not in source
    tree = ast.parse(source)
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert sorted(imported) == ["collections.abc", "lab.local_reference.rules", "random"]
    assert "torch" not in source and "transformers" not in source and "invariance" not in source
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "random.Random"]
    assert [ast.unparse(c) for c in calls] == ["random.Random(DEV_SEED)"]
    assert symbols_module.DEV_SEED == 418


def test_dev_stream_is_deterministic_and_well_formed():
    assert dev_inputs(10) == dev_inputs(10) == DEV[:10]
    assert all(len(x) == 8 and set(x) <= set(SYMBOLS) for x in DEV)
    freq = Counter(c for x in DEV for c in x)
    assert all(abs(freq[s] / (8 * len(DEV)) - 0.25) < 0.02 for s in SYMBOLS)


@pytest.mark.parametrize("rule", RULES, ids=ids(RULES))
def test_compute_matches_independent_check(rule):
    for x in [*dev_inputs(300), *EDGES]:
        before = list(x)
        y = rule.compute(x)
        assert type(y) is int and type(rule.check(x)) is int
        assert rule.check(x) == y, (rule.key, x)
        assert x == before


@pytest.mark.parametrize("rule", RULES, ids=ids(RULES))
def test_three_bins_have_substantial_mass_on_dev_data(rule):
    bins = Counter(bin_of(rule.compute(x), rule.low, rule.high) for x in DEV)
    assert set(bins) == {0, 1, 2}
    assert min(bins.values()) / len(DEV) >= 0.10, (rule.key, bins)


@pytest.mark.parametrize("rule", RULES, ids=ids(RULES))
def test_one_cell_edits_both_stay_and_cross(rule):
    stay = cross = 0
    for x in DEV[:150]:
        base = bin_of(rule.compute(x), rule.low, rule.high)
        for i in range(8):
            for s in SYMBOLS:
                if s != x[i]:
                    y = [*x[:i], s, *x[i + 1 :]]
                    same = bin_of(rule.compute(y), rule.low, rule.high) == base
                    stay += same
                    cross += not same
    total = stay + cross
    assert stay / total >= 0.2 and cross / total >= 0.1, (rule.key, stay, cross)


def test_every_family_changes_with_some_single_cell_edit_and_uses_every_position_class():
    # no rule is constant, and across rules no cell index is ignored
    touched = set()
    for r in RULES:
        values = {r.compute(x) for x in DEV[:300]}
        assert len(values) >= 4, r.key
        for x in DEV[:100]:
            for i in range(8):
                for s in SYMBOLS:
                    if s != x[i] and r.compute([*x[:i], s, *x[i + 1 :]]) != r.compute(x):
                        touched.add((r.key, i))
    for r in RULES:
        assert len({i for k, i in touched if k == r.key}) >= 4, r.key


def test_expression_sources_do_not_overlap_invariance_inventory():
    from lab.invariance.integer import RULES as INTEGER
    from lab.invariance.string import RULES as STRING

    other = {r.key for r in (*INTEGER, *STRING)} | {r.expression for r in (*INTEGER, *STRING)}
    assert not other & {r.key for r in RULES}
    assert not other & {r.expression for r in RULES}
    assert Path(symbols_module.__file__).name == "symbols.py"
