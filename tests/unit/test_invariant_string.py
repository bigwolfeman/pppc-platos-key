import ast
import inspect
from itertools import product

import pytest

import lab.invariance.string as string_module
from lab.invariance.rules import Rule
from lab.invariance.string import RULES

# compute(x) for the six inputs of each rule, in pair order (first, second of each pair).
EXPECTED = {
    "word_count": (1, 2, 3, 2, 1, 3),
    "count_a": (1, 0, 1, 2, 2, 0),
    "find_e": (-1, 1, 4, 3, -1, 4),
    "ord_sum_mod_17": (7, 2, 8, 12, 15, 3),
    "distinct_chars": (1, 2, 3, 2, 1, 3),
    "ord_range": (4, 0, 6, 10, 8, 0),
    "normalized_length": (2, 3, 4, 3, 2, 4),
    "upper_count": (1, 0, 1, 2, 2, 0),
    "vowel_count": (1, 2, 3, 2, 1, 3),
    "longest_word": (2, 1, 4, 5, 5, 1),
    "adjacent_equal": (0, 1, 3, 2, 0, 3),
    "mirror_matches": (2, 1, 4, 5, 5, 0),
    "vowel_initial_words": (0, 1, 2, 1, 0, 2),
    "first_minus_last": (0, -4, 0, 4, 4, -6),
    "ab_ba_pairs": (0, 1, 3, 1, 0, 3),
    "leading_ab_run": (1, 0, 3, 4, 4, 0),
    "digit_sum": (1, 3, 9, 5, 0, 9),
    "digits_mod_50": (11, 1, 12, 42, 47, 7),
    "letter_runs": (0, 1, 2, 1, 0, 2),
    "first_char_rank": (1, 0, 2, 3, 3, 0),
    "ord_sum_popcount": (3, 4, 6, 5, 3, 6),
    "tail_after_space": (1, 0, 3, 4, 4, 0),
    "last_word_len": (1, 2, 3, 2, 1, 3),
    "ab_collapse_len": (3, 2, 5, 6, 6, 2),
    "ascents": (0, 1, 2, 1, 0, 2),
    "longest_gap_between_a": (2, 1, 2, 3, 3, 1),
    "max_frequency": (1, 2, 3, 2, 1, 3),
    "a_b_product": (1, 0, 2, 3, 3, 0),
    "palindrome_words": (0, 1, 3, 2, 0, 3),
    "duplicate_words": (1, 0, 1, 2, 2, 0),
    "alpha_position_sum": (1, 4, 10, 5, 2, 10),
    "a_span": (1, 0, 1, 2, 2, 0),
}
CROSSINGS = [{0, 1}, {1, 2}, {0, 2}]


def bin_of(y: int, low: int, high: int) -> int:
    return 0 if y < low else 1 if y <= high else 2


def ids(rules):
    return [r.key for r in rules]


def test_inventory_and_distinctness():
    assert isinstance(RULES, tuple) and len(RULES) == 32
    assert all(isinstance(r, Rule) for r in RULES)
    assert [r.key for r in RULES] == list(EXPECTED)
    assert len({r.key for r in RULES}) == 32
    assert len({r.expression for r in RULES}) == 32


def test_expressions_are_valid_python_over_x():
    shapes = set()
    for r in RULES:
        tree = ast.parse(r.expression, mode="eval")
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert "x" in names, r.key
        assert not any(isinstance(n, ast.Assign) for n in ast.walk(tree))
        assert not r.expression.lstrip().startswith("y")
        # constants and the variable are masked, so only operation structure remains
        masked = ast.dump(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant):
                masked = masked.replace(repr(n.value), "_")
        shapes.add(masked)
    assert len(shapes) == 32


def test_module_does_not_execute_text():
    source = inspect.getsource(string_module)
    assert "eval(" not in source and "exec(" not in source


@pytest.mark.parametrize("rule", RULES, ids=ids(RULES))
def test_compute_matches_independent_check(rule):
    for pair in rule.pairs:
        for x in pair:
            y = rule.compute(x)
            assert type(y) is int
            assert type(rule.check(x)) is int
            assert rule.check(x) == y


@pytest.mark.parametrize("rule", RULES, ids=ids(RULES))
def test_pairs_values_and_bins(rule):
    assert isinstance(rule.low, int) and isinstance(rule.high, int)
    assert rule.low <= rule.high
    assert len(rule.pairs) == 3 and all(len(p) == 2 for p in rule.pairs)
    xs = [x for p in rule.pairs for x in p]
    assert len(set(xs)) == 6
    assert all(isinstance(x, str) and x and x.isascii() and len(x) <= 8 for x in xs)
    values = tuple(rule.compute(x) for x in xs)
    assert values == EXPECTED[rule.key]
    assert tuple(rule.check(x) for x in xs) == values
    crossed = [
        {bin_of(rule.compute(a), rule.low, rule.high), bin_of(rule.compute(b), rule.low, rule.high)}
        for a, b in rule.pairs
    ]
    assert crossed == CROSSINGS


def test_pairs_are_small_edits():
    def edit_distance(a: str, b: str) -> int:
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]

    distances = [edit_distance(a, b) for r in RULES for a, b in r.pairs]
    assert max(distances) <= 2
    assert sum(d == 1 for d in distances) >= 75


def test_check_agrees_on_exhaustive_small_strings():
    alphabet = "abeA1 .,"
    strings = ["".join(t) for n in range(1, 5) for t in product(alphabet, repeat=n)]
    for r in RULES:
        tested = 0
        for x in strings:
            try:
                expected = r.compute(x)
            except (ValueError, IndexError):
                continue  # rule undefined here (e.g. no words), nothing to compare
            assert r.check(x) == expected, (r.key, x)
            tested += 1
        assert tested > 500, r.key
