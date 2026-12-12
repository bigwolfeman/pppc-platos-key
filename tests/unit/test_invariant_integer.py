from lab.invariance.integer import RULES

CROSSINGS = ({0, 1}, {1, 2}, {0, 2})


def _bin(rule, y):
    return 0 if y < rule.low else 1 if y <= rule.high else 2


def test_catalogue_is_distinct_and_compact():
    assert len(RULES) == 32
    assert len({r.key for r in RULES}) == 32
    assert len({r.expression for r in RULES}) == 32
    for r in RULES:
        compile(r.expression, r.key, "eval")  # valid Python syntax, never executed
        assert not r.expression.startswith("y")
        assert r.low <= r.high


def test_independent_checks_agree_on_range():
    for r in RULES:
        for x in range(121):
            value = r.compute(x)
            assert type(value) is int, (r.key, x)
            assert r.check(x) == value, (r.key, x)


def test_pairs_cross_requested_bins_with_distinct_inputs():
    for r in RULES:
        assert len(r.pairs) == 3
        xs = [x for pair in r.pairs for x in pair]
        assert len(set(xs)) == 6 and all(type(x) is int and x >= 0 for x in xs), r.key
        for pair, expected in zip(r.pairs, CROSSINGS, strict=True):
            bins = {_bin(r, r.compute(x)) for x in pair}
            assert bins == expected, (r.key, pair)
            assert {_bin(r, r.check(x)) for x in pair} == expected
            assert r.compute(pair[0]) != r.compute(pair[1])
