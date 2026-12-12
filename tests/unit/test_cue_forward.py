import re
from dataclasses import replace

import pytest
from test_scope_intervention import SimTok

from lab.self_cue.materials import SMOKE
from lab.self_cue.measure import check_tokens, measure


@pytest.mark.parametrize("name", ["hybrid", "dense"])
def test_working_hooks_with_tiny_models(request, name):
    m = request.getfixturevalue(name)
    host = replace(m, tok=SimTok(m.model.config.vocab_size))
    assert check_tokens(host.tok, SMOKE, 0) < 512
    results = measure(host, SMOKE, 0, layers=(0, 1))
    assert len(results) == 24
    for i in range(0, len(results), 6):
        cases = results[i : i + 6]
        assert len({r["inferred_scope"] for r in cases}) == len({r["direct_scope"] for r in cases}) == 1
        for row in cases:
            assert row["logits"]["base"] == row["logits"]["self"]
            assert row["direct_scope"] == int(sum(row["direct_margins"]) > 0)
            assert row["inferred_scope"] == int(row["distances"][0] > row["distances"][1])
            assert set(row["logits"]) == {
                "copy0",
                "copy1",
                "base",
                "neutral",
                "default_text",
                "exception_text",
                "self",
                "projection",
            }


def test_two_halves_disjoint_and_no_answers_in_requests():
    from lab.latent_scope.families import FAMILIES
    from lab.self_cue.materials import families, inventory

    assert len(inventory()) == 64
    assert len(families()) == 48
    old = [s.lower() for f in FAMILIES for s in (*f.ordinary, *f.exception)]
    for f in families():
        assert f.condition and not f.condition.lower().startswith("if ")
        for s in (*f.ordinary, *f.exception):
            assert s.lower() not in old and not re.search(r"\b(default|exception|ordinary)\b", s.lower())
            assert all(a.lower() not in s.lower() for a in f.actions)


def test_cue_independent_of_choice_order():
    from lab.latent_scope.intervention import prefix
    from lab.self_cue.measure import variants

    tok = SimTok(256)
    text = prefix(SMOKE, 0, 0, 1, 2, False)
    a, n, classification = variants(tok, text, SMOKE.actions)
    b, m, second = variants(tok, text, SMOKE.actions[::-1])
    assert n == m and classification == second
    for arm in a:
        assert a[arm][0][:n] == b[arm][0][:n]
        assert a[arm][0][n:] != b[arm][0][n:]
