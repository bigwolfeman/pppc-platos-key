"""Development-only data until the history hash has been sealed off-machine."""

import ast
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lab.local_reference import run
from lab.local_reference.analysis import freeze, predictions, summarize
from lab.local_reference.world import POOLS, batches, checked, family_set, requests


def fake(k, prompts):
    return {p: ([int(c, 16) for c in run.digest([k, p])[:3]], len(p) // 4) for p in prompts}


def test_development_stream():
    families = family_set(True)
    h = run.record(list(requests(families, True, True)), fake)
    p = list(requests(families, False, True))
    f = run.record(p, fake)
    assert len(h) == 24 and len(p) == 96 and sum(map(len, batches(p).values())) == 378
    assert all("gold" not in x and "y" not in x for x in h)
    before = freeze(h)
    assert freeze([{**x, "x": None, "gold": 2, "y": 754} for x in h]) == before
    original = summarize(f, before, [0, 0, 0])
    assert original["primary"]["n"] == 48
    assert original["primary"]["ci"]["n"] == 6
    assert original["secondary"]["letter_corrected_vs_letter"]["broken"] == 0
    changed = deepcopy(f)
    for r in changed:
        if r["group"] != "primary":
            r["logits"]["name"] = [1, 0, 0]
        else:
            r["logits"]["checked"] = [0, 0, 1]
    assert summarize(changed, before, [0, 0, 0])["primary"] == original["primary"]
    with pytest.raises(ValueError, match="incomplete grid"):
        summarize(f[:-1], before, [0, 0, 0])
    with pytest.raises(ValueError, match="bad history"):
        freeze(h[:-1])
    with pytest.raises(ValueError, match="nonfinite|bad scores"):
        predictions(np.asarray([[np.nan, 1, 2]]))
    assert predictions(np.array([[[4, 4, 1]]]), np.array([[[1, 2, 0]]]))[0].item() == 1
    for case in p:
        if case.group == "primary":
            assert "Verified result" not in case.prompt("chat") and "Verified result" not in case.prompt("letter")
            assert case.prompt("name") == case.prompt("checked").replace(
                f"Verified result: y = {case.record()['y']}.\n", ""
            )
            assert case.prompt("name") != case.prompt("drift")


def test_full_mock_archive(tmp_path, monkeypatch):
    class Mock:
        def __init__(self, host, limit):
            pass

        def __call__(self, batch):
            return list(fake("dummy", batch).values())

    monkeypatch.setattr(run, "ModelScores", Mock)
    monkeypatch.setattr(run, "boundaries", lambda *a: [1, 2, 3])
    host = SimpleNamespace(tok=None, device="cpu", pin=dict)
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda: 0)
    for phase in ("smoke_history", "smoke_future"):
        run.run_stage(tmp_path, phase, host, {})
    out = tmp_path / "smoke_future"
    run.verify(out, "smoke_future", cache=True)
    mem = tmp_path / "smoke_history/memory.json"
    t = json.loads(mem.read_text())
    t["means"]["name"][next(iter(t["means"]["name"]))][0] += 1
    mem.write_text(json.dumps(t))
    with pytest.raises(ValueError, match="bad memory"):
        run.verify(out, "smoke_future")


def test_fresh_ast_inventory():
    families = family_set(False)
    assert len(families) == 128
    from lab.invariance import integer, string

    all_expr = {r.expression for r in integer.RULES + string.RULES} | {
        r.expression for d, r in family_set(True).values()
    }
    for d in POOLS:
        tree = ast.parse((Path("lab/local_reference") / (d + ".py")).read_text())
        specs = next(
            n.value
            for n in tree.body
            if (isinstance(n, ast.AnnAssign) and n.target.id == "_SPECS")
            or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_SPECS")
        )
        assert len(specs.elts) == 32
        for entry in specs.elts:
            key, expr, fn, _ = entry.elts
            assert isinstance(fn, ast.Lambda)
            assert ast.dump(fn.body) == ast.dump(ast.parse(expr.value, mode="eval").body), key.value
            assert families[d + "/" + key.value][1].expression == expr.value
            assert expr.value not in all_expr
            all_expr.add(expr.value)
    p = list(requests(families, False, dev=True))
    assert len(p) == 2048
    for i in range(0, len(p), 16):
        x, s, c = p[i + 9 : i + 12]
        assert x.group == s.group == c.group == "matched"
        assert checked(x.rule, x.x)[1] == checked(s.rule, s.x)[1] != checked(c.rule, c.x)[1]
        for t in (s, c):
            assert np.count_nonzero(np.array(t.x) != np.array(x.x)) == 1


def test_unsealed_future_never_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "family_set", lambda smoke: family_set(True))
    monkeypatch.setattr(run, "verify", lambda *a: {})
    monkeypatch.setattr(run, "requests", lambda *a: pytest.fail("called too early"))
    monkeypatch.delenv("EXPORTED_MEMORY", raising=False)
    with pytest.raises(ValueError, match="not externally sealed"):
        run.run_stage(tmp_path, "future", None, {})


def test_uniform_extremes_and_repetitions():
    from lab.local_reference.world import WIDTHS, shaped

    for d, r in family_set(False).values():
        for v in POOLS[d]:
            x = shaped(d, [v] * WIDTHS[d])
            orig = deepcopy(x)
            checked(r, x)
            assert x == orig
        value = shaped(d, [POOLS[d][j % 2] for j in range(WIDTHS[d])])
        checked(r, value)
