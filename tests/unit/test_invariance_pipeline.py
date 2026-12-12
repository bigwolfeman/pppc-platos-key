"""Offline checks only; no pretrained weights or outcome-based case selection."""

import ast
import inspect
import json
from collections import Counter
from dataclasses import replace

import pytest

from lab.invariance.render import OLD, calibration, items, prior
from lab.invariance.run import batches, collect, inventory, locked_prior, report


def test_old_labels_not_used(tmp_path):
    path = tmp_path / "unlabelled.jsonl"
    path.write_text(
        "".join(
            json.dumps({"logits": {"base": json.loads(line)["logits"]["base"]}}) + "\n"
            for line in OLD.read_text().splitlines()
        )
    )
    assert prior(path)["bias"] == locked_prior()["bias"]
    assert sum(locked_prior()["bias"]) == pytest.approx(0)
    assert calibration([[1, 3, 2], [5, 7, 6]])["bias"] == [-1.0, 1.0, 0.0]


def test_checker_and_display_have_identical_ast():
    # Never eval fixture text. Resolve only module-level literal substitutions in the authored lambda.
    from lab.invariance import integer, string

    for module in (integer, string):
        code = ast.parse(inspect.getsource(module))
        constants = {
            n.targets[0].id: n.value
            for n in code.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)
        }

        class Resolve(ast.NodeTransformer):
            def visit_Name(self, node, constants=constants):
                return constants.get(node.id, node)

        specs = next(n.value for n in code.body if isinstance(n, ast.AnnAssign) and n.target.id == "_SPECS")
        assert len(specs.elts) == 32
        for spec in specs.elts:
            key, display, func, _ = spec.elts
            assert ast.dump(Resolve().visit(func.body)) == ast.dump(ast.parse(display.value, mode="eval").body), (
                key.value
            )


def test_disjoint_grids_and_presentation():
    main = items(False)
    smoke = items(True)
    assert len(main) == 384 and len(smoke) == 12 and inventory(main) != inventory(smoke)
    assert len({tuple(sorted(q.rule.pairs[q.pair])) for q in main if q.domain == "integer"}) == 96
    assert len({tuple(sorted(q.rule.pairs[q.pair])) for q in main if q.domain == "string"}) == 96
    tasks = [p for _, jobs in batches(main) for *_, p in jobs]
    assert len(set(tasks)) == 6144
    assert not set(tasks).intersection(p for _, jobs in batches(smoke) for *_, p in jobs)
    for d in main:
        assert d.prompt("plain", 0) == replace(d, score=999999).prompt("plain", 0)
        assert d.prompt("clause", 0) != d.prompt("plain", 0)
        assert d.prompt("rename", 0).replace("North", "Red").replace("East", "Blue").replace(
            "West", "Green"
        ) == d.prompt("plain", 0)
        assert d.prompt("view", 1).splitlines()[1:] == d.prompt("plain", 1).splitlines()[1:]
        assert set(map(tuple, d.orders[:3])) & {tuple(x) for x in [d.orders[0], *d.orders[3:5]]} == {tuple(d.orders[0])}
        for k in range(3):
            assert sorted(o[k] for o in d.orders[:3]) == [0, 1, 2]
    assert Counter(d.gold for d in main) == {0: 128, 1: 128, 2: 128}


def test_pipeline_preserves_rows_and_costs():
    order = []

    def scorer(stage, texts):
        order.append(stage)
        return {p: ([float((i + j) % 3) for j in range(3)], 10) for i, p in enumerate(texts)}

    cases = items(True)
    rows = collect(cases, scorer)
    assert order == ["main", "held", "views", "name"]
    r = report(rows, locked_prior())
    assert r["summary"]["n_pairs"] == 6
    costs = r["diagnostics"]["methods"]
    assert costs["balanced"]["tokens"] == 360 and costs["single"]["tokens"] == 120
    assert r["diagnostics"]["reread"] == 12 and costs["selective"]["correct"] == costs["balanced"]["correct"]
    assert json.loads(json.dumps(r, allow_nan=False)) == r
