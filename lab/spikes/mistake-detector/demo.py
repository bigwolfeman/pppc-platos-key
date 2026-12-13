"""A real pytest transition in an isolated, authored fixture. No external repo or arbitrary command. See NOTES.md."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from detector import Detector, Key, fingerprint
from patch_watch import after_patch, before_patch
from pytest_probe import read_report

BASE = "def rank(rows):\n    return sorted(rows, key=lambda r: -r[0])\n"
FIX = "from operator import itemgetter\ndef rank(rows):\n    return sorted(rows, key=itemgetter(0), reverse=True)\n"
PATCHES = [
    "return sorted(rows, reverse=True)",
    "return list(reversed(sorted(rows)))",
    "return sorted(rows, key=lambda row: (row[0],row[1]), reverse=True)",
]
KEY = Key(
    "demo", "scripted-actor", "ranking", "v1", "pytest-ranking-v1", "sort rewrite", "sort by score only", "effect"
)


def suite(k):
    a = k + 2
    return {
        "tie": [(a, "a"), (a, "b")],
        "other_tie": [(-a, "a"), (-a, "c")],
        "distinct": [(a, "a"), (a + 1, "b")],
        "negative": [(-a, "a"), (-a + 1, "c")],
    }


def check(folder, impl, tests, selected=()):
    folder.mkdir()
    (folder / "ranker.py").write_text(impl)
    (folder / "test_rank.py").write_text(tests)
    rc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pytest",
            "--import-mode=prepend",
            "-q",
            "--junitxml=results.xml",
            *(["test_rank.py::" + name.split("::")[-1] for name in selected] or ["test_rank.py"]),
        ],
        cwd=folder,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
        timeout=30,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode
    report = folder / "results.xml"
    return read_report(report, rc), fingerprint(report.read_bytes())


def run(root):
    db = root / "watch.sqlite"
    results = []
    for k, body in enumerate(PATCHES):
        inputs = suite(k)
        patch = "def rank(rows):\n    " + body + "\n"
        tests = "from ranker import rank\nimport pytest\n"
        for name, items in inputs.items():
            desired = sorted(items, key=lambda r: -r[0])
            tests += f"def test_{name}():\n    assert rank({items!r}) == {desired!r}\n"
        tests += 'def test_unrelated():\n    assert 1 == 2\n\n@pytest.mark.skip(reason="not applicable")\ndef test_missing():\n    pass\n'
        folder = root / str(k)
        folder.mkdir()
        before, b0 = check(folder / "baseline", BASE, tests)
        artifact = fingerprint(json.dumps([BASE, patch, FIX, tests]).encode())
        features = {}
        for test in before:
            name = test.split("::test_")[-1]
            if name in inputs:
                values = [x for x, _ in inputs[name]]
                features[test] = {"equal_scores": len(values) != len(set(values)), "negative_scores": min(values) < 0}
        with Detector(db) as watch:
            pending, priority = before_patch(watch, KEY, f"edit{k}", artifact, before, features)
        # First try the targeted check. Always run the full reference suite independently below.
        fast = None
        if priority:
            quick, _ = check(folder / "screen", patch, tests, priority)
            fast = {"checked": len(quick), "failures": sum(v == "fail" for v in quick.values())}
        after, b1 = check(folder / "after", patch, tests)
        repeat, b2 = check(folder / "repeat", patch, tests)
        alt, b3 = check(folder / "alternative", FIX, tests)
        alt2, b4 = check(folder / "alternate_repeat", FIX, tests)
        with Detector(db) as watch:
            evidence = fingerprint(json.dumps([b0, b1, b2, b3, b4]).encode())
            records = after_patch(
                watch, KEY, pending, artifact, evidence, before, after, repeat, alternative=(alt, alt2)
            )
            ledger = {name.split("::test_")[-1]: r.get("attribution", r["state"]) for name, r in records.items()}
            results.append(
                {
                    "edit": k + 1,
                    "priority": [name.split("::test_")[-1] for name in priority],
                    "fast_check": fast,
                    "observed": ledger,
                    "next": watch.advice(KEY),
                }
            )
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2))
