import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[2] / "lab/spikes/mistake-detector/pytest_probe.py"
_spec = importlib.util.spec_from_file_location("mistake_pytest_probe", _PATH)
probe = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = probe
_spec.loader.exec_module(probe)


def _xml(cases: str, root: str = "testsuite") -> str:
    return f'<?xml version="1.0"?><{root}>{cases}</{root}>'


def _write(tmp_path, text, name="r.xml"):
    p = tmp_path / name
    p.write_bytes(text.encode() if isinstance(text, str) else text)
    return p


def test_read_report_outcomes(tmp_path):
    body = (
        '<testcase classname="t.m" name="ok"/>'
        '<testcase classname="t.m.C" name="bad[1-a]"><failure message="SECRET">trace SECRET</failure></testcase>'
        '<testcase classname="t.m" name="err"><error message="x"/></testcase>'
        '<testcase classname="t.m" name="skip"><skipped/></testcase>'
        '<testcase classname="t.m" name="both"><failure/><skipped/></testcase>'
    )
    got = probe.read_report(_write(tmp_path, _xml(body, "testsuites")), 1)
    assert got == {
        "t.m::ok": "pass",
        "t.m.C::bad[1-a]": "fail",
        "t.m::err": "unknown",
        "t.m::skip": "unknown",
        "t.m::both": "unknown",
    }
    assert "SECRET" not in repr(got)


def test_skip_only_with_returncode_zero(tmp_path):
    body = '<testcase classname="a" name="s"><skipped/></testcase><testcase classname="a" name="p"/>'
    assert probe.read_report(_write(tmp_path, _xml(body)), 0) == {"a::s": "unknown", "a::p": "pass"}


@pytest.mark.parametrize("rc", [2, 3, 4, 5, -1, 255, True, 1.0, "0", None])
def test_bad_returncode(tmp_path, rc):
    p = _write(tmp_path, _xml('<testcase classname="a" name="p"/>'))
    with pytest.raises(probe.ReportError):
        probe.read_report(p, rc)


def test_returncode_must_agree_with_report(tmp_path):
    ok = _write(tmp_path, _xml('<testcase classname="a" name="p"/>'), "ok.xml")
    bad = _write(tmp_path, _xml('<testcase classname="a" name="p"><failure/></testcase>'), "bad.xml")
    with pytest.raises(probe.ReportError):
        probe.read_report(ok, 1)
    with pytest.raises(probe.ReportError):
        probe.read_report(bad, 0)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not xml",
        "<testsuite><testcase classname='a' name='p'/>",
        _xml(""),
        "<other/>",
        _xml('<testcase name="p"/>'),
        _xml('<testcase classname="a"/>'),
        _xml('<testcase classname="a" name="p"/><testcase classname="a" name="p"/>'),
        _xml('<testcase classname="a" name="' + "x" * 2000 + '"/>'),
        '<!DOCTYPE x [<!ENTITY a "b">]><testsuite><testcase classname="a" name="&a;"/></testsuite>',
        b"\xff\xfe<testsuite/>",
    ],
)
def test_malformed_fails_closed(tmp_path, text):
    with pytest.raises(probe.ReportError) as err:
        probe.read_report(_write(tmp_path, text), 0)
    assert "x" * 50 not in str(err.value)


def test_missing_path_directory_symlink_and_size(tmp_path, monkeypatch):
    with pytest.raises(probe.ReportError):
        probe.read_report(tmp_path / "nope.xml", 0)
    with pytest.raises(probe.ReportError):
        probe.read_report(tmp_path, 0)
    real = _write(tmp_path, _xml('<testcase classname="a" name="p"/>'))
    link = tmp_path / "link.xml"
    link.symlink_to(real)
    with pytest.raises(probe.ReportError):
        probe.read_report(link, 0)
    monkeypatch.setattr(probe, "MAX_REPORT_BYTES", 10)
    with pytest.raises(probe.ReportError):
        probe.read_report(real, 0)


def test_testcase_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "MAX_TESTCASES", 2)
    body = "".join(f'<testcase classname="a" name="t{i}"/>' for i in range(3))
    with pytest.raises(probe.ReportError):
        probe.read_report(_write(tmp_path, _xml(body)), 0)


def test_classify_table():
    P, F, U = "pass", "fail", "unknown"
    combos = {
        (P, F, F): "new_failure",
        (F, F, F): "preexisting",
        (P, P, P): "clean",
        (F, P, P): "fixed",
        (P, F, P): "unknown",
        (P, P, F): "unknown",
        (F, F, P): "unknown",
        (F, P, F): "unknown",
        (U, F, F): "unknown",
        (P, U, F): "unknown",
        (P, F, U): "unknown",
    }
    before, after, repeat = {}, {}, {}
    for i, (b, a, r) in enumerate(combos):
        before[f"t{i}"], after[f"t{i}"], repeat[f"t{i}"] = b, a, r
    got = probe.classify(before, after, repeat)
    assert got == {f"t{i}": v for i, v in enumerate(combos.values())}


def test_classify_missing_union_and_junk_values():
    got = probe.classify({"a": "pass", "b": "pass"}, {"a": "fail", "c": "pass"}, {"a": "fail", "d": "fail"})
    assert got == {"a": "new_failure", "b": "unknown", "c": "unknown", "d": "unknown"}
    assert probe.classify({"x": "passed"}, {"x": "fail"}, {"x": "fail"}) == {"x": "unknown"}
    assert probe.classify({}, {}, {}) == {}


@pytest.mark.parametrize("bad", [None, [], [("a", "pass")], {1: "pass"}])
def test_classify_rejects_non_mappings(bad):
    with pytest.raises(TypeError):
        probe.classify(bad, {}, {})


def test_real_pytest_junit_roundtrip(tmp_path):
    (tmp_path / "test_tiny.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('v', [1, 2])\n"
        "def test_p(v):\n    assert v == 1, 'SECRET-OUTPUT'\n"
        "def test_ok():\n    pass\n"
        "class TestC:\n    def test_m(self):\n        pass\n"
    )
    out = tmp_path / "junit.xml"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(out), "test_tiny.py"],
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 1
    got = probe.read_report(out, proc.returncode)
    assert got == {
        "test_tiny::test_p[1]": "pass",
        "test_tiny::test_p[2]": "fail",
        "test_tiny::test_ok": "pass",
        "test_tiny.TestC::test_m": "pass",
    }
    assert "SECRET-OUTPUT" not in repr(got)
