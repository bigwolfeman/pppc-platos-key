"""Strict adapter from a local, trusted ``pytest --junitxml`` file to test verdicts.

Reads only the report file; never runs anything and never returns or raises with
test output text (failure messages, captured stdout/stderr, tracebacks).
Anything ambiguous raises ``ReportError`` instead of guessing.
"""

from __future__ import annotations

import os
import stat
import xml.etree.ElementTree as ET
from collections.abc import Mapping

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"
MAX_REPORT_BYTES = 8 * 1024 * 1024
MAX_TESTCASES = 50_000
MAX_IDENTITY_CHARS = 1024

_OUTCOME_TAGS = {"failure": FAIL, "error": UNKNOWN, "skipped": UNKNOWN}


class ReportError(ValueError):
    """The report is missing, malformed, ambiguous, or the run itself failed."""


def _read_bounded(path: str | os.PathLike[str]) -> bytes:
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise ReportError("report not readable") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ReportError("report is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(MAX_REPORT_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > MAX_REPORT_BYTES:
        raise ReportError("report exceeds size limit")
    return data


def _verdict(case: ET.Element) -> str:
    tags = {child.tag for child in case if child.tag in _OUTCOME_TAGS}
    if not tags:
        return PASS
    if len(tags) == 1:  # failure -> fail; error / skipped -> unknown
        return _OUTCOME_TAGS[next(iter(tags))]
    return UNKNOWN  # conflicting outcome elements on one testcase


def read_report(path: str | os.PathLike[str], returncode: int) -> dict[str, str]:
    """Map ``classname::name`` -> pass/fail/unknown from a pytest junitxml file.

    ``returncode`` is the pytest exit status: only 0 (all passed) and 1 (tests
    failed) are accepted, and the report must agree with it.
    """
    if isinstance(returncode, bool) or not isinstance(returncode, int):
        raise ReportError("returncode must be an int")
    if returncode not in (0, 1):
        raise ReportError("pytest did not complete normally")
    data = _read_bounded(path)
    head = data.lower()
    if b"<!doctype" in head or b"<!entity" in head:
        raise ReportError("report contains a DTD")
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, ValueError):
        raise ReportError("report is not well-formed XML") from None
    if root.tag not in ("testsuites", "testsuite"):
        raise ReportError("unexpected report root")

    result: dict[str, str] = {}
    seen_failing_element = False
    for count, case in enumerate(root.iter("testcase"), 1):
        if count > MAX_TESTCASES:
            raise ReportError("too many testcases")
        classname, name = case.get("classname"), case.get("name")
        if not classname or not name:
            raise ReportError("testcase without classname or name")
        identity = f"{classname}::{name}"
        if len(identity) > MAX_IDENTITY_CHARS:
            raise ReportError("testcase identity too long")
        if identity in result:
            raise ReportError("duplicate testcase identity")
        verdict = _verdict(case)
        if any(child.tag in ("failure", "error") for child in case):
            seen_failing_element = True
        result[identity] = verdict
    if not result:
        raise ReportError("report contains no testcases")
    if returncode == 0 and seen_failing_element:
        raise ReportError("returncode 0 contradicts failures in report")
    if returncode == 1 and not seen_failing_element:
        raise ReportError("returncode 1 but report shows no failure")
    return result


def _norm(value: object) -> str:
    return value if value in (PASS, FAIL) else UNKNOWN  # type: ignore[return-value]


def _check(label: str, table: object) -> Mapping[str, object]:
    if not isinstance(table, Mapping) or not all(isinstance(k, str) for k in table):
        raise TypeError(f"{label} must be a mapping of str to str")
    return table


def classify(before: dict, after: dict, repeat: dict) -> dict[str, str]:
    """Per-name verdict across control (before), change (after) and rerun (repeat).

    new_failure: pass/fail/fail; preexisting: fail/fail/fail; clean: pass x3;
    fixed: fail/pass/pass; everything else (missing, skip, error, flaky,
    conflicting, unrecognized values) is unknown.
    """
    tables = (_check("before", before), _check("after", after), _check("repeat", repeat))
    table = {
        (PASS, FAIL, FAIL): "new_failure",
        (FAIL, FAIL, FAIL): "preexisting",
        (PASS, PASS, PASS): "clean",
        (FAIL, PASS, PASS): "fixed",
    }
    names = sorted(set().union(*tables))
    return {name: table.get(tuple(_norm(t.get(name)) for t in tables), UNKNOWN) for name in names}
