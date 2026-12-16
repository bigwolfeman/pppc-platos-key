"""Choose never-before-measured public files by family, reading pinned archives as data only.

Pseudocode:
    verify sha256 of every archive against DIST, stream each archive once without extracting
    for member in archive (regular files only, 64 <= size <= 65536):
        (family, group) = classify(path)            # path rules only, no content or outcome
        order = sha256("tw1|" + path relative to archive root)
    drop content digests seen in earlier codec studies, then keep the first digest per content
    per family keep the CAP smallest order values, then assign roles by family (FAMILIES table)
Nothing is written to disk but digests, sizes, group names and order hashes. No file is executed.
Fabricated tests only: tests/unit/test_tool_worlds.py.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

DIST = {
    "Python-3.12.8.tar.xz": "c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e",
    "Django-5.1.4.tar.gz": "de450c09e91879fa5a307f696e57c851955c910a438a35e6b4c895e86bedc82a",
    "go1.23.4.src.tar.gz": "ad345ac421e90814293a9699cca19dd5238251c3f687980bbcae28495b263531",
}
LOW, HIGH = 64, 65536
GO_BINARY = {".png", ".jpeg", ".jpg", ".gif", ".zip", ".tar", ".obj", ".gz", ".bz2", ".test"}
# (family, role) per mode; the role names are shared by both modes.
FAMILIES = {
    "trial": {
        "cpython_c": "calibrate",
        "cpython_h": "calibrate",
        "django_web": "calibrate",
        "go_binary": "calibrate",
        "django_po": "test",
        "django_mo": "test",
        "go_asm": "test",
        "go_testprog": "test",
    },
    "smoke": {"smoke_tools": "calibrate", "smoke_pcbuild": "calibrate", "smoke_gotext": "test"},
    "followup": {
        "cpython_c": "calibrate",
        "cpython_h": "calibrate",
        "django_web": "calibrate",
        "go_binary": "calibrate",
        "django_testpy": "test",
        "cpython_dectest": "test",
        "go_golden": "test",
    },
}
GO_GOLDEN = {".golden", ".input", ".expect", ".expect-noinput", ".sng", ".base64", ".rules", ".json", ".md", ".nexts", ".conf", ".sh", ".gox"}
OLD_RESULTS = (
    "2026-12-16-lossless-tool-routing",
    "2026-12-16-unseen-project-routing",
    "2026-12-16-matched-feedback-tool-choice",
)


def sha(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def classify(name: str):
    """Return (family, group) or None from the member path alone."""
    root, *parts = PurePosixPath(name).parts
    if not parts:
        return None
    leaf = parts[-1]
    ext = PurePosixPath(leaf).suffix
    first = parts[0]
    if root == "Python-3.12.8":
        if first in ("Modules", "Objects", "Python") and ext == ".c" and len(parts) > 1:
            return "cpython_c", "/".join(parts[:2]) if len(parts) > 2 else first
        if first in ("Include", "Modules", "Objects", "Python") and ext == ".h" and len(parts) > 1:
            return "cpython_h", "/".join(parts[:2]) if len(parts) > 2 else first
        if first == "Lib" and ext == ".decTest":
            return "cpython_dectest", "decTest/" + leaf[:2]
        if first == "Tools" and ext == ".py":
            return "smoke_tools", "/".join(parts[:2]) if len(parts) > 2 else first
        if first == "PCbuild" and ext in (".vcxproj", ".filters", ".props"):
            return "smoke_pcbuild", first
    if root == "Django-5.1.4" and first == "tests" and ext == ".py":
        return "django_testpy", "tests/" + parts[1] if len(parts) > 2 else "tests"
    if root == "Django-5.1.4" and first == "django":
        if ext in (".html", ".js", ".css", ".svg"):
            return "django_web", "/".join(parts[1:-1][:3])
        if ext in (".po", ".mo") and "locale" in parts:
            i = parts.index("locale")
            if len(parts) > i + 3:
                return "django_" + ext[1:], "lang/" + parts[i + 1]
    if root == "go":
        if first == "src" and ext == ".s":
            return "go_asm", "/".join(parts[:-1])
        if first == "src" and ext in GO_BINARY:
            return "go_binary", "/".join(parts[:-1])
        if first == "src" and ext in GO_GOLDEN:
            return "go_golden", "/".join(parts[:-1])
        if first == "src" and ext == ".txt":
            return "smoke_gotext", "/".join(parts[:-1])
        if first == "test" and ext == ".go":
            stem = leaf[:-3]
            if len(parts) == 3 and parts[1] == "fixedbugs":
                digits = "".join(c for c in stem if c.isdigit())
                return "go_testprog", "fixedbugs/" + (str(int(digits) // 1000) if digits else "other")
            if len(parts) == 2:
                return "go_testprog", "test/" + stem[:2]
            return "go_testprog", "/".join(parts[:2])
    return None


def old_digests(results_dir: Path) -> set[str]:
    seen = set()
    for name in OLD_RESULTS:
        for fn in ("manifest.json.gz", "rows.json.gz", "practice.json.gz", "calibration.json.gz"):
            path = results_dir / name / fn
            if path.exists():
                with gzip.open(path, "rt") as f:
                    seen.update(r["id"] for r in json.load(f) if isinstance(r, dict) and "id" in r)
    return seen


def tool_world_digests(results_dir: Path) -> set[str]:
    """Digests sealed in this study's own manifests (trial and smoke)."""
    seen = set()
    for name in ("2026-12-16-tool-worlds-trial", "2026-12-16-tool-worlds-smoke"):
        path = results_dir / name / "manifest.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as f:
                seen.update(r["id"] for r in json.load(f))
    return seen


def prepare(root: Path, mode: str, caps: dict, results_dir: Path | None = None, fixture=None):
    """Return (rows, bank, report). bank maps digest to bytes and must stay in ignored memory/disk.

    fixture, when given, is a list of (path, bytes) replacing the archives (tests only).
    """
    families = FAMILIES[mode]
    excluded = old_digests(results_dir) if results_dir else set()
    # follow-up test files must also be new to this study; its calibration files repeat the trial's on purpose
    test_excluded = excluded | (tool_world_digests(results_dir) if results_dir and mode == "followup" else set())
    found = {k: [] for k in families}

    def consider(name, size, read):
        if not LOW <= size <= HIGH:
            return
        kind = classify(name)
        if not kind or kind[0] not in found:
            return
        data = read()
        if len(data) != size:
            raise ValueError("truncated member")
        rel = name.split("/", 1)[1]
        found[kind[0]].append((sha(("tw1|" + rel).encode()), kind[1], data, rel))

    if fixture is not None:
        for name, data in fixture:
            consider(name, len(data), lambda d=data: d)
    else:
        for filename, pin in DIST.items():
            path = root / filename
            if sha(path.read_bytes()) != pin:
                raise ValueError(f"wrong archive {filename}")
            with tarfile.open(path, "r|*") as t:
                for m in t:
                    if m.isfile() and LOW <= m.size <= HIGH and classify(m.name):
                        consider(m.name, m.size, lambda m=m, t=t: t.extractfile(m).read())
    rows, bank, report, taken = [], {}, {}, set(excluded)
    cal_groups = set()
    for fam, role in families.items():
        count, dup, old, shared = 0, 0, 0, 0
        excluded_here = test_excluded if role == "test" else excluded
        for order, group, data, rel in sorted(found[fam], key=lambda x: x[0]):
            h = sha(data)
            if h in excluded_here:
                old += 1
                continue
            if role == "test" and group in cal_groups:
                shared += 1  # a test group may not also hold calibration files
                continue
            if h in taken:
                dup += 1
                continue
            if count >= caps[fam]:
                break
            taken.add(h)
            bank[h] = data
            if role == "calibrate":
                cal_groups.add(group)
            rows.append({"id": h, "family": fam, "role": role, "group": group, "n": len(data), "order": order, "path": rel})
            count += 1
        report[fam] = {"eligible": len(found[fam]), "kept": count, "duplicate_skipped": dup, "old_skipped": old, "shared_group_skipped": shared}
        if count < caps[fam]:
            raise ValueError(f"family {fam} has {count} < cap {caps[fam]}")
    return rows, bank, report
