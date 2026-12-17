"""The kit must run from an empty extracted directory with only that directory on PYTHONPATH."""

import os
import subprocess
import sys

import pytest

from lab.portable_route import export_kit, replay


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    dest = tmp_path_factory.mktemp("kit")
    export_kit.export(dest)
    return dest


def run(dest, *args, code=None):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(dest),
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [sys.executable, "-c", code] if code else [sys.executable, "-m", "lab.portable_route.demo", *args]
    return subprocess.run(cmd, check=False, cwd=dest, env=env, capture_output=True, text=True, timeout=300)


def test_export_contains_only_the_kit_and_required_results(extracted):
    files = {str(p.relative_to(extracted)) for p in extracted.rglob("*") if p.is_file()}
    assert set(replay.REQUIRED_RESULTS) <= files
    assert all(f.startswith(("lab/portable_route/", "lab/experiments/results/")) for f in files)
    assert not (extracted / "lab/__init__.py").exists()


def test_demo_runs_in_empty_extracted_dir(extracted):
    out = run(extracted)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert "ALL CHECKS PASSED" in out.stdout and "[FAIL]" not in out.stdout
    assert "Part 1" in out.stdout and "Part 2" in out.stdout and "Part 3" in out.stdout


def test_each_mode_runs_alone(extracted):
    for part in ("replay", "intervene", "reader"):
        out = run(extracted, "--part", part)
        assert out.returncode == 0 and "ALL CHECKS PASSED" in out.stdout, out.stdout[-1500:] + out.stderr[-1500:]
    out = run(extracted, "--part", "intervene", "--family", "36")
    assert out.returncode == 0 and "family 36" in out.stdout and "family 1 " not in out.stdout
    assert run(extracted, "--family", "2").returncode != 0


def test_original_checkout_is_not_needed_and_only_numpy_is_imported(extracted):
    code = (
        "import sys, lab.portable_route.demo as d\n"
        "assert d.main(['--part','replay'])==0\n"
        "import lab\n"
        "ext = {m.split('.')[0] for m in sys.modules} - set(sys.stdlib_module_names) - {'lab', 'numpy', '__main__', '_virtualenv', 'sitecustomize', '_distutils_hack'}\n"
        "print('EXTERNAL', sorted(ext))\n"
        "print('LABPATH', list(lab.__path__))\n"
        "import importlib\n"
        "try:\n"
        "    importlib.import_module('lab.paired_route')\n"
        "except ModuleNotFoundError:\n"
        "    print('NO_ORIGINAL')\n"
    )
    out = run(extracted, code=code)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "EXTERNAL []" in out.stdout, out.stdout[-600:]
    assert "NO_ORIGINAL" in out.stdout
    assert str(extracted) in out.stdout.split("LABPATH")[1]


def test_export_refuses_nonempty_destination(extracted):
    with pytest.raises(FileExistsError):
        export_kit.export(extracted)


def test_demo_fails_loudly_on_altered_committed_counts(tmp_path):
    export_kit.export(tmp_path)
    path = tmp_path / replay.REQUIRED_RESULTS[3]
    path.write_text(path.read_text().replace('"far": 284', '"far": 285', 1))
    out = run(tmp_path, "--part", "replay")
    assert out.returncode != 0 and "FAIL" in out.stdout


def test_demo_fails_loudly_on_altered_state(tmp_path):
    export_kit.export(tmp_path)
    p = tmp_path / "lab/portable_route/data/states.npz"
    raw = bytearray(p.read_bytes())
    raw[-100] ^= 1
    p.write_bytes(bytes(raw))
    out = run(tmp_path, "--part", "intervene")
    assert out.returncode != 0 and "hash" in out.stderr
