"""Copy the kit and the committed files it reads into an empty directory (standard library only).

    python -m lab.portable_route.export_kit DEST
    cd DEST && PYTHONPATH=. python -m lab.portable_route.demo

Equivalent without Python: ``git archive HEAD lab/portable_route <the REQUIRED_RESULTS paths> | tar -x -C DEST``.
The export is about 3 MB. It needs no other file of the repository, no network and no package install.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .replay import REQUIRED_RESULTS, default_root

PACKAGE = "lab/portable_route"
SKIP = ("__pycache__", ".pyc")


def export(dest, root=None) -> list[str]:
    root, dest = Path(root or default_root()), Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} is not empty")
    files = sorted(
        str(p.relative_to(root))
        for p in (root / PACKAGE).rglob("*")
        if p.is_file() and not any(s in str(p) for s in SKIP)
    ) + list(REQUIRED_RESULTS)
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, target)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dest")
    files = export(ap.parse_args(argv).dest)
    print(f"exported {len(files)} files")


if __name__ == "__main__":
    main()
