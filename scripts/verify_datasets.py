"""Load 3 rows of every dataset in configs/data/public.yaml through the real loaders. Fails loud on a wrong id or field.

    python scripts/verify_datasets.py            # all
    python scripts/verify_datasets.py qa.quality # one
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from platokey import data

cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/data/public.yaml")
checks = {f"corpora.{k}": (lambda s=s: data.texts(s, 3, min_chars=50)) for k, s in cfg.corpora.items()}
checks["facts"] = lambda: data.facts(cfg.facts, 3)
checks["pairs"] = lambda: data.pairs(cfg.pairs, 3)
checks.update({f"qa.{k}": (lambda s=s: data.qa_items(s, 3)) for k, s in cfg.qa.items()})

only = set(sys.argv[1:])
bad = 0
for name, fn in checks.items():
    if only and name not in only:
        continue
    try:
        rows = fn()
        first = rows[0]
        shown = {k: (str(v)[:70] + "...") for k, v in first.items()} if isinstance(first, dict) else str(first)[:140]
        print(f"OK   {name}: {len(rows)} rows; first = {shown}")
    except Exception:  # noqa: BLE001  (report every failure, then exit non-zero)
        bad += 1
        print(f"FAIL {name}\n{traceback.format_exc(limit=2)}")
sys.exit(1 if bad else 0)
