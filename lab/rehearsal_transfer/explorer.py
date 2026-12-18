"""Build a standalone offline explorer from the published aggregate record; no web dependencies.

read the locked tables; embed only numeric aggregate results
select distribution, noise level, training prefix and comparator
show all policies, paired changes and utility under a user-chosen cost ratio
"""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULT = BASE.parent / "experiments/results/2026-12-18-rehearsal-transfer/result.json"


def render():
    obj = json.loads(RESULT.read_text())
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (BASE / "explorer.template").read_text().replace("RECORD;", raw + ";")


if __name__ == "__main__":
    (BASE / "explorer.html").write_text(render())
