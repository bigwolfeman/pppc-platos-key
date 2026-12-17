"""Accounting from already reported aggregate held-out curves, without re-reading task data."""

import json
from pathlib import Path


def bounds(blocks):
    n = 32 * 4 * 616
    assert len(blocks) == 32
    out = {}
    for j, k in enumerate(["balanced", "balanced_noisy", "skew", "skew_noisy"]):
        rows = [b[0][j] for b in blocks]
        applied, w, l, h = [sum(v[i] for v in rows) for i in range(4)]
        prior = h - w + l
        assert all(v[j][3] - v[j][1] + v[j][2] == b[0][j][3] - b[0][j][1] + b[0][j][2] for b in blocks for v in b)
        assert min(n - prior - w, applied - w - l, w, l) >= 0
        out[k] = {
            "n": n,
            "prior": prior,
            "local": h,
            "opportunities": w,
            "hazards": l,
            "different_both_wrong": applied - w - l,
            "ceiling": prior + w,
            "unreachable": n - prior - w,
            "loss_recall_over_win_recall_limit": w / l,
            "max_loss_count_half_wins": w // 2 - 1,
        }
    return out


if __name__ == "__main__":
    root = Path(__file__).parent
    data = bounds(json.loads((root / "result.json").read_text()))
    print(json.dumps(data["skew"]))
    (root / "bounds.json").write_text(json.dumps(data, indent=2) + "\n")
