import gzip
import json

import numpy as np
import pytest

from lab.codec_choice.run import fingerprint
from lab.codec_choice.stats import compare
from lab.codec_transfer import demo, run
from lab.stream_voice.memory import Reader


def get(p):
    if p.suffix == ".gz":
        return json.loads(gzip.decompress(p.read_bytes()))
    return json.loads(p.read_text())


def test_publisher_counts_and_selector():
    model = demo.Selector()
    seen = set()
    files = best = net = 0
    first = demo.HERE.parent / "2026-12-16-lossless-tool-routing"
    for name in ["lossless-tool-routing", "unseen-project-routing", "matched-feedback-tool-choice"]:
        p = demo.HERE.parent / ("2026-12-16-" + name)
        rows = get(p / "rows.json.gz")
        report = get(p / "result.json")
        if p == demo.HERE:
            assert run.compare(rows) == report
        else:
            scored = compare(rows)
            assert scored.pop("diagnostic") == get(p / "reversals.json.gz")
            if name == "unseen-project-routing":
                scored["primary"] = {
                    "domain": "python",
                    **scored["domains"]["python"]["contrasts"]["content_minus_binned"],
                }
            assert scored == report
        for row in rows:
            assert row["id"] not in seen
            seen.add(row["id"])
            files += 1
            a = model.predict(row["n"])
            assert a["size"] == row["picks"]["size"]
            if p == demo.HERE:
                assert all(row["picks"][k] == v for k, v in a.items())
            packed = row["sizes"][a["size"]]
            best += int(packed == min(row["sizes"]))
            net += row["sizes"][0] - packed
    assert (files, best, net) == (6335, 5125, 1055764)
    train = get(first / "practice.json.gz")
    assert not seen & {t["id"] for t in train}
    assert not seen & {t["id"] for t in get(first / "calibration.json.gz")}
    w = Reader.load(first / "readers/size.npz", fingerprint("size"))
    np.testing.assert_array_equal(w.w, model.weights[0].ravel())


def test_invalid_byte_count():
    for n in (-1, 0, 63, 2**20 + 1, "public-file", None):
        with pytest.raises(ValueError):
            demo.Selector().predict(n)
