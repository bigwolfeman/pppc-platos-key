"""Engineering replay after the sparse comparison. See NOTES.md."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from lab.decision_replay.scorer import digest, write_json
from lab.farm_voice.offline import features, load_role, read, require
from lab.one_dream.data import HERE
from lab.stream_voice.run import ENCODER
from lab.stream_voice.store import GapStore, Reader


def run(base):
    trial = base / "trial"
    src = base / "gpujob/farm_voice/capture"
    info = read(HERE / "lock.json")["capture"]
    m = read(src / "manifest.json")
    require(m == read(base / "gpujob/capture-seal.json"), "source")
    _, data = features(trial, info, "practice", src, m)
    feedback = load_role(trial, info, "feedback")
    events = [(data["context"][[i, j]], [x, y]) for i, j, x, y in (r["random"] for r in feedback)]
    with tempfile.TemporaryDirectory() as d:
        for k in [0, 1]:
            store = GapStore(d, ENCODER)
            store.observe(k + 1, events[k * 64 : k * 64 + 64], verified=True)
        store.stage()
        reader = Reader.load(store.reader_path(candidate=True), ENCODER)
        require(store.reader_path() is None, "unexpected activation")
        forks, x = features(trial, info, "audit", src, m)
        pred = reader.score(x["context"])
        expected = read(trial / "frozen.json")
        require(digest(expected) == read(trial / "choose-receipt.json")["result"]["freeze"], "changed choices")
        ref = [r["scores"]["gap"] for r in expected]
        sizes = [len(f["options"]) for f in forks]
        err = float(np.max(np.abs(np.concatenate(ref) - pred)))
        b = np.split(pred, np.cumsum(sizes)[:-1])
        same = sum(int(np.argmax(a) == np.argmax(z)) for a, z in zip(b, ref, strict=True))
        require(same == 192 and err < 1.0e-5 and reader.count == 128, "reader mismatch")
        return {"events": reader.count, "identical": same, "max_abs_error": err, "serving_active": False}


if __name__ == "__main__":
    result = run(Path(sys.argv[1]))
    write_json(Path(__file__).parent / "gap.json", result)
    print(result)
