"""One engineering replay of the original 64-world stream under batched publication. See NOTES.md."""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from lab.decision_replay.scorer import digest, write_json
from lab.farm_search.run import filehash
from lab.farm_voice.offline import HERE, features
from lab.stream_voice.memory import Reader
from lab.stream_voice.run import ENCODER
from lab.stream_voice.store import Store
from lab.voice_transfer.prepare import read, require


def run(base):
    src = base / "gpujob/farm_voice/capture"
    trial = base / "trial"
    folder = trial / "stream"
    info = read(HERE / "lock.json")["capture"]
    m = read(src / "manifest.json")
    require(m == read(base / "gpujob/capture-seal.json"), "feature seal")
    forks, f = features(trial, info, "audit", src, m)
    x = f["context"]
    sizes = [len(r["options"]) for r in forks]
    blocks = []
    serial = 0.0
    for role in ["first", "resume"]:
        name = role + ".pt"
        path = folder / "stage" / name
        require(filehash(path) == read(folder / "stage/receipt.json")["files"][name], "stream")
        blocks.extend(torch.load(path, weights_only=True, map_location="cpu"))
        serial += read(folder / role / "receipt.json")["result"]["observe_seconds"]
    original = read(folder / "predict/frozen.json")
    require(digest(original) == read(folder / "predict/receipt.json")["result"]["prediction_hash"], "checkpoint seal")
    results = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(4):
            events = [(a.numpy(), np.array(y)) for world in blocks[i * 16 : (i + 1) * 16] for a, y in world]
            store = Store(d, ENCODER)
            prev = store.reader_path()
            st = time.perf_counter()
            count = store.observe(i + 1, events, verified=True)
            written = time.perf_counter()
            h = store.stage()
            end = time.perf_counter()
            require(store.reader_path() == prev, "premature activation")
            candidate = Reader.load(store.reader_path(candidate=True), ENCODER)
            scores = candidate.score(x)
            ref = [r["scores"][str((i + 1) * 16)] for r in original]
            err = float(np.max(abs(scores - np.concatenate(ref))))
            pred = np.split(scores, np.cumsum(sizes)[:-1])
            agree = sum(bool(np.argmax(a) == np.argmax(b)) for a, b in zip(pred, ref, strict=True))
            require(err < 1.0e-5 and agree == len(ref), "reader drift")
            store.promote(h)
            require(Store(d, ENCODER).reader_path() == store.reader_path(), "persistence")
            results.append(
                {
                    "through": 16 * (i + 1),
                    "events": len(events),
                    "pairs": count,
                    "update_and_save_s": written - st,
                    "solve_stage_s": end - written,
                    "max_error": err,
                    "matched": agree,
                    "candidate": h,
                }
            )
        store.rollback()
        require(store.status()["active"] == results[2]["candidate"] and store.status()["sequence"] == 4, "rollback")
    return {
        "serial_update_only_seconds": serial,
        "batch_update_save_seconds": sum(q["update_and_save_s"] for q in results),
        "stage_seconds": sum(q["solve_stage_s"] for q in results),
        "checkpoints": results,
        "rollback_to": 48,
    }


if __name__ == "__main__":
    r = run(Path(sys.argv[1]))
    print(r)
    write_json(Path(__file__).parent / "result.json", r)
