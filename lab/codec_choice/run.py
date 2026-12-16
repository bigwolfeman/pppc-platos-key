"""Hydra experiment stages, one interpreter per stage. See PROTOCOL.md."""

import os
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.decision_replay.scorer import digest, write_json
from lab.stream_voice.store import GapStore, Reader, checksum
from lab.voice_transfer.prepare import read, require

from . import corpus, stats, tools

ROOT = Path(__file__).resolve().parents[2]
KINDS = {"content": "content", "size": "size", "runner": "content", "action": "action", "inverted": "content"}
STAGES = ("calibrate", "practice", "choose", "grade")


def bucket(n):
    return str(min(18, max(5, n.bit_length() - 1)))


def fingerprint(kind):
    return digest(["lossless-v1", kind, tools.CODECS, checksum(Path(tools.__file__))])


def rank(rows):
    ratio = np.mean([np.asarray(r["sizes"]) / r["n"] for r in rows], axis=0)
    return sorted(range(3), key=lambda i: ratio[i])


def assign(rows, order, bins):
    assignments = {}
    anchor = order[0]
    rivals = sorted(set(range(3)) - {anchor})
    for r in rows:
        if r["role"] != "practice":
            continue
        h = r["id"]
        runner = next(i for i in bins[bucket(r["n"])] if i != anchor)
        seed = int(corpus.sha(("0|rival|" + h).encode()), 16)
        assignments[h] = [anchor, rivals[random.Random(seed).randrange(2)], runner]
    return assignments


def calibrate(path, rows, bank, counts):
    items = []
    for r in rows:
        if r["role"] == "calibrate":
            items.append({**r, "sizes": [tools.verified_size(bank[r["id"]], k) for k in range(3)]})
    require(len(items) == 128, "calibration count")
    order = rank(items)
    bins = {}
    for i in range(5, 19):
        sub = [r for r in items if bucket(r["n"]) == str(i)]
        bins[str(i)] = rank(sub) if sub else order
    assignments = assign(rows, order, bins)
    write_json(path / "manifest.json", rows)
    write_json(path / "calibration.json", items)
    write_json(path / "assignments.json", assignments)
    return {
        "raw_and_unique": counts,
        "order": order,
        "bins": bins,
        "calls": 3 * len(items),
        "n": len(assignments),
        "assignment_hash": digest(assignments),
    }


def practice(path, rows, bank, cal):
    assigned = read(path.parent / "calibrate/assignments.json")
    require(assigned == assign(rows, cal["order"], cal["bins"]), "wrong assignment")
    events = {k: [] for k in KINDS}
    records = []
    calls = 0
    for r in rows:
        if r["role"] != "practice":
            continue
        h = r["id"]
        data = bank[h]
        a, u, b = assigned[h]
        sizes = {i: tools.verified_size(data, i) for i in sorted({a, u, b})}
        calls += len(sizes)
        records.append({"id": h, "n": len(data), "sizes": {str(i): v for i, v in sizes.items()}})
        for arm, kind in KINDS.items():
            ids = [a, b if arm == "runner" else u]
            sign = 1 if arm == "inverted" else -1
            events[arm].append((tools.features(data, kind)[ids], [sign * 1000 * sizes[k] / len(data) for k in ids]))
    write_json(path / "practice.json", records)
    hashes = {}
    width = {}
    for arm, kind in KINDS.items():
        key = fingerprint(kind)
        s = GapStore(path / "scratch" / arm, key)
        n = s.observe(1, events[arm], verified=True)
        require(n == len(assigned), "event count")
        h = s.stage()
        require(s.reader_path() is None, "automatic activation")
        candidate = Reader.load(s.reader_path(candidate=True), key)
        candidate.save(path / (arm + ".npz"))
        hashes[arm] = checksum(path / (arm + ".npz"))
        width[arm] = candidate.dim
        require(np.array_equal(candidate.w, Reader.load(path / (arm + ".npz"), key).w), "failed restart")
    return {"n": len(assigned), "calls": calls, "width": width, "readers": hashes}


def choose(path, rows, bank, cal, metadata):
    readers = {}
    for arm, kind in KINDS.items():
        ckpt = path.parent / "practice" / (arm + ".npz")
        require(checksum(ckpt) == metadata["readers"][arm], "wrong reader")
        readers[arm] = Reader.load(ckpt, fingerprint(kind))
    out = []
    elapsed = 0
    for r in rows:
        if "/" not in r["role"]:
            continue
        data = bank[r["id"]]
        st = time.process_time()
        x = tools.features(data, "content")
        p = int(readers["content"].score(x).argmax())
        elapsed += time.process_time() - st
        picks = {"fixed": cal["order"][0], "binned": cal["bins"][bucket(len(data))][0], "content": p}
        for k, kind in KINDS.items():
            if k != "content":
                picks[k] = int(readers[k].score(x if kind == "content" else tools.features(data, kind)).argmax())
        out.append({"id": r["id"], "picks": picks})
    write_json(path / "choices.json", out)
    return {"n": len(out), "hash": digest(out), "content_cpu_seconds": elapsed}


def grade(path, rows, bank, seal):
    selected = read(path.parent / "choose/choices.json")
    require(digest(selected) == seal["hash"], "unsealed")
    table = {"django": [], "cpython": []}
    elapsed = np.zeros(3)
    for r, c in zip((t for t in rows if "/" in t["role"]), selected, strict=True):
        h = r["id"]
        require(c["id"] == h and set(c["picks"]) == set(stats.ARMS), "different decision")
        project, domain = r["role"].split("/")
        sizes = []
        for i in range(3):
            st = time.process_time()
            encoded = tools.pack(bank[h], i)
            elapsed[i] += time.process_time() - st
            require(tools.unpack(encoded) == bank[h], "not lossless")
            sizes.append(len(encoded))
        table[project].append(
            {"id": h, "domain": domain, "group": r["group"], "sizes": sizes, "n": r["n"], "picks": c["picks"]}
        )
    summaries = {}
    for project, items in table.items():
        result = stats.compare(items)
        if project == "django":
            result["primary"] = {"domain": "python", **result["domains"]["python"]["contrasts"]["content_minus_binned"]}
        write_json(path / (project + "-rows.json"), items)
        write_json(path / (project + "-result.json"), result)
        summaries[project] = len(items)
    return {"n": summaries, "calls": 3 * len(selected), "codec_cpu_seconds": elapsed.tolist()}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="codec_choice")
def main(cfg):
    st = time.monotonic()
    mode = cfg.mode
    name = cfg.stage
    base = Path(cfg.root)
    out = base / mode / name
    require(
        mode in ("smoke", "trial") and name in STAGES and cfg.seed == 0 and cfg.wandb.mode == "disabled", "settings"
    )
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty code")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if mode == "trial":
        gate = read(base / "smoke/grade/receipt.json")
        require(gate["git"] == git and gate["passed"] and gate["result"]["calls"] == 96, "smoke")
    rows, bank, counts = corpus.prepare(base, mode == "smoke")
    prev = None
    meta = {}
    for stage in STAGES[: STAGES.index(name)]:
        receipt = read(out.parent / stage / "receipt.json")
        require(
            receipt["git"] == git
            and receipt["passed"]
            and receipt["previous"] == prev
            and receipt["inputs"] == digest(rows)
            and receipt["config"]["stage"] == stage
            and receipt["config"]["mode"] == mode,
            "bad chain",
        )
        prev = digest(receipt)
        meta[stage] = receipt["result"]
    if prev:
        require(os.environ["PRIOR"] == prev, "external seal")
    out.mkdir(parents=True, exist_ok=False)
    if name == "calibrate":
        result = calibrate(out, rows, bank, counts)
    elif name == "practice":
        result = practice(out, rows, bank, meta["calibrate"])
    elif name == "choose":
        result = choose(out, rows, bank, meta["calibrate"], meta["practice"])
    else:
        result = grade(out, rows, bank, meta["choose"])
    rec = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "python": sys.version,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "numpy": np.__version__,
        "git": git,
        "inputs": digest(rows),
        "previous": prev,
        "result": result,
        "seconds": time.monotonic() - st,
        "passed": True,
        "files": {f.name: checksum(f) for f in out.iterdir() if f.is_file()},
    }
    write_json(out / "receipt.json", rec)
    print(mode, name, round(rec["seconds"], 2), digest(rec), result.get("n"))


if __name__ == "__main__":
    main()
