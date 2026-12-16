"""Blind transfer by file size; no training data read by the choice stage. See PROTOCOL.md."""

import collections
import os
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path, PurePosixPath

import hydra
import numpy as np
from omegaconf import OmegaConf

from lab.codec_choice import corpus, stats, tools
from lab.codec_choice.run import ROOT, Reader, bucket, checksum, digest, fingerprint, read, require, write_json
from lab.stream_voice.memory import GapMemory, Memory

PIN = "ad345ac421e90814293a9699cca19dd5238251c3f687980bbcae28495b263531"
STAGES = ("train", "choose", "grade")
ARMS = ("size", "table", "runner", "sign", "binonly", "global", "binned")


def files(base, smoke):
    if smoke:
        for i in range(16):
            b = (f"example {i} ".encode()) * (20 + i)
            yield corpus.sha(b), str(i % 3), "tests" if i < 8 else "source", b
        return
    path = base / "go1.23.4.src.tar.gz"
    require(checksum(path) == PIN, "wrong archive")
    old = base / "trial/calibrate/manifest.json"
    require(checksum(old) == "a1d17128c5c5ce266c7a694d367ca60a985a4b2ce0e70f9305dba758d6af6ceb", "old manifest")
    seen = {r["id"] for r in read(old)}
    bank = []
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            if not (m.isfile() and m.name.startswith("go/src/") and m.name.endswith(".go") and 64 <= m.size <= 2**20):
                continue
            path = PurePosixPath(m.name)
            if {"cmd", "testdata", "vendor"} & set(path.parts):
                continue
            b = tar.extractfile(m).read()
            require(len(b) == m.size, "truncated")
            bank.append(
                (
                    corpus.sha(("0|" + m.name[3:]).encode()),
                    corpus.sha(b),
                    str(path.parent),
                    "tests" if m.name.endswith("_test.go") else "source",
                    b,
                )
            )
    for _, h, group, role, b in sorted(bank):
        if h not in seen:
            seen.add(h)
            yield h, group, role, b


def size_row(n, only=False):
    v = tools._size_row(n)
    if only:
        v = [v[0], *v[2:-1]]
    return np.kron(np.eye(3), np.array(v)[None, :])


def train(base, out, smoke):
    old = base / ("smoke" if smoke else "trial")
    ca = old / "calibrate"
    pr = old / "practice"
    if not smoke:
        for p, h in [
            (ca / "assignments.json", "702e8eddcc48a11a638b9c451d692e831160dd837e6d6479f0f5ab5c9aec9f13"),
            (pr / "practice.json", "5a3696408886698f227ad1d4026946d0cddf2264e4ba77ad56e8705f8f02cf8e"),
            (pr / "size.npz", "0dacb4089f6a2bf2c01203a3c1b08e3483b7969715236d9508eb2028e1001278"),
        ]:
            require(checksum(p) == h, "changed source observations")
    orig = Reader.load(pr / "size.npz", fingerprint("size"))
    assign = read(ca / "assignments.json")
    rows = read(pr / "practice.json")
    cal = read(ca / "receipt.json")["result"]
    anchor = cal["order"][0]
    require(len(rows) == len(assign) == orig.count and set(assign) == {r["id"] for r in rows}, "practice count")
    events = collections.defaultdict(list)
    gains = collections.defaultdict(list)
    for r in rows:
        n = r["n"]
        a, u, b = assign[r["id"]]
        require(a == anchor and a not in (u, b), "anchor mismatch")
        for k, j in [("size", u), ("runner", b), ("sign", u), ("binonly", u)]:
            x = size_row(n, k == "binonly")[[a, j]]
            y = [-1000 * r["sizes"][str(i)] / n for i in (a, j)]
            events[k].append((x, y))
        z = (r["sizes"][str(a)] - r["sizes"][str(u)]) / n
        gains["all", u].append(z)
        gains[bucket(n), u].append(z)
    weights = {}
    for k, seq in events.items():
        w = (Memory if k == "sign" else GapMemory)(seq[0][0].shape[1], k)
        w.observe_batch(seq, verified=True)
        weights[k] = w.weights()
    require(np.array_equal(weights["size"], orig.w), "original reader not reproduced")
    weights["size"] = orig.w
    table = {}
    for key in ["all", *map(str, range(5, 19))]:
        table[key] = [0 if i == anchor else float(np.mean(gains[key, i] or gains["all", i])) for i in range(3)]
    np.savez(out / "weights.npz", **weights)
    write_json(out / "tables.json", {"gain": table, "bins": cal["bins"]})
    return {"practice": len(rows), "original": checksum(pr / "size.npz")}


def decide(n, w, t):
    x = size_row(n)
    key = bucket(n)
    out = {k: int(np.argmax(x @ w[k])) for k in ("size", "runner", "sign")}
    out.update(
        binonly=int(np.argmax(size_row(n, True) @ w["binonly"])),
        table=int(np.argmax(t["gain"][key])),
        global_=int(np.argmax(t["gain"]["all"])),
        binned=t["bins"][key][0],
    )
    out["global"] = out.pop("global_")
    return out


def choose(root, base, smoke):
    with np.load(root / "train/weights.npz", allow_pickle=False) as f:
        w = dict(f)
    t = read(root / "train/tables.json")
    rows = []
    for h, g, role, b in files(base, smoke):
        rows.append({"id": h, "group": g, "role": role, "n": len(b), "picks": decide(len(b), w, t)})
    require(len({r["id"] for r in rows}) == len(rows) > 0, "identity")
    write_json(root / "choose/picks.json", rows)
    return {"count": len(rows), "seal": digest(rows)}


def compare(rows):
    result = {}
    require(len(rows) == len({r["id"] for r in rows}), "duplicate")
    for role in ("source", "tests"):
        sub = sorted([r for r in rows if r["role"] == role], key=lambda r: r["id"])
        groups = sorted({r["group"] for r in sub})
        require(sub, "coverage")
        for r in sub:
            require(
                set(r["picks"]) == set(ARMS)
                and all(type(j) is int and 0 <= j < 3 for j in r["picks"].values())
                and len(r["sizes"]) == 3
                and min(r["sizes"]) > 0,
                "bad action",
            )
        idx = {g: i for i, g in enumerate(groups)}
        member = [idx[r["group"]] for r in sub]
        sizes = np.array([r["sizes"] for r in sub])
        n = np.array([r["n"] for r in sub])
        opt = sizes.min(1)
        totals = {k: np.array([r["sizes"][r["picks"][k]] for r in sub]) for k in ARMS}
        totals.update({k: sizes[:, i] for i, k in enumerate(tools.CODECS)})
        totals["oracle"] = opt
        arms = {
            k: {"bytes": int(s.sum()), "best": int((s == opt).sum()), "fraction": float((s / n).mean())}
            for k, s in totals.items()
        }
        draws = stats._draws(len(groups))
        cts = np.bincount(member)
        contrasts = {}
        for k, s in totals.items():
            if k == "size":
                continue
            z = s - totals["size"]
            d = z / n
            by = np.bincount(member, weights=d)[:, None]
            ci = stats._interval(by, cts, draws)[0]
            contrasts[k] = {
                "mean": float(d.mean()),
                "ci": ci,
                "bytes_saved": int(z.sum()),
                "better": int(sum(z > 0)),
                "worse": int(sum(z < 0)),
                "tied": int(sum(z == 0)),
            }
        result[role] = {
            "n": len(sub),
            "groups": len(groups),
            "raw": int(n.sum()),
            "arms": arms,
            "size_minus": contrasts,
        }
    return result


def grade(root, base, smoke, seal):
    picks = read(root / "choose/picks.json")
    require(digest(picks) == seal, "unsealed")
    for r, (h, g, role, b) in zip(picks, files(base, smoke), strict=True):
        require((r["id"], r["group"], r["role"], r["n"]) == (h, g, role, len(b)), "different file")
        r["sizes"] = [tools.verified_size(b, i) for i in range(3)]
    write_json(root / "grade/rows.json", picks)
    write_json(root / "grade/result.json", compare(picks))
    return {"calls": len(picks) * 3}


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="codec_transfer")
def main(cfg):
    base = Path(cfg.root)
    smoke = cfg.mode == "smoke"
    root = base / "transfer" / cfg.mode
    stage = cfg.stage
    out = root / stage
    prev = None
    start = time.monotonic()
    require(
        cfg.mode in ("trial", "smoke") and cfg.wandb.mode == "disabled" and cfg.seed == 0 and stage in STAGES,
        "wrong protocol",
    )
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT), "dirty")
    if not smoke:
        gate = read(base / "transfer/smoke/grade/receipt.json")
        require(gate["passed"] and gate["git"] == git and gate["result"]["calls"] == 48, "invalid smoke")
    for k in STAGES[: STAGES.index(stage)]:
        past = read(root / k / "receipt.json")
        require(
            past["passed"]
            and past["previous"] == prev
            and past["git"] == git
            and past["config"]["stage"] == k
            and past["config"]["mode"] == cfg.mode
            and all(checksum(root / k / name) == h for name, h in past["files"].items()),
            "chain",
        )
        prev = digest(past)
    if prev:
        require(prev == os.environ["PRIOR"], "prior")
    out.mkdir(parents=True, exist_ok=False)
    if stage == "train":
        result = train(base, out, smoke)
    elif stage == "choose":
        result = choose(root, base, smoke)
    else:
        result = grade(root, base, smoke, past["result"]["seal"])
    r = {
        "git": git,
        "passed": True,
        "previous": prev,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "python": sys.version,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "numpy": np.__version__,
        "result": result,
        "seconds": time.monotonic() - start,
        "files": {f.name: checksum(f) for f in out.iterdir() if f.is_file()},
    }
    write_json(out / "receipt.json", r)
    print(cfg.mode, stage, result, round(r["seconds"], 3))


if __name__ == "__main__":
    main()
