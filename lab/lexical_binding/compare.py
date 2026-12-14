"""Independent CPU correction on frozen native margins. See 2026-12-14-lexical-binding-control.md."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
import torch

from lab.binding.bridge import loss
from lab.binding.data import HERE, materials, spans
from lab.decision_replay.run import ROOT
from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, require
from lab.voice_transfer.writer import sha


def parse(prompt):
    project, n, e = [prompt[start:end] for start, end in spans(prompt)]

    def bag(text):
        return Counter(re.findall(r"\w+", text.casefold()))

    d = bag(e)
    d.subtract(bag(n))
    return project, d


def basis(practice):
    seen = [parse(r["prompt"]) for r in practice]
    names = sorted({name for name, _ in seen})
    words = sorted({k for _, bag in seen for k in bag})
    require(len(names) == 2, "two scopes required")
    return names, words


def vector(text, book):
    names, words = book
    name, bag = parse(text)
    n = sum(x * x for x in bag.values()) ** 0.5
    vec = torch.zeros(2, len(words), dtype=torch.float32)
    vec[names.index(name)] = torch.tensor([bag[w] / max(n, 1.0) for w in words])
    return vec.flatten()


def margin(r):
    n, e = r["scores"]["native"]["logits"]
    return e - n


def fit(practice, logged):
    book = basis(practice)
    x = torch.stack([vector(r["prompt"], book) for r in practice])
    y = torch.tensor([r["gold"] for r in practice]).reshape(1, 6, 2)
    m = torch.tensor([margin(logged[r["id"]]) for r in practice])
    w = torch.zeros(x.shape[1])
    curve = []
    for i in range(9):
        w.requires_grad_(True)
        objective = loss((m + x @ w).reshape(1, 6, 2), y, True).sum()
        curve.append(float(objective.detach()))
        if i < 8:
            (g,) = torch.autograd.grad(objective, w)
            w = w.detach() - 16 * g
    require(torch.isfinite(w).all(), "nonfinite weights")
    return book, w.detach(), curve


def interval(delta):
    require(delta.shape == (32,), "expected 32 families")
    draw = np.random.default_rng(0).integers(32, size=(10000, 32))
    lower, upper = np.percentile(delta[draw].mean(-1), [2.5, 97.5])
    return {
        "difference": float(delta.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def analyze(path):
    data = materials()
    require({k: digest(v) for k, v in data.items()} == read(HERE / "lock.json")["inputs"], "data drift")

    def archive(stage, file):
        p = path / stage
        require(sha(p / file) == read(p / "manifest.json")["files"][file], "changed scores")
        return {r["id"]: r for r in read(p / file)}

    practice = archive("write", "fit.json")
    probe = archive("read", "rows.json")
    require(len(practice) == 384 and len(probe) == 512, "incomplete scores")
    questions = {r["id"]: r["prompt"] for r in data["questions"]}
    rows = []
    curves = []
    for f in range(32):
        p = [r for r in data["practice"] if r["family"] == f]
        book, w, curve = fit(p, practice)
        curves.append(curve)
        for t in data["truth"]:
            if t["family"] != f:
                continue
            i = t["id"]
            z = probe[i]
            base = margin(z)
            a, b = z["scores"]["warm_diff"]["logits"]
            word = float(vector(questions[i], book) @ w)
            rows.append(
                {**t, "native": base, "word": base + word, "neural": base + z["ideal"]["warm_diff"], "actual": b - a}
            )
    scores = {}
    out = {}
    for arm in ["native", "word", "neural", "actual"]:
        out[arm] = {}
        for kind, g in [("conflict", 0), ("conflict", 1), ("agree", 0), ("unrelated", 0)]:
            selected = [r for r in rows if r["kind"] == kind and r["group"] == g]
            require(len(selected) == 128, "bad denominator")
            correct = np.array([int(r[arm] > 0) == r["gold"] for r in selected]).reshape(32, 4)
            complete = correct.all(1).astype(int)
            scores[arm, kind, g] = complete
            out[arm][kind + str(g)] = {
                "quartets": int(complete.sum()),
                "singles": int(correct.sum()),
                "ties": sum(r[arm] == 0 for r in selected),
            }
    d = [scores["neural", "conflict", g] - scores["word", "conflict", g] for g in (0, 1)]
    return {
        "arms": out,
        "primary": interval(d[1]),
        "familiar": interval(d[0]),
        "interaction": interval(d[1] - d[0]),
        "rows": rows,
        "curves": curves,
    }


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="binding")
def main(cfg):
    root = Path(cfg.root).resolve()
    require(cfg.seed == 0 and cfg.mode in ("measure", "verify"), "settings")
    summary = analyze(root)
    path = root / "lexical.json"
    if cfg.mode == "measure":
        require(not path.exists(), "already measured")
        write_json(path, summary)
    else:
        require(read(path) == summary, "replay mismatch")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "curves")}, indent=2))


if __name__ == "__main__":
    main()
