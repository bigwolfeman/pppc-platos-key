"""Exploratory only. See NOTES.md. No model, no project-specific task-to-module router outside the baseline."""

import json
import re
from collections import Counter

import torch

from lab.binding.bridge import loss
from lab.binding.data import materials, spans


def fields(prompt):
    project, n, e = [prompt[a:b] for a, b in spans(prompt)]
    bag = lambda s: Counter(re.findall(r"[\w]+", s.casefold()))
    delta = bag(e)
    delta.subtract(bag(n))
    return project, delta


def run():
    data = materials()
    test = {x["id"]: x["prompt"] for x in data["questions"]}
    report = {}
    for diff in [False, True]:
        stats = Counter()
        for f in range(32):
            practice = [r for r in data["practice"] if r["family"] == f]
            vocab = {}
            names = []
            for row in practice:
                name, d = fields(row["prompt"])
                names.append(name)
                for w in d:
                    vocab.setdefault(w, len(vocab))
            unique = sorted(set(names))
            assert len(unique) == 2

            def features(prompt, vocab=vocab, unique=unique):
                name, d = fields(prompt)
                x = torch.zeros(len(vocab))
                length = sum(t * t for t in d.values()) ** 0.5
                for w, t in d.items():
                    if w in vocab:
                        x[vocab[w]] = t / max(length, 1)
                return x * (1 if name == unique[0] else -1)

            x = torch.stack([features(r["prompt"]) for r in practice])
            y = torch.tensor([r["gold"] for r in practice]).reshape(1, 6, 2)
            m = torch.zeros(len(vocab))
            for _ in range(8):
                m.requires_grad_(True)
                (g,) = torch.autograd.grad(loss((x @ m).reshape(1, 6, 2), y, diff).sum(), m)
                m = m.detach() - 16 * g
            cells = {}
            for r in data["truth"]:
                if r["family"] != f:
                    continue
                k = r["kind"] + str(r["group"])
                z = float(features(test[r["id"]]) @ m)
                cells.setdefault(k, []).append(int(z > 0) == r["gold"])
                stats[k + "_ties"] += int(z == 0)
            for k, ok in cells.items():
                assert len(ok) == 4
                stats[k + "_singles"] += sum(ok)
                stats[k + "_quartets"] += int(all(ok))
        report["diff" if diff else "ordinary"] = dict(stats)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    run()
