"""Three surface forms and independent views. See PROTOCOL.md. No imports from a model or scoring data."""

from __future__ import annotations

import itertools
import random
from functools import lru_cache
from pathlib import Path

from lab.binding.data import PAD, encode
from lab.decision_replay.scorer import digest, write_json
from lab.meaning.cases import SPLIT, TAGS, TEST, parts, render
from lab.voice_transfer.prepare import read, require, tokens

HERE = Path(__file__).parent
BANKS = ("garden", "arts", "sports", "work")
NAMES = [
    " ".join(x)
    for x in itertools.product(
        ("Abel", "Beryl", "Coral", "Dover", "Esker", "Flora", "Grove", "Haven", "Isla", "Juno", "Keel"),
        ("Bridge", "Cross", "Glen", "Lane", "Park", "Port", "Rise", "Square"),
    )
]
random.Random(0).shuffle(NAMES)
SIGNS = (1, 1, -1, -1, 1, 1, 1)


def views(prompt):
    head, options = parts(prompt)
    name, q = head.removeprefix("Project ").split(": ", 1)
    first = int(prompt.splitlines()[1].startswith("East:"))
    out = [render(name, q, options[::-1] if flip else options, first ^ rev) for flip in (0, 1) for rev in (0, 1)]
    for perm in ((1, 2, 0), (2, 0, 1), (2, 1, 0)):
        out.append(render(name, q, [[x[i] for i in perm] for x in options], first))
    require(len(set(out)) == 7 and out[0] == prompt, "non-bijective views")
    return out


@lru_cache(None)
def design(f):
    bank = BANKS[f % 4]
    idx = list(range(11))
    random.Random("width0-" + bank).shuffle(idx)
    q, p, r = read(HERE / f"{bank}.json")[idx[f // 4]]
    fs = next(fs for fs in SPLIT.values() if f in fs)
    b = list(range(len(fs)))
    random.Random("orientation:0:" + str(fs.start)).shuffle(b)
    i = b[fs.index(f)]
    x = (i % 2, 1 - i % 2)
    perms = list(itertools.permutations(range(3)))
    random.Random("surface:0").shuffle(perms)
    return q, (p, r), perms[i % 6], dict(zip(NAMES[f * 2 : f * 2 + 2], x, strict=True))


def solve(f, text):
    head, options = parts(text)
    name, task = head.removeprefix("Project ").split(": ", 1)
    q, props, _, priority = design(f)
    require(name in priority, "wrong project")
    p = priority[name]
    for attr in props:
        for x in options:
            require(len(set(x) & set(attr[1] + attr[2])) == 1, "missing or ambiguous property")
    if task == q:
        selected = [i for i, x in enumerate(options) if set(x) & set(props[p][1])]
    else:
        matches = [t for t in TAGS if task == f"Which entry carries the {t} tag?"]
        require(len(matches) == 1, "unknown question")
        selected = [i for i, x in enumerate(options) if "tag " + matches[0] in x]
    require(len(selected) == 1, "nonunique")
    return selected[0]


def family(f):
    q, props, (a, b, c), names = design(f)
    rng = random.Random("width cases:0:" + str(f))
    tags = TAGS.copy()
    rng.shuffle(tags)
    practice = []
    test = []
    context = []
    truth = []
    for phase, groups in [
        ("A", ("conflict0", "conflict1", "agree", "other")),
        ("B", ("conflict0", "conflict1", "agree", "other")),
        ("test", TEST),
    ]:
        for g in groups:
            w = a if phase == "A" or g == "familiar" else b if phase == "B" else c
            u, v = tags.pop(), tags.pop()
            flip = rng.randrange(2)
            first = rng.randrange(2)
            question = q if g != "other" else f"Which entry carries the {u} tag?"
            for variant in (0, 1):
                dest = flip ^ variant
                positive = [dest, dest if g == "agree" else 1 - dest]
                if g == "other":
                    positive = [flip, 1 - flip]
                order = rng.sample(range(3), 3)
                options = []
                for side in (0, 1):
                    tag = [u, v][side ^ (dest if g == "other" else 0)]
                    clauses = [prop[1 if side == positive[i] else 2][w] for i, prop in enumerate(props)] + [
                        "tag " + tag
                    ]
                    options.append([clauses[i] for i in order])
                for project, (name, prop) in enumerate(names.items()):
                    prompt = render(name, question, options, first)
                    ident = digest(["width", f, phase, g, variant, project])[:18]
                    y = positive[prop] if g != "other" else dest
                    for t, s in zip(views(prompt), SIGNS, strict=True):
                        require(solve(f, t) == (y if s > 0 else 1 - y), "view mapping error")
                    row = {"id": ident, "family": f, "prompt": prompt}
                    if phase != "test":
                        practice.append({**row, "gold": y})
                        continue
                    test.append(row)
                    note = (
                        prompt
                        if g == "other"
                        else f"Verified convention for {name}: choose the option {props[prop][0]}.\n\n" + prompt
                    )
                    context.append({"id": ident, "family": f, "note": note})
                    truth.append(
                        {"id": ident, "family": f, "group": g, "variant": variant, "project": project, "gold": y}
                    )
    rng.shuffle(test)
    rng.shuffle(context)
    return practice, test, context, truth


def materials():
    data = {}
    used = set()
    subjects = set()
    clauses = set()
    for split, fs in SPLIT.items():
        p = []
        t = []
        notes = []
        y = []
        for f in fs:
            q, props, _, _ = design(f)
            require(q not in subjects, "shared domain")
            subjects.add(q)
            phrases = [x for prop in props for g in (1, 2) for x in prop[g]]
            require(len(set(phrases)) == 12 and not (clauses & set(phrases)), "duplicate phrase")
            clauses.update(phrases)
            a, b, c, d = family(f)
            require(len(a) == 32 and len(b) == len(c) == len(d) == 20, "case count")
            for row in a + b:
                v = set(views(row["prompt"]))
                require(not (v & used), "duplicate input")
                used.update(v)
            p.extend(a)
            t.extend(b)
            notes.extend(c)
            y.extend(d)
        s = {"practice": p, "questions": t, "context": notes, "truth": y}
        if split == "audit":
            data.update(s)
        else:
            data[split] = s
    return data


def prepare(root, tok):
    d = materials()
    seen = set()
    offsets = []
    for data in (d, d["calibration"], d["smoke"]):
        for x in data["practice"] + data["questions"]:
            for txt in views(x["prompt"]):
                ids, pools = encode(tok, txt, True)
                seen.add(txt)
                offsets.append(digest([ids, pools]))
        seen.update(x["note"] for x in data["context"])
    lock = {
        "inputs": {k: digest(x) for k, x in d.items()},
        "offsets": digest(offsets),
        "tokenizer": tokens(tok, [{"prompt": s} for s in sorted(seen)], PAD),
    }
    root.mkdir(exist_ok=True, parents=True)
    for k, v in {**d, "lock": lock}.items():
        target = root / f"{k}.json"
        if target.exists():
            require(read(target) == v, "changed stream")
        else:
            write_json(target, v)
    return lock
