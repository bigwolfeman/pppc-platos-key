"""Seal model-visible inputs separately from simulator state. See PROTOCOL.md."""

from pathlib import Path

from lab.decision_replay.scorer import digest, write_json
from lab.voice_transfer.prepare import read, render, require

HERE = Path(__file__).parent
LABELS = ("River", "Stone")
REPLY = "Reply with River or Stone."


def parse(text):
    lines = text.splitlines()
    require(len(lines) == 4 and lines[0].startswith("Context: ") and lines[-1] == REPLY, "format")
    names = [l.partition(": ")[0] for l in lines[1:3]]
    require(set(names) == set(LABELS), "labels")
    options = {n: l.partition(": ")[2] for n, l in zip(names, lines[1:3], strict=True)}
    require(all(options.values()), "empty option")
    return lines[0], names, options


def view(text, i):
    context, names, options = parse(text)
    if i % 2:
        names.reverse()
    return "\n".join([context, *[n + ": " + options[LABELS[LABELS.index(n) ^ (i // 2)]] for n in names], REPLY])


def encode(tok, text):
    ctx, _, opts = parse(text)
    chat = render(tok, text)
    start = chat.index(text)
    t = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids = t["input_ids"]
    offsets = t["offset_mapping"]
    spans = []
    for tag, body in [("Context", ctx[9:]), *((n, opts[n]) for n in LABELS)]:
        left = start + (0 if tag == "Context" else text.index("\n" + tag + ": ") + 1) + len(tag) + 2
        right = left + len(body)
        ix = [k for k, (a, b) in enumerate(offsets) if a < right and b > left and b > a]
        require(ix and chat[left:right] == body and offsets[ix[0]][0] <= left and offsets[ix[-1]][1] >= right, "span")
        spans.append(ix)
    require(
        0 < len(ids) <= 768 and len({i for span in spans for i in span}) == sum(map(len, spans)), "length or overlap"
    )
    return ids, spans


def smoke():
    rows = []
    for j, word in enumerate(
        [
            "amber",
            "oak",
            "cedar",
            "pine",
            "lemon",
            "apple",
            "cherry",
            "mint",
            "plum",
            "peach",
            "walnut",
            "hazel",
            "violet",
            "gold",
            "iron",
            "copper",
            "silver",
            "blue",
            "black",
            "gray",
        ]
    ):
        prompt = f"Context: Select the option that says exactly {word}.\nRiver: {word}\nStone: banana\n{REPLY}"
        g = (j // 2) % 2
        rows.append(
            {
                "id": "smoke" + str(j),
                "stream": "smoke",
                "t": j + 1,
                "distinct": True,
                "reward": [1 - g, g],
                "prompt": view(prompt, j % 4),
            }
        )
    return rows


def prepare(root, tok):
    from . import banking, farm

    m = farm._modules()[3].TaskManifest.from_mapping(read(root / "official.json"))
    a, b = banking.build("ignored/score-memory"), farm.build(m)
    for name in ("practice", "questions", "truth"):
        write_json(root / (name + ".json"), a[name] + b.get(name, []))
    write_json(root / "smoke.json", smoke())
    return check(root, tok)


def check(root, tok):
    labels = [tok.encode(x, add_special_tokens=False) for x in LABELS]
    require(labels == [[82739], [44332]], "tokenizer")
    out = {
        "labels": [v[0] for v in labels],
        "inputs": {},
        "counts": {},
        "manifest": digest(read(root / "official.json")),
    }
    ids, prior = set(), set()
    for part, n in [("smoke", 20), ("practice", 1120), ("questions", 978)]:
        rows = read(root / (part + ".json"))
        require(len(rows) == n, "coverage")
        out["inputs"][part] = digest(rows)
        lengths = []
        tokens = set()
        records = []
        for r in rows:
            require(
                set(r) == {"id", "stream", "prompt", "distinct", "t"} | ({"reward"} if part != "questions" else set()),
                "metadata",
            )
            require(r["id"] not in ids, "duplicate")
            ids.add(r["id"])
            _, _, opts = parse(r["prompt"])
            require(r["distinct"] == (len(set(opts.values())) == 2), "ambiguous")
            if not r["distinct"]:
                require(part == "questions" or r["reward"][0] == r["reward"][1], "identical reward")
                continue
            for i in range(4):
                seq, spans = encode(tok, view(r["prompt"], i))
                h = digest(seq)
                require(h not in prior and h not in tokens, "visible overlap")
                tokens.add(h)
                lengths.append(len(seq))
                records.append(digest([seq, spans]))
        prior.update(tokens)
        out["counts"][part] = {
            "distinct": len(lengths) // 4,
            "max": max(lengths),
            "tokens": sum(lengths),
            "encodings": digest(records),
        }
    return out
