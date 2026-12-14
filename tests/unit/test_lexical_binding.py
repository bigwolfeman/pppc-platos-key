import torch

from lab.lexical_binding.compare import basis, fit, vector


def example(p, a, b):
    return f"Project {p}: Which clue?\nEast: {a}\nNorth: {b}\nReply with North or East."


def test_keys_and_oov():
    book = basis([{"prompt": example(p, "large", "small")} for p in ["Sample", "Demo"]])
    a = vector(example("Demo", "large", "small"), book)
    b = vector(example("Sample", "large", "small"), book)
    assert a.dot(b) == 0 and abs(float(a.norm()) - 1) < 1e-6
    assert torch.equal(a, -vector(example("Demo", "small", "large"), book))
    assert not vector(example("Demo", "big", "tiny"), book).any()
    assert vector(example("Demo", "large white", "small black"), book).norm() < a.norm()


def test_matched_differential():
    p = []
    log = {}
    for i in range(6):
        for j, project in enumerate(["First", "Second"]):
            row = {
                "id": str(len(p)),
                "gold": (j + i) % 2 if i < 4 else i % 2,
                "prompt": example(
                    project,
                    *(
                        [
                            ("tall", "short"),
                            ("short", "tall"),
                            ("tall", "short"),
                            ("short", "tall"),
                            ("clean", "dirty"),
                            ("dirty", "clean"),
                        ][i]
                    ),
                ),
            }
            p.append(row)
            log[row["id"]] = {"scores": {"native": {"logits": [0.0, 0.0]}}}
    book, w, curve = fit(p, log)
    assert len(curve) == 9 and curve[-1] < curve[0]
    assert all(int((vector(r["prompt"], book) @ w) > 0) == r["gold"] for r in p)
