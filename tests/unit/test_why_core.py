import json
from types import SimpleNamespace

import pytest

from lab.why import analysis, latent, run
from lab.why.world import ARMS, NAMES, TAIL, trials


def test_policy_identification_and_nonleakage():
    cases = trials(False)
    assert len(cases) == 384
    for x, y in zip(cases[::2], cases[1::2], strict=True):
        assert x.p == y.p and (x.active, y.active) == (0, 1) and x.step == y.step
        assert x.now == y.now and x.old == y.old and set(x.old.nums).isdisjoint(x.now.nums)
        for a in ARMS:
            assert x.prompt(a).split("New case:")[1] == y.prompt(a).split("New case:")[1]
            assert (x.prompt(a) == y.prompt(a)) == (a in ("none", "irrelevant", "rejected"))
        for q in (x, y):
            # Derive old source from the old answer, then route using newly displayed readings.
            table = lambda e: dict(v.split(" -> ") for v in e.table().splitlines())
            old = dict(v.split(": ") for v in q.old.readings(q.p).splitlines())
            now = dict(v.split(": ") for v in q.now.readings(q.p).splitlines())
            answer = q.feedback()["answer"].split()[-1][:-1]
            (active,) = [s for s in old if table(q.old)[old[s]] == answer]
            assert active == q.source
            assert table(q.now)[now[active]] == NAMES[q.record()["gold"]]
            if q.step == 1:
                pre, f, _post = q.latent()
                assert not any(name in pre + TAIL for name in NAMES)
                assert f[1].strip() == now[active] and f[2].strip() != now[active]


def test_synthetic_tally():
    t, m, _, prompts, _, _ = run.inventory(True)
    table = {p: ([0.0, 1.0, 2.0], 10) for p in prompts}
    data, rows = run.build(True, table)
    for r in data:
        r["logits"]["why"] = [int(i == r["gold"]) for i in range(3)]
    res = analysis.transfer(data)
    assert res["change"]["methods"]["why"]["both"] == 8
    assert res["stay"]["methods"]["why"]["correct"] == 8 and res["primary"]["ci"]["n"] == 4
    for r in rows:
        i = (r["gold"] + int(r["value"] > r["hi"])) % 3
        r["logits"] = [int(j == i) for j in range(3)]
    result = analysis.boundary(rows)
    assert result["primary"]["ci"]["mean"] == 1
    assert result["primary"]["high_errors"] == 96 and result["chain_minus_and"]["mean"] == 0
    assert all(v["ci"]["mean"] == 1 for v in result["outer_position"].values())
    assert result["mirror_same"] == 0 and result["mirror_both_correct"] == 0
    assert result["controls"]["far_high"]["errors"] == 4
    assert len({q.family for q in m}) == 2 and len(t) == 24


def test_current_state_identities_on_hybrid(hybrid):
    rows = []
    for n, start in [(17, 3), (19, 4), (20, 3)]:
        row = [2] * n
        rows.append([row[:start] + [a, a, a] + row[start + 3 :] for a in [3, 4, 5]])
    out = latent.intervene(hybrid, rows, [3, 4, 3], [12, 13, 12], [4, 6, 7], layer=1)
    assert len(out) == 3 and all(len(r) == 7 for r in out)
    rows[0][1][-1] = 7
    with pytest.raises(ValueError, match="beyond cue"):
        latent.intervene(hybrid, rows, [3, 4, 3], [12, 13, 12], [4, 6, 7], layer=1)


def test_archive_mock(tmp_path, monkeypatch):
    class Mock:
        def __init__(self, *a):
            pass

        def __call__(self, prompts):
            return [([int(c, 16) for c in run.digest(p)[:3]], 30) for p in prompts]

    def fake(host, probes, ids):
        return [
            {
                **p.record(),
                "start": 20,
                "end": 35,
                "tokens": 100,
                "ids_sha256": "dev",
                "logits": {
                    key: [1, 2, 3]
                    for key in ("neutral", "true", "false", "true_span", "true_tail", "false_span", "false_tail")
                },
            }
            for p in probes
        ]

    monkeypatch.setattr(run, "validate", lambda *a: ([3, 4, 5], 150))
    monkeypatch.setattr(run, "ModelScores", Mock)
    monkeypatch.setattr(run.latent, "measure", fake)
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda: 0)
    run.execute(tmp_path, True, SimpleNamespace(device="cpu", tok=None, pin=dict), {})
    run.verify(tmp_path / "smoke", cache=True)
    p = tmp_path / "smoke/result.json"
    r = json.loads(p.read_text())
    r["results"]["feedback"]["primary"]["fixed"] += 1
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="summary changed"):
        run.verify(tmp_path / "smoke")
