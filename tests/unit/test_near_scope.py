from lab.decision_replay.scorer import digest
from lab.near_scope import build
from lab.voice_transfer.prepare import read


def test_scope_semantics():
    for mode, group in build.draw().items():
        data = build.bank(group)
        assert digest(data) == read(build.HERE / "lock.json")["smoke" if mode == "smoke" else "capture"]["bank"]
        for cases in group.values():
            for w in cases:
                assert w["n"] % 100 == 0 and build.invert(build.invert(w)) == w
                for swap in [True, False]:
                    s, b, n, f, e, q = (build.prompt(w, k, swap) for k in build.STYLES)
                    assert s.replace(" match ", " violate ") == n and s.replace(" match ", " satisfy ") == b
                    assert build.parse(n) == build.parse(q) == build.parse(f) == build.parse(e)
                    assert build.parse(s)[2] + build.parse(n)[2] == 100
