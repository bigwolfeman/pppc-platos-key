import numpy as np

from lab.state_map import score


def test_pairs_use_same_stream_and_true_action_only():
    w = np.ones((3, 17))
    a = np.zeros((2, 17))
    a[1, 10] = 1
    b = a[::-1].copy()
    rows = []
    features = []
    for i, z in enumerate((a, b, b, a)):
        rows.append(
            {
                "id": str(i),
                "crops": ["c", "d"],
                "stream": [0, 0, 1, 2][i],
                "scores": {"parsed": (z @ w[0]).tolist()},
                "outcomes": [{"score": v} for v in z[:, 10]],
            }
        )
        features.append(z)
    result, _ = score.swaps(rows, w, features, np.array([[0, 0, 1], [2, 2, 1]]), "parsed")
    assert (
        result["n"] == 1
        and result["changed"] == 2
        and result["base"]["both"] == 1
        and result["swap"]["correct"] == 0
        and result["mean_loss"] == 1
        and result["draws"] == 1
    )


def test_matched_aggregate():
    rows = []
    for i in range(512):
        scores = {k: [1, 0] for k in score.ARMS}
        scores["learned"] = [0, 1] if i < 256 else [0, 0]
        rows.append(
            {
                "id": str(i),
                "stream": i // 16,
                "crops": ["a", "b"],
                "scores": scores,
                "outcomes": [{"status": "completed", "score": v, "profit": v, "success": bool(v)} for v in (0, 1)],
            }
        )
    x = score.compare(rows)["contrasts"]["learned-random"]
    assert x["mean"] == 0.5 and x["better"] == 256 and x["worse"] == 0
    np.testing.assert_allclose(
        x["ci"],
        np.quantile(np.random.default_rng(0).choice([1] * 16 + [0] * 16, size=(10000, 32)).mean(1), [0.025, 0.975]),
    )
