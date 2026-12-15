"""Freeze the 13 arm predictions of the field-view study, and join them to offline truth.

Pure Python and NumPy. It reads rows and margins only: no model, GPU, network or benchmark code runs here.
Protocol: PROTOCOL.md (common reader, lexical control). Scorer input contract: ``score.compare``.

Pseudocode (same control flow as the code):

    freeze(practice, questions, training, single, multi):
        gates:  practice rows have exactly {id, stream, t, prompt, reward, distinct}; questions exactly
                {id, stream, t, prompt, distinct}  (a gold label, window, category, form or baseline is leakage)
                ids are unique and no id is shared by a practice row and a question
                per stream practice t is exactly 1..n (1-based training positions)
                question t is an int in 0..n (a snapshot is 20 * (t // 20); 0 means no memory)
                training ids == distinct practice ids; single ids == multi ids == distinct question ids
                training margins keys == {native}; single keys == SINGLE_KEYS; multi keys == MULTI_KEYS
                every margin is a finite, non-bool real; single native == multi native, exactly
        pick(margin) = 1 (Stone) if margin > 0 else 0 (River): a tie chooses River
        arms:   native and the 11 neural arms from the margins of the two readers; lexical below
                a question whose two actions are identical (distinct False) bypasses the model: every arm picks 0
        lexical, per stream and per snapshot s (the latest multiple of 20 not after the question's t):
            rows  = practice rows with t <= s, distinct and strictly unequal reward ("strict past preferences")
            vocab = alphanumeric lowercase tokens of Context, River and Stone text of those rows only
            c = unit(token counts of the context), e = unit(Stone counts - River counts), both inside the vocab
            feature phi = flatten(outer(e, c)); weights W = 0
            8 full-batch steps:  z_j = native_j + W . phi_j ;  W -= 16 * mean_j (sigmoid(z_j) - y_j) phi_j
                y_j = 1 when Stone paid strictly more. The mean runs over the strict rows of the prefix.
            read:   margin = native + 2 * (W . phi_query); no strict row: margin = native
            The linear model is evaluated through the Gram matrix  phi_j . phi_k = (e_j . e_k) (c_j . c_k),
            W being a sum of a_j phi_j. This equals the flattened outer product (tested against it).

    merge(frozen, truth):
        ids, stream and t match one to one; the truth fields are exactly those of the adapter; Farm status
        must be ['completed', 'completed'] on every row and is dropped; add pred and distinct from the frozen
        row. The result is a list of dicts for ``score.compare``; this function never calls the scorer.

Assumptions (also checked by tests):
    - Term frequency is the raw count. Tokens are ``[a-z0-9]+`` in the lowercased text, so punctuation splits
      and digits count. The label words Context/River/Stone are not part of a text.
    - A query's tokens outside the as-of vocabulary are dropped before the unit normalization. A zero vector
      adds nothing.
    - The sealed snapshots exist every 20 training events, so a question at t uses the snapshot 20 * (t // 20).
      This only ever removes information (no as-of leakage).
    - A practice row whose two actions are identical never supervises, whatever its reward.
"""

from __future__ import annotations

import math
import numbers
import re
from collections import Counter

import numpy as np

from lab.field_views.score import ARMS, STREAMS

SNAPSHOT_EVERY = 20
LEXICAL_STEPS = 8
LEXICAL_LR = 16.0
LEXICAL_GAIN = 2.0
REPLY = "Reply with River or Stone."

TRAINING_KEYS = frozenset(("native",))
SINGLE_KEYS = frozenset(("native", "one_one", "four_one", "swap", "rank2"))
MULTI_KEYS = frozenset(("native", "one_four", "four_four", "exchange", "relist", "double_gain", "vote", "combined"))
PRACTICE_FIELDS = frozenset(("id", "stream", "t", "prompt", "reward", "distinct"))
QUESTION_FIELDS = frozenset(("id", "stream", "t", "prompt", "distinct"))
FROZEN_FIELDS = frozenset(("id", "stream", "t", "distinct", "pred"))
BANK_TRUTH_FIELDS = frozenset(("id", "stream", "t", "reward", "baseline", "group", "category", "form"))
FARM_TRUTH_FIELDS = BANK_TRUTH_FIELDS | {"success", "profit", "status"}
COMPLETED = ["completed", "completed"]
_TOKEN = re.compile(r"[a-z0-9]+")


class JoinError(ValueError):
    """An input gate failed. Nothing is frozen or joined partially."""


def _check(cond, msg):
    if not cond:
        raise JoinError(msg)


def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _is_bool(v):
    return isinstance(v, (bool, np.bool_))


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _is_pair(v, check):
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(check(x) for x in v)


# ------------------------------------------------------------------ input gates
def _rows(rows, fields, name, need_reward):
    _check(isinstance(rows, (list, tuple)) and len(rows) > 0, f"{name} must be a non-empty list")
    seen = set()
    for i, r in enumerate(rows):
        tag = f"{name} row {i}"
        _check(isinstance(r, dict), f"{tag}: not a dict")
        _check(
            set(r) == fields,
            f"{tag}: fields differ; missing {sorted(fields - set(r))} extra {sorted(set(r) - fields)}",
        )
        _check(isinstance(r["id"], str) and r["id"] != "", f"{tag}: id must be a non-empty string")
        _check(r["id"] not in seen, f"{tag}: duplicate id {r['id']!r}")
        seen.add(r["id"])
        _check(r["stream"] in STREAMS, f"{tag}: bad stream {r['stream']!r}")
        _check(_is_int(r["t"]), f"{tag}: t must be an int")
        _check(isinstance(r["prompt"], str), f"{tag}: prompt must be a string")
        _check(_is_bool(r["distinct"]), f"{tag}: distinct must be a bool")
        if need_reward:
            _check(_is_pair(r["reward"], _is_num), f"{tag}: reward must be two finite numbers")
    return seen


def _split_prompt(prompt, tag):
    """(context text, river text, stone text) of a four-line prompt; the labels are stripped."""
    lines = prompt.split("\n")
    ok = len(lines) == 4 and lines[0].startswith("Context: ") and lines[3] == REPLY
    _check(ok, f"{tag}: prompt is not the four-line Context / option / option / reply form")
    opts = {}
    for line in lines[1:3]:
        for name in ("River", "Stone"):
            if line.startswith(name + ": "):
                _check(name not in opts, f"{tag}: option {name} listed twice")
                opts[name] = line[len(name) + 2 :]
    _check(set(opts) == {"River", "Stone"}, f"{tag}: need exactly one River and one Stone line")
    return lines[0][len("Context: ") :], opts["River"], opts["Stone"]


def _margins(items, want_ids, keys, name):
    """{id: {arm: float}} after the exact-id, exact-key, finite checks."""
    _check(isinstance(items, (list, tuple)), f"{name} must be a list")
    out = {}
    for i, item in enumerate(items):
        tag = f"{name} item {i}"
        _check(isinstance(item, dict) and "id" in item and "margins" in item, f"{tag}: need id and margins")
        ident, m = item["id"], item["margins"]
        _check(isinstance(ident, str) and ident != "", f"{tag}: id must be a non-empty string")
        _check(ident not in out, f"{tag}: duplicate id {ident!r}")
        _check(isinstance(m, dict) and set(m) == keys, f"{tag}: margins keys must be exactly {sorted(keys)}")
        for k, v in m.items():
            _check(_is_num(v), f"{tag}: margin {k} must be a finite number, got {v!r}")
        out[ident] = {k: float(v) for k, v in m.items()}
    missing, extra = sorted(want_ids - set(out)), sorted(set(out) - want_ids)
    _check(not missing and not extra, f"{name} ids differ; missing {missing[:5]} extra {extra[:5]}")
    return out


def _pick(margin):
    """Stone (1) only on a strictly positive margin; a tie chooses River (0)."""
    return int(margin > 0)


# ------------------------------------------------------------------ lexical control
def _tokens(text):
    return _TOKEN.findall(text.lower())


def _counts(texts, index):
    m = np.zeros((len(texts), len(index)))
    for i, text in enumerate(texts):
        for tok, n in Counter(_tokens(text)).items():
            j = index.get(tok)
            if j is not None:
                m[i, j] = n
    return m


def _unit(m):
    norm = np.sqrt((m * m).sum(axis=1, keepdims=True))
    return m / np.where(norm > 0, norm, 1.0)


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _fit(prior, y, gram):
    """Coefficients a (W = sum_j a_j phi_j) after the sealed steps, W starting at zero."""
    n = len(y)
    a = np.zeros(n)
    for _ in range(LEXICAL_STEPS):
        a -= (LEXICAL_LR / n) * (_sigmoid(prior + gram @ a) - y)
    return a


def lexical_margins(practice, native_train, queries):
    """Lexical margins for the distinct questions of ONE stream.

    ``practice``: that stream's rows (id, t, prompt, reward, distinct); ``native_train``: {id: native margin}
    for the distinct ones. ``queries``: list of (t, prompt, native margin). Returns an array of margins.
    """
    strict = sorted(
        (r for r in practice if r["distinct"] and float(r["reward"][0]) != float(r["reward"][1])),
        key=lambda r: r["t"],
    )
    native_q = np.array([q[2] for q in queries], dtype=float)
    if not strict or not queries:
        return native_q
    parts = [_split_prompt(r["prompt"], f"practice {r['id']!r}") for r in strict]
    first = {}  # token -> first training position whose text contains it
    for r, texts in zip(strict, parts, strict=True):
        for text in texts:
            for tok in _tokens(text):
                first.setdefault(tok, r["t"])
    index = {tok: i for i, tok in enumerate(first)}
    first_t = np.array(list(first.values()))
    # An empty vocabulary is possible (no alphanumeric token anywhere); all features are then zero.
    ctx = _unit(_counts([p[0] for p in parts], index))
    opt = _unit(_counts([p[2] for p in parts], index) - _counts([p[1] for p in parts], index))
    prior = np.array([native_train[r["id"]] for r in strict])
    y = np.array([float(r["reward"][1] > r["reward"][0]) for r in strict])
    t_train = np.array([r["t"] for r in strict])
    gram = (opt @ opt.T) * (ctx @ ctx.T)
    qparts = [_split_prompt(q[1], "question") for q in queries]
    snap = np.array([SNAPSHOT_EVERY * (q[0] // SNAPSHOT_EVERY) for q in queries])
    out = native_q.copy()
    for s in sorted(set(snap.tolist())):
        n = int((t_train <= s).sum())
        if n == 0:
            continue
        rows = np.flatnonzero(snap == s)
        mask = (first_t <= s).astype(float)
        qc = _unit(_counts([qparts[i][0] for i in rows], index) * mask)
        qo = _unit((_counts([qparts[i][2] for i in rows], index) - _counts([qparts[i][1] for i in rows], index)) * mask)
        a = _fit(prior[:n], y[:n], gram[:n, :n])
        kq = (qo @ opt[:n].T) * (qc @ ctx[:n].T)
        out[rows] = native_q[rows] + LEXICAL_GAIN * (kq @ a)
    return out


# ------------------------------------------------------------------ freeze
def freeze(practice, questions, training, single, multi):
    """List of {id, stream, t, distinct, pred} (question order); ``pred`` has exactly the 13 ``score.ARMS``."""
    p_ids = _rows(practice, PRACTICE_FIELDS, "practice", True)
    q_ids = _rows(questions, QUESTION_FIELDS, "questions", False)
    _check(not p_ids & q_ids, f"practice and questions share ids {sorted(p_ids & q_ids)[:5]}")
    by_stream = {}
    for r in practice:
        by_stream.setdefault(r["stream"], []).append(r)
    for stream, rows in by_stream.items():
        _check(
            sorted(r["t"] for r in rows) == list(range(1, len(rows) + 1)),
            f"practice {stream}: t must be exactly the 1-based positions 1..{len(rows)}",
        )
    for i, q in enumerate(questions):
        n = len(by_stream.get(q["stream"], ()))
        _check(n > 0, f"questions row {i}: no practice rows for stream {q['stream']!r}")
        _check(0 <= q["t"] <= n, f"questions row {i}: t {q['t']} outside 0..{n}")
    for name, rows in (("practice", practice), ("questions", questions)):
        for r in rows:
            if r["distinct"]:
                _split_prompt(r["prompt"], f"{name} {r['id']!r}")
    distinct_p = {r["id"] for r in practice if r["distinct"]}
    distinct_q = {r["id"] for r in questions if r["distinct"]}
    train = _margins(training, distinct_p, TRAINING_KEYS, "training")
    one = _margins(single, distinct_q, SINGLE_KEYS, "single")
    many = _margins(multi, distinct_q, MULTI_KEYS, "multi")
    for ident in distinct_q:
        _check(one[ident]["native"] == many[ident]["native"], f"native margin differs between readers for {ident!r}")

    lex = {}
    for stream, rows in by_stream.items():
        qs = [q for q in questions if q["stream"] == stream and q["distinct"]]
        margins = lexical_margins(
            rows,
            {r["id"]: train[r["id"]]["native"] for r in rows if r["distinct"]},
            [(q["t"], q["prompt"], one[q["id"]]["native"]) for q in qs],
        )
        lex.update({q["id"]: float(m) for q, m in zip(qs, margins, strict=True)})

    frozen = []
    for q in questions:
        if q["distinct"]:
            m = {**one[q["id"]], **many[q["id"]], "lexical": lex[q["id"]]}
            pred = {arm: _pick(m[arm]) for arm in ARMS}
        else:
            pred = dict.fromkeys(ARMS, 0)
        frozen.append(
            {"id": q["id"], "stream": q["stream"], "t": int(q["t"]), "distinct": bool(q["distinct"]), "pred": pred}
        )
    return frozen


# ------------------------------------------------------------------ merge
def merge(frozen, truth):
    """Rows for ``score.compare``: the truth fields (Farm ``status`` dropped) plus ``pred`` and ``distinct``."""
    _check(isinstance(frozen, (list, tuple)) and isinstance(truth, (list, tuple)), "frozen and truth must be lists")
    f_by = {}
    for i, f in enumerate(frozen):
        tag = f"frozen row {i}"
        _check(
            isinstance(f, dict) and set(f) == FROZEN_FIELDS, f"{tag}: fields must be exactly {sorted(FROZEN_FIELDS)}"
        )
        _check(isinstance(f["id"], str) and f["id"] not in f_by, f"{tag}: id must be a unique string")
        _check(f["stream"] in STREAMS and _is_int(f["t"]), f"{tag}: bad stream or t")
        _check(_is_bool(f["distinct"]), f"{tag}: distinct must be a bool")
        pred = f["pred"]
        ok = isinstance(pred, dict) and set(pred) == set(ARMS)
        _check(ok and all(_is_int(v) and v in (0, 1) for v in pred.values()), f"{tag}: pred must be 0/1 for each arm")
        f_by[f["id"]] = f
    out, seen = [], set()
    for i, r in enumerate(truth):
        tag = f"truth row {i}"
        _check(isinstance(r, dict) and isinstance(r.get("id"), str), f"{tag}: need a string id")
        _check(r["id"] not in seen, f"{tag}: duplicate id {r['id']!r}")
        seen.add(r["id"])
        _check(r["id"] in f_by, f"{tag}: id {r['id']!r} was not frozen")
        f = f_by[r["id"]]
        farm = r.get("stream") == "farm"
        want = FARM_TRUTH_FIELDS if farm else BANK_TRUTH_FIELDS
        _check(
            set(r) == want,
            f"{tag}: fields differ; missing {sorted(want - set(r))} extra {sorted(set(r) - want)}",
        )
        _check(r["stream"] == f["stream"], f"{tag}: stream differs from the frozen row")
        _check(r["t"] == f["t"], f"{tag}: t differs from the frozen row")
        if farm:
            _check(r["status"] == COMPLETED, f"{tag}: Farm status must be {COMPLETED}, got {r['status']!r}")
        row = {k: v for k, v in r.items() if k != "status"}
        row["pred"] = dict(f["pred"])
        row["distinct"] = f["distinct"]
        out.append(row)
    missing = sorted(set(f_by) - seen)
    _check(not missing, f"frozen ids without truth: {missing[:5]}")
    return out
