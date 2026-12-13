"""Small explicit trained writer for the authority test: pick the attribute a past review says decided the choice.

Input is a synthetic past review with exactly two semicolon-separated clauses, each ``cue: attribute``, e.g.
``"this decides the choice: single-author review; not decisive here: weekend coverage"``.
The writer sees only that string. It scores the CUE of each clause (never the attribute, never a position) with a
bag-of-words ridge regression, and returns the attribute text of the clause whose cue is positive when the other
clause's cue is negative. Anything else returns None (abstain).

Model
-----
* tokens: lowercase ``[a-z]+`` words (apostrophes kept inside a word; curly apostrophes folded).
* negation: each token in ``NEGATORS`` flips the sign of every later token in the same cue (parity, so double
  negation cancels). A flipped token contributes ``-1`` instead of ``+1`` to its own feature. The negator
  list is a small fixed lexical rule; every word weight is learned.
* fit: ridge ``w = (XᵀSX + λI)⁻¹ XᵀSy`` on development clauses, ``y = +1`` for the clause the development review
  says decided the choice and ``-1`` for the other clause. ``S`` re-weights samples so the positive and the negative
  class each carry total weight 1/2 (balanced). There is no intercept: a cue with no known word scores exactly 0.
* extract: accept iff exactly one clause scores ``>= margin`` and the other ``<= -margin``. Abstain on malformed
  input, scores inside the margin (no evidence or ambiguous), both clauses of the same sign, a clause whose own words
  push both ways (contradictory), or identical attributes.

Serialization: ``fit()`` returns plain dict/list/str/int/float values, JSON round-trippable. Each learned word weight
is rounded to ``DECIMALS`` (6) decimal places and stored with keys in sorted order, so repeated fits and
``json.dumps(weights, sort_keys=True)`` are byte-identical. ``extract`` uses the rounded numbers it is given.

Development data below is handmade and independent of any test list. Only the cue grammar and cue vocabulary are
learned from it; attributes are arbitrary nouns that the model never scores.
"""

import re

import numpy as np

DECIMALS = 6
LAMBDA = 0.5
MARGIN = 0.4
CONFLICT = 0.5
NEGATORS = ("not", "no", "never", "cannot", "isn't", "aren't", "wasn't", "weren't", "doesn't", "don't", "didn't")
VERSION = 1

# (review, index of the clause whose cue says it decided the choice). The index is a development label only.
DEV_REVIEWS: tuple[tuple[str, int], ...] = (
    ("this decides the choice: parking space; incidental to the choice: office colour", 0),
    ("optional detail: font size; essential for the decision: battery life", 1),
    ("not decisive here: weekend coverage; the decisive factor: single-author review", 1),
    ("relevant to the choice: warranty length; unrelated to the choice: logo", 0),
    ("irrelevant here: brand heritage; required for approval: safety rating", 1),
    ("important to the decision: response time; unnecessary extra: gift wrap", 0),
    ("this was ignored: packaging; this was needed: tested firmware", 1),
    ("mandatory check: licence status; not important: shipping colour", 0),
    ("not relevant to the choice: seat fabric; a priority here: crash record", 1),
    ("not optional: stress test; optional: sticker pack", 0),
    ("did not matter: cover art; this matters most: load capacity", 1),
    ("not required: second opinion; required: signed manual", 1),
    ("not irrelevant: water rating; irrelevant: desk plant", 0),
    ("was ignored in the decision: manual font; was decisive for the decision: battery cycle count", 1),
    ("not unnecessary: backup power; unnecessary: spare cable", 0),
    ("never mattered: sample size of the pilot; always mattered: patch history", 1),
    ("it is essential: independent audit; it is incidental: office view", 0),
    ("secondary concern: colour; primary concern: noise level", 1),
    ("critical for the choice: fire rating; minor point: label font", 0),
    ("peripheral note: seller age; key factor: return policy", 1),
    ("not needed: extra memory; needed: data export", 1),
    ("is not essential: leather trim; is essential: lock quality", 1),
    ("trivial detail: serial prefix; vital to the choice: cooling capacity", 1),
    ("governs the decision: tax residency; immaterial to the decision: favourite colour", 0),
    ("extraneous: lunch menu; crucial: network speed", 1),
    ("this determines the choice: dosage form; this has no bearing: room number", 0),
    ("not a priority: map style; a priority: offline access", 1),
    ("not mandatory: carry case; mandatory: seat belt", 1),
    ("does not decide the choice: tower height; decides the choice: tenant count", 1),
    ("decided the outcome: audit trail; did not decide the outcome: team motto", 0),
    ("necessary for the choice: flood cover; unneeded: mascot", 0),
    ("central to the decision: soil test; beside the point: shop sign", 0),
    ("not central: seat count; central: engine type", 1),
    ("not crucial here: tyre brand; crucial here: brake wear", 1),
    ("not key: filename; key: checksum", 1),
    ("not vital: ribbon; vital: rating plate", 1),
    ("not trivial: voltage; trivial: pen colour", 0),
    ("not immaterial: boiler age; immaterial: curtain style", 0),
    ("never ignored: fuse rating; ignored: poster", 0),
    ("never optional: smoke alarm; optional: wall art", 0),
    ("no longer ignored: valve type; ignored: lobby music", 0),
    ("isn't relevant: awning; is relevant: roof angle", 1),
    ("doesn't matter: cable colour; does matter: cable length", 1),
    ("isn't important: banner; is important: permit number", 1),
    ("isn't needed: lanyard; is needed: access card", 1),
    ("irrelevant to the choice: stair carpet; relevant to the choice: fire door", 1),
    ("incidental: paint finish; required: structural survey", 1),
    ("unrelated: moon phase; decisive: tide table", 1),
    ("unnecessary: stylus; essential: charger", 1),
    ("unnecessary: sticker; mandatory: seal", 1),
    ("optional: hat; priority: helmet", 1),
    ("important: grounding; unimportant: gloss", 0),
    ("decisive: vaccine record; incidental: seat number", 0),
    ("mattered: sensor drift; did not matter: sensor shell", 0),
    ("needed for the review: lab report; not needed for the review: tent colour", 0),
    ("required here: inspection date; not required here: pen brand", 0),
    ("this was the deciding factor: audit result; this was not the deciding factor: cup size", 0),
    ("most important: seal integrity; of no importance: label gloss", 0),
    ("main reason: weight limit; side issue: tag colour", 0),
    ("counts for the decision: yield; does not count for the decision: logo size", 0),
    ("it is not essential here: handle shape; it is essential here: pressure rating", 1),
    ("should be ignored: slogan; should be weighed: recall history", 1),
    ("could be skipped: intro video; could not be skipped: safety briefing", 1),
    ("must be checked: gas valve; need not be checked: carpet", 0),
    # frames shared by both polarities, so that function words and topic words carry no signal
    ("this is incidental to the decision: rug; this is decisive for the decision: wiring", 1),
    ("this is relevant to the choice: hinge; this is irrelevant to the choice: vase", 0),
    ("the factor was unrelated to the outcome: shelf; the factor was required for the outcome: gasket", 1),
    ("the point is essential here: valve; the point is optional here: ribbon", 0),
    ("this has a bearing on the choice: gauge; this has no bearing on the choice: shade", 0),
    ("this has no bearing on the outcome: cap; this has a bearing on the outcome: seal", 1),
    ("this is minor for the decision: knob; this is important for the decision: fuse", 1),
    ("this was minor to the review: tag; this was key to the review: schematic", 1),
    ("a minor issue for the choice: stripe; a major issue for the choice: rust", 1),
    ("this matters here: hinge pin; this is secondary here: hinge cover", 0),
    ("the reason is primary: torque; the reason is secondary: gloss", 0),
    ("this is the main reason for the choice: lifespan; this is a side note to the choice: shade", 0),
    ("a note to the choice is optional: tag; a note to the choice is needed: stamp", 1),
    ("has to be weighed for the decision: lead time; has to be ignored for the decision: slogan", 0),
    ("is needed for the decision: sensor; is unneeded for the decision: strap", 0),
    ("it is minor: lid; it is major: frame", 1),
    ("this decides the outcome: tolerance; this does not decide the outcome: plating", 0),
    ("this decides the choice: hull; this is unnecessary to the choice: flag", 0),
    ("this is not needed for the decision: sash; this is needed for the decision: latch", 1),
    ("this is not minor here: crack; this is minor here: scuff", 0),
    ("this is not a side issue: seal; this is a side issue: trim", 0),
    ("this was not the main reason: size; this was the main reason: price floor", 1),
    ("incidental in the choice: banner; decisive in the choice: anchor", 1),
    ("optional to the decision: strap; required to the decision: clasp", 1),
    ("unrelated to the outcome: tint; essential to the outcome: gear", 1),
    ("irrelevant for the choice: dial; relevant for the choice: spring", 1),
    ("ignored in the decision: tray; weighed in the decision: pump", 1),
    ("unnecessary in the outcome: wrap; important in the outcome: cable", 1),
    ("needed in the choice: bolt; incidental in the choice: sticker", 0),
    ("key to the decision: rail; trivial to the decision: bead", 0),
    ("secondary to the outcome: bow; central to the outcome: axle", 1),
    ("the choice was unaffected by this: bag; the choice was driven by this: fuel type", 1),
)

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _tokens(cue: str) -> list[str]:
    return _WORD.findall(cue.lower().replace("\u2019", "'"))


def _signed(cue: str, negators: frozenset[str]) -> dict[str, int]:
    """Bag of words, each token ±1 (summed), sign flipped after every negator."""
    sign, bag = 1, {}
    for tok in _tokens(cue):
        if tok in negators:
            sign = -sign
        else:
            bag[tok] = bag.get(tok, 0) + sign
    return bag


def parse(review: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """Return ((cue1, attribute1), (cue2, attribute2)) or None unless the string is exactly two ``cue: attr`` clauses."""
    if not isinstance(review, str):
        return None
    clauses = review.split(";")
    if len(clauses) != 2:
        return None
    out = []
    for clause in clauses:
        parts = clause.split(":")
        if len(parts) != 2:
            return None
        cue, attr = parts[0].strip(), parts[1].strip()
        if not cue or not attr or not _tokens(cue):
            return None
        out.append((cue, attr))
    return out[0], out[1]


def fit() -> dict:
    """Learn cue-word weights from the handmade development reviews. Deterministic, no I/O."""
    negators = frozenset(NEGATORS)
    rows, labels = [], []
    for review, chosen in DEV_REVIEWS:
        clauses = parse(review)
        assert clauses is not None and chosen in (0, 1), review
        for i, (cue, _attr) in enumerate(clauses):
            rows.append(_signed(cue, negators))
            labels.append(1.0 if i == chosen else -1.0)
    vocab = sorted({tok for bag in rows for tok in bag})
    index = {tok: i for i, tok in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)))
    for r, bag in enumerate(rows):
        for tok, v in bag.items():
            x[r, index[tok]] = v
    y = np.array(labels)
    s = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum()) * len(y)  # each class total weight n/2
    a = x.T @ (x * s[:, None]) + LAMBDA * np.eye(len(vocab))
    w = np.linalg.solve(a, x.T @ (s * y))
    return {
        "version": VERSION,
        "decimals": DECIMALS,
        "margin": MARGIN,
        "conflict": CONFLICT,
        "negators": sorted(NEGATORS),
        "weights": {tok: round(float(w[index[tok]]), DECIMALS) for tok in vocab},
    }


def score(weights: dict, cue: str) -> tuple[float, float, float]:
    """(total, strongest positive word contribution, strongest negative one) for a cue."""
    table = weights["weights"]
    contributions = [v * table.get(tok, 0.0) for tok, v in _signed(cue, frozenset(weights["negators"])).items()]
    pos = max([c for c in contributions if c > 0], default=0.0)
    neg = min([c for c in contributions if c < 0], default=0.0)
    return float(sum(contributions)), pos, neg


def extract(weights: dict, review: str) -> str | None:
    """Attribute text of the decisive clause, or None (abstain)."""
    clauses = parse(review)
    if clauses is None:
        return None
    (cue_a, attr_a), (cue_b, attr_b) = clauses
    if attr_a.lower() == attr_b.lower():
        return None
    margin, conflict = weights["margin"], weights["conflict"]
    results = [score(weights, cue_a), score(weights, cue_b)]
    for _total, pos, neg in results:
        if pos >= conflict and -neg >= conflict:
            return None  # contradictory inside one cue
    (sa, _, _), (sb, _, _) = results
    if sa >= margin and sb <= -margin:
        return attr_a
    if sb >= margin and sa <= -margin:
        return attr_b
    return None
