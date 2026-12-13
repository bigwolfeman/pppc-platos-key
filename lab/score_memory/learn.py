"""Score-only rule learner for the simulated Banking actor. See PROTOCOL.md (conditions ``rules``,
``failures``, ``recent``); the same code serves all tiers.

API
---
``fit(history, defaults, reasons, recent, now) -> list[dict]``  at most ``MAX_RULES`` (12) exceptions.
``predict(rules, item, default) -> str``                         first matching rule wins, else ``default``.
``dumps(rules) / loads(text)``                                   compact JSON round trip.

A rule is ``{"k": kind, "w": [predicate, ...], "a": action}`` (priority order = list order). A predicate is
``[field, op, value]`` with ``op`` in ``eq`` / ``in`` (categorical; ``in`` takes a sorted list of values) or
``gt`` / ``le`` (numeric: ``value > t`` / ``value <= t``). Numeric fields are ``amount``, ``today``, ``days``
(missing when -1) and the derived ``total`` = amount + today (the documented "same-day total alongside the
charge"; set ``USE_TOTAL = False`` to restrict rules to strictly raw fields). Time is never a feature.

Learning (greedy decision list; every quantity uses only logged ``(item, action, reward)`` and the public
defaults)
-----------------------------------------------------------------------------------------------------
An example with weight w contradicts a hypothesis h when (reward = 1 and h(x) != action) or (reward = 0 and
h(x) == action). A miss rules out only the tried action. The start hypothesis is the documented default per
item. Each round every candidate (kind scope + predicate(s) + action) is scored by the weighted reduction in
contradictions when it is *prepended* (overrides the rules found so far on the items it matches); the best
candidate with reduction >= ``MIN_GAIN`` is added, at most 12. A final pass drops rules whose removal does not
raise the weighted contradictions. ``recent`` uses weight 0.5 ** ((now - timestamp) / 64), otherwise 1.

Candidates: categorical equality on a field value (support >= 2 items); categorical sets (one field, values
each worth >= ``MIN_VALUE_GAIN``, for rosters); numeric cuts at gaps between observed values, snapped to the
roundest number inside the gap (the policy documents state round cut-offs); two-predicate conjunctions
categorical x categorical and categorical x cut. Every rule is scoped by kind. Actions: ``approve`` and
{deny, escalate}:reason for each public reason code.

Priors from the public documents only (used only to break exact ties in gain; the data decide otherwise).
Per reason: preferred verb, plausible fields and kinds
  corridor_blocked      deny      region, jurisdiction, category        txn, trf
  verification_required deny      verification, category, amount        txn
  over_limit            escalate  category, amount                      txn
  daily_cap             escalate  today, total, amount                  txn
  account_standing      deny      standing                              lim
  cap_exceeded          deny      amount                                lim
  restricted_payee      deny      payee                                 trf
  reportable_amount     escalate  amount                                trf
  new_payee_review      escalate  days                                  trf
Tie order: prior rank (0 best: plausible fields+kind and preferred verb; ``approve`` ranks 2) -> fewer
predicates -> canonical JSON -> action -> kind. Deterministic, independent of history order.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np

from .spec import Example, Item

MAX_RULES = 12
MIN_GAIN = 2.0  # weighted contradictions a rule must remove
MIN_VALUE_GAIN = 1.0  # per value inside a categorical set
HALF_LIFE = 64.0
MAX_CUTS = 200  # numeric cut points per (field, direction); evenly thinned beyond
MAX_CATS = 40  # categorical predicates used in conjunctions (largest support first)
MAX_TIES = 4000
USE_TOTAL = True
EPS = 1e-9
TIE_TOL = 0.5  # scores within this many weighted contradictions of the best count as tied
PEN_PRED = 1.0  # score penalty per extra predicate (multiple-testing guard)
PEN_CUT = 0.5  # score penalty per numeric cut

CAT_FIELDS = ("category", "region", "verification", "standing", "payee", "jurisdiction")
NUM_FIELDS = ("amount", "today", "days", "total")
_GRAN = (10**7, 5 * 10**6, 10**6, 5 * 10**5, 10**5, 5 * 10**4, 10**4, 5000, 1000, 500, 100, 50, 10, 5, 1)

# reason -> (preferred verb, plausible fields, plausible kinds)
_PRIOR = {
    "corridor_blocked": ("deny", {"region", "jurisdiction", "category"}, {"txn", "trf"}),
    "verification_required": ("deny", {"verification", "category", "amount"}, {"txn"}),
    "over_limit": ("escalate", {"category", "amount"}, {"txn"}),
    "daily_cap": ("escalate", {"today", "total", "amount"}, {"txn"}),
    "account_standing": ("deny", {"standing"}, {"lim"}),
    "cap_exceeded": ("deny", {"amount"}, {"lim"}),
    "restricted_payee": ("deny", {"payee"}, {"trf"}),
    "reportable_amount": ("escalate", {"amount"}, {"trf"}),
    "new_payee_review": ("escalate", {"days"}, {"trf"}),
}


# ---------------------------------------------------------------------------------------------- predict
def _value(item: Item, field: str):
    if field == "total":
        return item.amount + item.today
    return getattr(item, field, None)


def _holds(item: Item, pred) -> bool:
    field, op, arg = pred
    v = _value(item, field)
    if op == "eq":
        return v == arg
    if op == "in":
        return v in arg
    if v is None or isinstance(v, str):
        return False
    if field in ("days", "today") and v < 0:
        return False
    return v > arg if op == "gt" else v <= arg if op == "le" else False


def predict(rules: Sequence[dict], item: Item, default: str) -> str:
    """First rule whose kind and predicates all match the item; otherwise the documented ``default``."""
    for rule in rules:
        if rule.get("k") == item.kind and all(_holds(item, p) for p in rule.get("w", ())):
            return rule["a"]
    return default


def dumps(rules: Sequence[dict]) -> str:
    return json.dumps(list(rules), separators=(",", ":"), sort_keys=True)


def loads(text: str) -> list[dict]:
    return json.loads(text)


# ---------------------------------------------------------------------------------------------- helpers
def _cut(lo: int, hi: int) -> int:
    """Roundest t with lo <= t < hi (items <= lo excluded, >= hi included by ``gt``); nearest to the middle."""
    span = hi - lo
    for g in _GRAN:
        if g > span:
            continue
        first = -(-lo // g) * g
        last = ((hi - 1) // g) * g
        if first > last:
            continue
        mid = (lo + hi) / 2
        k = round(mid / g)
        t = min(max(k * g, first), last)
        for cand in (t - g, t + g):  # deterministic nearest; lower wins ties
            if first <= cand <= last and abs(cand - mid) < abs(t - mid) - 1e-12:
                t = cand
        return int(t)
    return int(lo)


def _rank(kind: str, preds: list, action: str) -> int:
    if action == "approve":
        return 2
    verb, _, reason = action.partition(":")
    prior = _PRIOR.get(reason)
    if prior is None:
        return 3
    pverb, fields, kinds = prior
    ok = kind in kinds and all(p[0] in fields for p in preds)
    return (0 if ok else 2) + (0 if verb == pverb else 1)


class _Kind:
    """All items of one kind, with candidate predicate blocks and incrementally updated gains."""

    def __init__(self, name, items, a, r, w, cur, cand_codes, cand_actions):
        self.name, self.items = name, items
        self.n = n = len(items)
        self.a, self.r, self.w = a, r, w
        self.cur = cur.copy()
        self.cand_codes = np.asarray(cand_codes)
        self.cand_actions = cand_actions
        self.A = len(cand_actions)
        # columns
        self.cat = {}  # field -> (uniq list, inverse codes)
        for f in CAT_FIELDS:
            vals = [getattr(it, f) for it in items]
            uniq = sorted(set(vals))
            inv = np.array([uniq.index(v) for v in vals], dtype=np.int64)
            self.cat[f] = (uniq, inv)
        self.num = {}  # field -> (values int64, valid bool)
        for f in NUM_FIELDS:
            if f == "total" and not USE_TOTAL:
                continue
            vals = np.array([_value(it, f) for it in items], dtype=np.int64)
            valid = vals >= 0 if f in ("days", "today") else np.ones(n, bool)
            self.num[f] = (vals, valid)
        self.G = self._gain_matrix(self.cur)
        self._build_blocks()
        self._cache = None

    # -- per-item cost of predicting codes (n,) or candidate matrix
    def _gain_matrix(self, cur):
        eq = self.cand_codes[None, :] == self.a[:, None]
        cost_c = np.where(self.r[:, None] == 1, ~eq, eq) * self.w[:, None]
        eqc = cur == self.a
        cost_cur = np.where(self.r == 1, ~eqc, eqc) * self.w
        return cost_cur[:, None] - cost_c

    def cost(self, cur) -> float:
        eqc = cur == self.a
        return float((np.where(self.r == 1, ~eqc, eqc) * self.w).sum())

    def pred_mask(self, pred) -> np.ndarray:
        f, op, arg = pred
        if f in self.cat:
            uniq, inv = self.cat[f]
            if op == "eq":
                return inv == uniq.index(arg) if arg in uniq else np.zeros(self.n, bool)
            codes = [uniq.index(v) for v in arg if v in uniq]
            return np.isin(inv, codes)
        vals, valid = self.num[f]
        return valid & ((vals > arg) if op == "gt" else (vals <= arg))

    def rule_mask(self, preds) -> np.ndarray:
        m = np.ones(self.n, bool)
        for p in preds:
            m &= self.pred_mask(p)
        return m

    # -- candidate blocks
    def _build_blocks(self):
        cats = []  # (field, value, mask, support)
        for f in CAT_FIELDS:
            uniq, inv = self.cat[f]
            counts = np.bincount(inv, minlength=len(uniq))
            for code, v in enumerate(uniq):
                if v != "" and counts[code] >= 2:
                    cats.append((f, v, inv == code, int(counts[code])))
        nums = []  # (field, op, t, mask)
        for f in NUM_FIELDS:
            if f not in self.num:
                continue
            vals, valid = self.num[f]
            u = np.unique(vals[valid])
            if len(u) < 2:
                continue
            idx = np.arange(len(u) - 1)
            if len(idx) > MAX_CUTS:
                idx = np.unique(np.linspace(0, len(u) - 2, MAX_CUTS).astype(int))
            ts = sorted({_cut(int(u[j]), int(u[j + 1])) for j in idx})
            for op in ("gt", "le"):
                for t in ts:
                    m = valid & ((vals > t) if op == "gt" else (vals <= t))
                    if m.sum() >= 2:
                        nums.append((f, op, t, m))
        self.blocks = []

        def add(M, decode, pen):
            if len(M):
                self.blocks.append({"M": M, "decode": decode, "pen": pen, "gains": None})

        if cats:
            Mc = np.array([c[2] for c in cats])
            add(Mc, lambda i, c=cats: [[c[i][0], "eq", c[i][1]]], 0.0)
        if nums:
            Mn = np.array([c[3] for c in nums])
            add(Mn, lambda i, c=nums: [[c[i][0], c[i][1], c[i][2]]], PEN_CUT)
        top = sorted(range(len(cats)), key=lambda i: (-cats[i][3], cats[i][0], cats[i][1]))[:MAX_CATS]
        if len(top) >= 2:
            pairs = [(i, j) for a_, i in enumerate(top) for j in top[a_ + 1 :] if cats[i][0] != cats[j][0]]
            if pairs:
                M = np.array([cats[i][2] & cats[j][2] for i, j in pairs])
                keep = M.sum(1) >= 2
                pairs = [p for p, k in zip(pairs, keep) if k]
                add(
                    M[keep],
                    lambda i, p=pairs, c=cats: [
                        [c[p[i][0]][0], "eq", c[p[i][0]][1]],
                        [c[p[i][1]][0], "eq", c[p[i][1]][1]],
                    ],
                    PEN_PRED,
                )
        if top and nums:
            Mn = np.array([c[3] for c in nums])
            rows, desc = [], []
            for i in top:
                R = Mn & cats[i][2][None, :]
                keep = np.nonzero(R.sum(1) >= 2)[0]
                if len(keep):
                    rows.append(R[keep])
                    desc.extend((i, int(j)) for j in keep)
            if rows:
                add(
                    np.concatenate(rows),
                    lambda i, d=desc, c=cats, q=nums: [
                        [c[d[i][0]][0], "eq", c[d[i][0]][1]],
                        [q[d[i][1]][0], q[d[i][1]][1], q[d[i][1]][2]],
                    ],
                    PEN_PRED + PEN_CUT,
                )
        for blk in self.blocks:
            blk["gains"] = self._matmul(blk["M"], self.G)

    @staticmethod
    def _matmul(M, G):
        out = np.empty((len(M), G.shape[1]))
        for s in range(0, len(M), 8192):
            out[s : s + 8192] = M[s : s + 8192].astype(np.float64) @ G
        return out

    def apply(self, mask, code):
        """Prepend a rule: set current prediction on matched items and update gains incrementally."""
        aff = np.nonzero(mask & (self.cur != code))[0]
        if not len(aff):
            return
        self.cur[aff] = code
        newG = self._gain_matrix(self.cur)
        dG = newG[aff] - self.G[aff]
        for blk in self.blocks:
            blk["gains"] += blk["M"][:, aff].astype(np.float64) @ dG
        self.G = newG
        self._cache = None

    def _sets(self):
        """Categorical set candidates: (gain, preds, action index)."""
        out = []
        for f in CAT_FIELDS:
            uniq, inv = self.cat[f]
            if len(uniq) < 2:
                continue
            vg = np.zeros((len(uniq), self.A))
            np.add.at(vg, inv, self.G)
            for c in range(self.A):
                sel = [v for v in range(len(uniq)) if uniq[v] != "" and vg[v, c] >= MIN_VALUE_GAIN - EPS]
                if len(sel) >= 2:
                    out.append((float(sum(vg[v, c] for v in sel)), [[f, "in", sorted(uniq[v] for v in sel)]], c))
        return out

    def best(self):
        """(score, key, preds, action index) of this kind's best candidate, or None.

        score = weighted contradiction reduction minus the block penalty; candidates within ``TIE_TOL`` of the
        best score are ranked by the deterministic tie key (prior rank, fewer predicates, canonical JSON).
        """
        if self._cache is not None:
            return self._cache[0]
        sets = self._sets()
        top = max([b["gains"].max() - b["pen"] for b in self.blocks] + [s[0] for s in sets] + [-1.0])
        res = None
        if top >= MIN_GAIN - EPS:
            cands = []
            for blk in self.blocks:
                rr, cc = np.nonzero(blk["gains"] - blk["pen"] >= top - TIE_TOL)
                for i, c in list(zip(rr.tolist(), cc.tolist()))[:MAX_TIES]:
                    cands.append((blk["decode"](i), c))
            cands += [(p, c) for g, p, c in sets if g >= top - TIE_TOL]
            scored = []
            for preds, c in cands:
                preds = sorted(preds, key=lambda p: (p[0], p[1]))
                scored.append(
                    (
                        (
                            _rank(self.name, preds, self.cand_actions[c]),
                            len(preds),
                            json.dumps(preds, separators=(",", ":")),
                            self.cand_actions[c],
                        ),
                        preds,
                        c,
                    )
                )
            key, preds, c = min(scored, key=lambda s: s[0])
            res = (float(top), key, preds, c)
        self._cache = (res,)
        return res


# ---------------------------------------------------------------------------------------------- fit
def fit(
    history: Sequence[Example], defaults: Sequence[str], reasons: Sequence[str], recent: bool = False, now: int = 0
) -> list[dict]:
    """Greedy weighted contradiction-reduction rule list (<= 12 exceptions) over the documented defaults."""
    if len(history) != len(defaults):
        raise ValueError("history and defaults must align")
    if not history:
        return []
    cand_actions = ["approve"] + [f"{v}:{r}" for r in sorted(set(reasons)) for v in ("deny", "escalate")]
    codes: dict[str, int] = {}
    for s in [*cand_actions, *defaults, *(e.action for e in history)]:
        codes.setdefault(s, len(codes))
    cand_codes = [codes[s] for s in cand_actions]
    kinds = sorted({e.item.kind for e in history})
    state: dict[str, _Kind] = {}
    for k in kinds:
        ix = [i for i, e in enumerate(history) if e.item.kind == k]
        a = np.array([codes[history[i].action] for i in ix])
        r = np.array([1 if history[i].reward > 0 else 0 for i in ix])
        if recent:
            age = np.maximum(0.0, now - np.array([history[i].timestamp for i in ix], dtype=np.float64))
            w = 0.5 ** (age / HALF_LIFE)
        else:
            w = np.ones(len(ix))
        cur = np.array([codes[defaults[i]] for i in ix])
        state[k] = _Kind(k, [history[i].item for i in ix], a, r, w, cur, cand_codes, cand_actions)
    chosen: list[tuple[str, list, int]] = []  # addition order (later = higher priority)
    while len(chosen) < MAX_RULES:
        bests = [(b, k) for k in kinds if (b := state[k].best()) is not None]
        if not bests:
            break
        top = max(b[0] for b, _ in bests)
        (_gain, _key, preds, c), k = min(
            ((b, k) for b, k in bests if b[0] >= top - TIE_TOL), key=lambda t: (t[0][1], t[1])
        )
        st = state[k]
        mask = st.rule_mask(preds)
        before = st.cost(st.cur)
        st.apply(mask, codes[cand_actions[c]])
        if before - st.cost(st.cur) < MIN_GAIN - 1e-6:  # cannot happen (raw gain >= score); guards against loops
            st._cache = None
            break
        chosen.append((k, preds, codes[cand_actions[c]]))
    chosen = _prune(chosen, state, kinds, codes, defaults, history)
    inv_codes = {v: s for s, v in codes.items()}
    return [{"k": k, "w": preds, "a": inv_codes[c]} for k, preds, c in reversed(chosen)]


def _prune(chosen, state, kinds, codes, defaults, history):
    """Drop rules whose removal does not increase weighted contradictions."""
    base = {}
    for k in kinds:
        base[k] = np.array([codes[defaults[i]] for i, e in enumerate(history) if e.item.kind == k])
    masks = [state[k].rule_mask(p) for k, p, _ in chosen]

    def total(sel):
        s = 0.0
        for k in kinds:
            cur = base[k].copy()
            for j in sel:
                if chosen[j][0] == k:
                    cur[masks[j]] = chosen[j][2]
            s += state[k].cost(cur)
        return s

    keep = list(range(len(chosen)))
    cost = total(keep)
    for j in range(len(chosen)):
        trial = [x for x in keep if x != j]
        c = total(trial)
        if c <= cost + EPS:
            keep, cost = trial, c
    return [chosen[j] for j in keep]
