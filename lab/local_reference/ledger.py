"""32 fresh cashflow/walk rule families for the local-reference transfer study.

Input ``x`` is a list of seven signed transaction amounts, each uniform over -5..-1 and +1..+5 (never zero).
``_SPECS`` holds (key, display expression, compute lambda, independent check). The lambda body repeats the
displayed expression exactly (a unit test compares the ASTs); each check uses explicit loops, running totals or
different identities. Nothing is evaluated from text.

``_BOUNDS`` freezes (low, high) per key: the middle bin is low..high inclusive, outer bins are <low and >high.
They were chosen once on a development stream of 20000 inputs from ``random.Random(418)`` by minimizing the
largest deviation of the three bin frequencies from 1/3 subject to every bin holding at least 10% and every
pair of bins being reachable by changing exactly one cell. No other draw was used.
"""

from lab.local_reference.rules import Rule


def _balances(x: list[int]) -> list[int]:
    """Balance after 0..7 transactions, built by an explicit running total."""
    out, bal = [0], 0
    for v in x:
        bal += v
        out.append(bal)
    return out


def _chk_peak_to_final(x):
    bal = peak = 0
    for v in x:
        bal += v
        peak = max(peak, bal)
    return peak - bal


def _chk_max_drawdown(x):
    bal = peak = worst = 0
    for v in x:
        bal += v
        peak = max(peak, bal)
        worst = max(worst, peak - bal)
    return worst


def _chk_best_gain(x):
    bal = low = best = 0
    for v in x:
        bal += v
        low = min(low, bal)
        best = max(best, bal - low)
    return best


def _chk_worst_losing_streak(x):
    best = run = 0
    for v in x:
        run = run - v if v < 0 else 0
        best = max(best, run)
    return best


def _chk_sign_flips(x):
    return len([1 for i in range(len(x) - 1) if (x[i] > 0) != (x[i + 1] > 0)])


def _chk_credit_minus_debit_days(x):
    n = 0
    for bal in _balances(x)[1:]:
        if bal > 0:
            n += 1
        elif bal < 0:
            n -= 1
    return n


def _chk_record_highs(x):
    bal = peak = records = 0
    for v in x:
        bal += v
        if bal > peak:
            peak = bal
            records += 1
    return records


def _chk_lag3_rises(x):
    p = _balances(x)
    return len([k for k in range(3, 8) if p[k] - p[k - 3] > 0])


def _chk_first_ruin_day(x):
    bal = 0
    for day, v in enumerate(x, start=1):
        bal += v
        if bal <= -4:
            return day
    return 8


def _chk_giveback(x):
    total = 0
    for k in range(1, 7):
        if x[k - 1] > 0 and x[k] < 0:
            total += abs(x[k])
    return total


def _chk_longest_credit_run(x):
    best = run = 0
    for bal in _balances(x)[1:]:
        run = run + 1 if bal > 0 else 0
        best = max(best, run)
    return best


def _chk_floored_balance(x):
    bal = 0
    for v in x:
        bal = max(0, bal + v)
    return bal


def _chk_rolling_spread(x):
    flows = sorted(x[k] + x[k + 1] + x[k + 2] for k in range(5))
    return flows[-1] - flows[0]


def _chk_after_shock(x):
    pos = 0
    for k in range(1, 7):
        if abs(x[k]) > abs(x[pos]):
            pos = k
    return sum(x[pos + 1 :])


def _chk_balance_at_top_deposit(x):
    pos = 0
    for k in range(1, 7):
        if x[k] > x[pos]:
            pos = k
    return _balances(x)[pos + 1]


def _chk_deposit_withdrawal_gap(x):
    hi = lo = 0
    for k in range(1, 7):
        if x[k] > x[hi]:
            hi = k
        if x[k] < x[lo]:
            lo = k
    return lo - hi


def _chk_opposed_days(x):
    p, n = _balances(x), 0
    for k in range(7):
        if (p[k] > 0 and x[k] < 0) or (p[k] < 0 and x[k] > 0):
            n += 1
    return n


def _chk_repaid_amount(x):
    bal, total = 0, 0
    for v in x:
        if bal > 0 > v:
            total += min(bal, -v)
        elif bal < 0 < v:
            total += min(-bal, v)
        bal += v
    return total


def _chk_days_since_high(x):
    bal = peak = last = 0
    for day, v in enumerate(x, start=1):
        bal += v
        if bal >= peak:
            peak, last = bal, day
    return 7 - last


def _chk_opening_streak_net(x):
    total, k = 0, 0
    while k < 7 and (x[k] > 0) == (x[0] > 0):
        total += x[k]
        k += 1
    return total


def _chk_longest_sign_run(x):
    best = run = 1
    for k in range(1, 7):
        run = run + 1 if (x[k] > 0) == (x[k - 1] > 0) else 1
        best = max(best, run)
    return best


def _chk_balance_before_last_reversal(x):
    cut = 0
    for k in range(1, 7):
        if (x[k] > 0) != (x[k - 1] > 0):
            cut = k
    return _balances(x)[cut]


def _chk_peak_minus_trough_day(x):
    p = _balances(x)
    top = next(k for k in range(8) if p[k] == max(p))
    bottom = next(k for k in range(8) if p[k] == min(p))
    return top - bottom


def _chk_overdrawn_double_fee(x):
    bal, total = 0, 0
    for v in x:
        total += 2 * v if (v < 0 and bal < 0) else v
        bal += v
    return total


def _chk_rebound_bonus(x):
    total = x[0]
    for k in range(1, 7):
        total += x[k] * (2 if (x[k - 1] < 0 and x[k] > 0) else 1)
    return total


def _chk_interest_on_balance(x):
    bal = total = 0
    for v in x:
        total += bal // 3
        bal += v
        total += v
    return total


def _chk_barrier_exit_day(x):
    bal = 0
    for day, v in enumerate(x, start=1):
        bal += v
        if bal >= 5 or -bal >= 5:
            return day
    return 0


def _chk_smoothed_flips(x):
    n = 0
    for k in range(4):
        a, b = sum(x[k : k + 3]), sum(x[k + 1 : k + 4])
        n += (a < 0 < b) or (b < 0 < a)
    return n


def _chk_walk_range(x):
    p = _balances(x)
    return max(p) - min(p)


def _chk_underwater_flow(x):
    bal = total = 0
    for v in x:
        if bal < 0:
            total += v
        bal += v
    return total


def _chk_drawdown_duration(x):
    bal = peak = run = best = 0
    for v in x:
        bal += v
        if bal < peak:
            run += 1
        else:
            run = 0
        peak = max(peak, bal)
        best = max(best, run)
    return best


def _chk_red_area(x):
    area = 0
    for bal in _balances(x):
        if bal < 0:
            area -= bal
    return area


_SPECS = (
    (
        "peak_to_final",
        "max(sum(x[:i]) for i in range(8)) - sum(x)",
        lambda x: max(sum(x[:i]) for i in range(8)) - sum(x),
        _chk_peak_to_final,
    ),
    (
        "max_drawdown",
        "-min(sum(x[i:j]) for i in range(8) for j in range(i, 8))",
        lambda x: -min(sum(x[i:j]) for i in range(8) for j in range(i, 8)),
        _chk_max_drawdown,
    ),
    (
        "best_gain",
        "max(sum(x[i:j]) for i in range(8) for j in range(i, 8))",
        lambda x: max(sum(x[i:j]) for i in range(8) for j in range(i, 8)),
        _chk_best_gain,
    ),
    (
        "worst_losing_streak",
        "max((-sum(x[i:j]) for i in range(8) for j in range(i, 8) if all(v < 0 for v in x[i:j])), default=0)",
        lambda x: max((-sum(x[i:j]) for i in range(8) for j in range(i, 8) if all(v < 0 for v in x[i:j])), default=0),
        _chk_worst_losing_streak,
    ),
    (
        "sign_flips",
        "sum(a * b < 0 for a, b in zip(x, x[1:]))",
        lambda x: sum(a * b < 0 for a, b in zip(x, x[1:])),  # noqa: RUF007
        _chk_sign_flips,
    ),
    (
        "credit_minus_debit_days",
        "sum((sum(x[:i]) > 0) - (sum(x[:i]) < 0) for i in range(1, 8))",
        lambda x: sum((sum(x[:i]) > 0) - (sum(x[:i]) < 0) for i in range(1, 8)),
        _chk_credit_minus_debit_days,
    ),
    (
        "record_highs",
        "sum(sum(x[:i]) > max(sum(x[:j]) for j in range(i)) for i in range(1, 8))",
        lambda x: sum(sum(x[:i]) > max(sum(x[:j]) for j in range(i)) for i in range(1, 8)),
        _chk_record_highs,
    ),
    (
        "lag3_rises",
        "sum(sum(x[:i]) > sum(x[:i - 3]) for i in range(3, 8))",
        lambda x: sum(sum(x[:i]) > sum(x[: i - 3]) for i in range(3, 8)),
        _chk_lag3_rises,
    ),
    (
        "first_ruin_day",
        "next((i for i in range(1, 8) if sum(x[:i]) <= -4), 8)",
        lambda x: next((i for i in range(1, 8) if sum(x[:i]) <= -4), 8),
        _chk_first_ruin_day,
    ),
    (
        "giveback",
        "sum(-b for a, b in zip(x, x[1:]) if a > 0 > b)",
        lambda x: sum(-b for a, b in zip(x, x[1:]) if a > 0 > b),  # noqa: RUF007
        _chk_giveback,
    ),
    (
        "longest_credit_run",
        "max(j - i for i in range(1, 9) for j in range(i, 9) if all(sum(x[:k]) > 0 for k in range(i, j)))",
        lambda x: max(j - i for i in range(1, 9) for j in range(i, 9) if all(sum(x[:k]) > 0 for k in range(i, j))),
        _chk_longest_credit_run,
    ),
    (
        "floored_balance",
        "sum(x) - min(sum(x[:i]) for i in range(8))",
        lambda x: sum(x) - min(sum(x[:i]) for i in range(8)),
        _chk_floored_balance,
    ),
    (
        "rolling_spread",
        "max(sum(x[i:i + 3]) for i in range(5)) - min(sum(x[i:i + 3]) for i in range(5))",
        lambda x: max(sum(x[i : i + 3]) for i in range(5)) - min(sum(x[i : i + 3]) for i in range(5)),
        _chk_rolling_spread,
    ),
    (
        "after_shock",
        "sum(x[max(range(7), key=lambda i: (abs(x[i]), -i)) + 1:])",
        lambda x: sum(x[max(range(7), key=lambda i: (abs(x[i]), -i)) + 1 :]),
        _chk_after_shock,
    ),
    (
        "balance_at_top_deposit",
        "sum(x[:x.index(max(x)) + 1])",
        lambda x: sum(x[: x.index(max(x)) + 1]),
        _chk_balance_at_top_deposit,
    ),
    (
        "deposit_withdrawal_gap",
        "x.index(min(x)) - x.index(max(x))",
        lambda x: x.index(min(x)) - x.index(max(x)),
        _chk_deposit_withdrawal_gap,
    ),
    (
        "opposed_days",
        "sum(sum(x[:i]) * x[i] < 0 for i in range(7))",
        lambda x: sum(sum(x[:i]) * x[i] < 0 for i in range(7)),
        _chk_opposed_days,
    ),
    (
        "repaid_amount",
        "sum(min(abs(sum(x[:i])), abs(x[i])) for i in range(7) if sum(x[:i]) * x[i] < 0)",
        lambda x: sum(min(abs(sum(x[:i])), abs(x[i])) for i in range(7) if sum(x[:i]) * x[i] < 0),
        _chk_repaid_amount,
    ),
    (
        "days_since_high",
        "7 - max(i for i in range(8) if sum(x[:i]) >= max(sum(x[:j]) for j in range(i + 1)))",
        lambda x: 7 - max(i for i in range(8) if sum(x[:i]) >= max(sum(x[:j]) for j in range(i + 1))),
        _chk_days_since_high,
    ),
    (
        "opening_streak_net",
        "sum(x[:next((i for i in range(1, 7) if x[i] * x[0] < 0), 7)])",
        lambda x: sum(x[: next((i for i in range(1, 7) if x[i] * x[0] < 0), 7)]),
        _chk_opening_streak_net,
    ),
    (
        "longest_sign_run",
        "max(j - i for i in range(7) for j in range(i + 1, 8) if all(a * b > 0 for a, b in zip(x[i:j], x[i + 1:j])))",
        lambda x: max(
            j - i for i in range(7) for j in range(i + 1, 8) if all(a * b > 0 for a, b in zip(x[i:j], x[i + 1 : j]))
        ),
        _chk_longest_sign_run,
    ),
    (
        "balance_before_last_reversal",
        "sum(x[:max((i for i in range(1, 7) if x[i] * x[i - 1] < 0), default=0)])",
        lambda x: sum(x[: max((i for i in range(1, 7) if x[i] * x[i - 1] < 0), default=0)]),
        _chk_balance_before_last_reversal,
    ),
    (
        "peak_minus_trough_day",
        "max(range(8), key=lambda i: (sum(x[:i]), -i)) - min(range(8), key=lambda i: (sum(x[:i]), i))",
        lambda x: max(range(8), key=lambda i: (sum(x[:i]), -i)) - min(range(8), key=lambda i: (sum(x[:i]), i)),
        _chk_peak_minus_trough_day,
    ),
    (
        "overdrawn_double_fee",
        "sum(2 * v if v < 0 and sum(x[:i]) < 0 else v for i, v in enumerate(x))",
        lambda x: sum(2 * v if v < 0 and sum(x[:i]) < 0 else v for i, v in enumerate(x)),
        _chk_overdrawn_double_fee,
    ),
    (
        "rebound_bonus",
        "x[0] + sum(2 * b if a < 0 < b else b for a, b in zip(x, x[1:]))",
        lambda x: x[0] + sum(2 * b if a < 0 < b else b for a, b in zip(x, x[1:])),  # noqa: RUF007
        _chk_rebound_bonus,
    ),
    (
        "interest_on_balance",
        "sum(x) + sum(sum(x[:i]) // 3 for i in range(7))",
        lambda x: sum(x) + sum(sum(x[:i]) // 3 for i in range(7)),
        _chk_interest_on_balance,
    ),
    (
        "barrier_exit_day",
        "next((i for i in range(1, 8) if abs(sum(x[:i])) >= 5), 0)",
        lambda x: next((i for i in range(1, 8) if abs(sum(x[:i])) >= 5), 0),
        _chk_barrier_exit_day,
    ),
    (
        "smoothed_flips",
        "sum(sum(x[i:i + 3]) * sum(x[i + 1:i + 4]) < 0 for i in range(4))",
        lambda x: sum(sum(x[i : i + 3]) * sum(x[i + 1 : i + 4]) < 0 for i in range(4)),
        _chk_smoothed_flips,
    ),
    (
        "walk_range",
        "max(sum(x[:i]) for i in range(8)) - min(sum(x[:i]) for i in range(8))",
        lambda x: max(sum(x[:i]) for i in range(8)) - min(sum(x[:i]) for i in range(8)),
        _chk_walk_range,
    ),
    (
        "underwater_flow",
        "sum(v for i, v in enumerate(x) if sum(x[:i]) < 0)",
        lambda x: sum(v for i, v in enumerate(x) if sum(x[:i]) < 0),
        _chk_underwater_flow,
    ),
    (
        "drawdown_duration",
        "max(j - i for i in range(1, 9) for j in range(i, 9) if all(sum(x[:k]) < max(sum(x[:m]) for m in range(k)) for k in range(i, j)))",
        lambda x: max(
            j - i
            for i in range(1, 9)
            for j in range(i, 9)
            if all(sum(x[:k]) < max(sum(x[:m]) for m in range(k)) for k in range(i, j))
        ),
        _chk_drawdown_duration,
    ),
    (
        "red_area",
        "sum(-sum(x[:i]) for i in range(1, 8) if sum(x[:i]) < 0)",
        lambda x: sum(-sum(x[:i]) for i in range(1, 8) if sum(x[:i]) < 0),
        _chk_red_area,
    ),
)

_BOUNDS: dict[str, tuple[int, int]] = {
    "peak_to_final": (3, 7),
    "max_drawdown": (6, 9),
    "best_gain": (6, 9),
    "worst_losing_streak": (6, 8),
    "sign_flips": (3, 3),
    "credit_minus_debit_days": (-3, 3),
    "record_highs": (1, 2),
    "lag3_rises": (2, 3),
    "first_ruin_day": (3, 7),
    "giveback": (4, 5),
    "longest_credit_run": (2, 4),
    "floored_balance": (3, 7),
    "rolling_spread": (9, 11),
    "after_shock": (-2, 2),
    "balance_at_top_deposit": (1, 4),
    "deposit_withdrawal_gap": (-1, 1),
    "opposed_days": (3, 3),
    "repaid_amount": (6, 8),
    "days_since_high": (2, 5),
    "opening_streak_net": (-3, 3),
    "longest_sign_run": (3, 3),
    "balance_before_last_reversal": (-3, 2),
    "peak_minus_trough_day": (-3, 3),
    "overdrawn_double_fee": (-9, 3),
    "rebound_bonus": (1, 9),
    "interest_on_balance": (-10, 6),
    "barrier_exit_day": (2, 3),
    "smoothed_flips": (1, 1),
    "walk_range": (10, 12),
    "underwater_flow": (0, 2),
    "drawdown_duration": (3, 5),
    "red_area": (3, 20),
}

RULES: tuple[Rule, ...] = tuple(Rule(k, e, f, c, *_BOUNDS[k]) for k, e, f, c in _SPECS)
