"""32 authored string rules. Expressions are display text only; nothing is evaluated.

Each spec is (key, expression, compute, check). ``compute`` mirrors the expression
with Python builtins; ``check`` reaches the same integer by explicit scans or
arithmetic. Bounds and input pairs in ``_PLACEMENT`` were found once by a bounded,
deterministic search over short strings (see tests for the invariants).
"""

from collections.abc import Callable
from itertools import groupby

from lab.invariance.rules import Rule

VOWELS = "aeiou"


def _starts(x: str) -> list[int]:
    """Indexes where a space-separated word begins."""
    return [i for i, c in enumerate(x) if c != " " and (i == 0 or x[i - 1] == " ")]


def _words(x: str) -> list[str]:
    out, cur = [], ""
    for c in x + " ":
        if c == " ":
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += c
    return out


def _find_e(x: str) -> int:
    head, sep, _ = x.partition("e")
    return len(head) if sep else -1


def _ord_range(x: str) -> int:
    lo = hi = x.encode()[0]
    for b in x.encode():
        lo, hi = min(lo, b), max(hi, b)
    return hi - lo


def _mod17(x: str) -> int:
    r = 0
    for b in x.encode():
        r = (r + b) % 17
    return r


def _norm_len(x: str) -> int:
    return sum(c != " " for c in x) + max(len(_starts(x)) - 1, 0)


def _longest_word(x: str) -> int:
    best = run = 0
    for c in x:
        run = 0 if c == " " else run + 1
        best = max(best, run)
    return best


def _mirror(x: str) -> int:
    n = len(x)
    return 2 * sum(x[i] == x[n - 1 - i] for i in range(n // 2)) + n % 2


def _digits_mod_50(x: str) -> int:
    r = 0
    for c in x:
        if "0" <= c <= "9":
            r = (r * 10 + ord(c) - 48) % 50
    return r


def _letter_runs(x: str) -> int:
    def alpha(c: str) -> bool:
        return "a" <= c.lower() <= "z"

    return sum(alpha(c) and (i == 0 or not alpha(x[i - 1])) for i, c in enumerate(x))


def _popcount_sum(x: str) -> int:
    n, bits = sum(x.encode()), 0
    while n:
        bits += n & 1
        n >>= 1
    return bits


def _tail_after_space(x: str) -> int:
    i = x.find(" ")
    return 0 if i < 0 else len(x) - i - 1


def _last_word(x: str) -> int:
    n = 0
    for c in reversed(x):
        if c == " ":
            break
        n += 1
    return n


def _gap_between_a(x: str) -> int:
    best = run = 0
    for c in x:
        run = 0 if c == "a" else run + 1
        best = max(best, run)
    return best


def _leading_ab(x: str) -> int:
    n = 0
    while n < len(x) and x[n] in "ab":
        n += 1
    return n


def _a_span(x: str) -> int:
    at = [i for i, c in enumerate(x) if c == "a"]
    return at[-1] - at[0] if at else 0


def _max_frequency(x: str) -> int:
    tally = [0] * 128
    for b in x.encode():
        tally[b] += 1
    return max(tally)


def _palindrome_words(x: str) -> int:
    return sum(all(w[i] == w[-1 - i] for i in range(len(w) // 2)) for w in _words(x))


def _duplicate_words(x: str) -> int:
    ws = _words(x)
    return sum(w in ws[:j] for j, w in enumerate(ws))


_SPECS: tuple[tuple[str, str, Callable[[str], int], Callable[[str], int]], ...] = (
    (
        "word_count",
        "len(x.split())",
        lambda x: len(x.split()),
        lambda x: len(_starts(x)),
    ),
    (
        "count_a",
        'x.count("a")',
        lambda x: x.count("a"),
        lambda x: len(x) - len(x.replace("a", "")),
    ),
    ("find_e", 'x.find("e")', lambda x: x.find("e"), _find_e),
    (
        "ord_sum_mod_17",
        "sum(map(ord, x)) % 17",
        lambda x: sum(map(ord, x)) % 17,
        _mod17,
    ),
    (
        "distinct_chars",
        "len(set(x))",
        lambda x: len(set(x)),
        lambda x: sum(c not in x[:i] for i, c in enumerate(x)),
    ),
    (
        "ord_range",
        "max(map(ord, x)) - min(map(ord, x))",
        lambda x: max(map(ord, x)) - min(map(ord, x)),
        _ord_range,
    ),
    (
        "normalized_length",
        'len(" ".join(x.split()))',
        lambda x: len(" ".join(x.split())),
        _norm_len,
    ),
    (
        "upper_count",
        "sum(c.isupper() for c in x)",
        lambda x: sum(c.isupper() for c in x),
        lambda x: sum(1 for b in x.encode() if 65 <= b <= 90),
    ),
    (
        "vowel_count",
        'sum(c in "aeiou" for c in x)',
        lambda x: sum(c in VOWELS for c in x),
        lambda x: sum(x.count(v) for v in VOWELS),
    ),
    (
        "longest_word",
        "len(max(x.split(), key=len))",
        lambda x: len(max(x.split(), key=len)),
        _longest_word,
    ),
    (
        "adjacent_equal",
        "sum(a == b for a, b in zip(x, x[1:]))",
        lambda x: sum(a == b for a, b in zip(x, x[1:])),  # noqa: RUF007
        lambda x: len(x) - sum(1 for _ in groupby(x)),
    ),
    (
        "mirror_matches",
        "sum(x[i] == x[-1 - i] for i in range(len(x)))",
        lambda x: sum(x[i] == x[-1 - i] for i in range(len(x))),
        _mirror,
    ),
    (
        "vowel_initial_words",
        'sum(w[0] in "aeiou" for w in x.split())',
        lambda x: sum(w[0] in VOWELS for w in x.split()),
        lambda x: sum(x[i] in VOWELS for i in _starts(x)),
    ),
    (
        "first_minus_last",
        "ord(x[0]) - ord(x[-1])",
        lambda x: ord(x[0]) - ord(x[-1]),
        lambda x: x.encode()[0] - x.encode()[::-1][0],
    ),
    (
        "ab_ba_pairs",
        'x.count("ab") + x.count("ba")',
        lambda x: x.count("ab") + x.count("ba"),
        lambda x: sum({x[i], x[i + 1]} == {"a", "b"} for i in range(len(x) - 1)),
    ),
    (
        "leading_ab_run",
        'len(x) - len(x.lstrip("ab"))',
        lambda x: len(x) - len(x.lstrip("ab")),
        _leading_ab,
    ),
    (
        "digit_sum",
        "sum(map(int, filter(str.isdigit, x)))",
        lambda x: sum(map(int, filter(str.isdigit, x))),
        lambda x: sum(b - 48 for b in x.encode() if 48 <= b <= 57),
    ),
    (
        "digits_mod_50",
        'int("".join(c for c in x if c.isdigit()) or "0") % 50',
        lambda x: int("".join(c for c in x if c.isdigit()) or "0") % 50,
        _digits_mod_50,
    ),
    (
        "letter_runs",
        "sum(c.isupper() for c in x.title())",
        lambda x: sum(c.isupper() for c in x.title()),
        _letter_runs,
    ),
    (
        "first_char_rank",
        "sorted(x).index(x[0])",
        lambda x: sorted(x).index(x[0]),
        lambda x: sum(c < x[0] for c in x),
    ),
    (
        "ord_sum_popcount",
        'bin(sum(map(ord, x))).count("1")',
        lambda x: bin(sum(map(ord, x))).count("1"),  # noqa: FURB161
        _popcount_sum,
    ),
    (
        "tail_after_space",
        'len(x.partition(" ")[2])',
        lambda x: len(x.partition(" ")[2]),
        _tail_after_space,
    ),
    (
        "last_word_len",
        'len(x.rsplit(" ", 1)[-1])',
        lambda x: len(x.rsplit(" ", 1)[-1]),
        _last_word,
    ),
    (
        "ab_collapse_len",
        'len(x.replace("ab", "b"))',
        lambda x: len(x.replace("ab", "b")),
        lambda x: len(x) - sum(x[i : i + 2] == "ab" for i in range(len(x))),
    ),
    (
        "ascents",
        "sum(a < b for a, b in zip(x, x[1:]))",
        lambda x: sum(a < b for a, b in zip(x, x[1:])),  # noqa: RUF007
        lambda x: sum(max(0, min(1, ord(x[i + 1]) - ord(x[i]))) for i in range(len(x) - 1)),
    ),
    (
        "longest_gap_between_a",
        'len(max(x.split("a"), key=len))',
        lambda x: len(max(x.split("a"), key=len)),
        _gap_between_a,
    ),
    (
        "max_frequency",
        "max(x.count(c) for c in x)",
        lambda x: max(x.count(c) for c in x),
        _max_frequency,
    ),
    (
        "a_b_product",
        'x.count("a") * x.count("b")',
        lambda x: x.count("a") * x.count("b"),
        lambda x: sum(p == "a" and q == "b" for p in x for q in x),
    ),
    (
        "palindrome_words",
        "sum(w == w[::-1] for w in x.split())",
        lambda x: sum(w == w[::-1] for w in x.split()),
        _palindrome_words,
    ),
    (
        "duplicate_words",
        "len(x.split()) - len(set(x.split()))",
        lambda x: len(x.split()) - len(set(x.split())),
        _duplicate_words,
    ),
    (
        "alpha_position_sum",
        "sum(ord(c) - 96 for c in x.lower() if c.isalpha())",
        lambda x: sum(ord(c) - 96 for c in x.lower() if c.isalpha()),
        lambda x: sum((b | 32) - 96 for b in x.encode() if 65 <= b <= 90 or 97 <= b <= 122),
    ),
    (
        "a_span",
        'x.rfind("a") - x.find("a")',
        lambda x: x.rfind("a") - x.find("a"),
        _a_span,
    ),
)

# key -> (low, high, three input pairs crossing bins (0,1), (1,2), (0,2))
_PLACEMENT: dict[str, tuple[int, int, tuple[tuple[str, str], ...]]] = {
    "word_count": (2, 2, (("aa", "a a"), ("a a a", "a aa"), ("aab", "a a b"))),
    "count_a": (1, 1, (("a", "b"), ("ab", "aa"), ("aac", "c"))),
    "find_e": (1, 3, (("a", "ae"), ("aaaae", "aaae"), ("aaab", "aaabe"))),
    "ord_sum_mod_17": (5, 11, (("aa", "aaa"), ("ab", "a"), ("aaab", "aab"))),
    "distinct_chars": (2, 2, (("c", "bc"), ("abc", "ac"), ("b", "abd"))),
    "ord_range": (3, 7, (("ea", "e"), ("ag", "ak"), ("ck", "c"))),
    "normalized_length": (3, 3, (("ac", "a c"), ("a ab", "a b"), ("ab", "a ba"))),
    "upper_count": (1, 1, (("A", "a"), ("B", "AB"), ("AA", "b"))),
    "vowel_count": (2, 2, (("a", "aa"), ("aae", "ae"), ("e", "aea"))),
    "longest_word": (2, 4, (("ab", "b"), ("aaaa", "aaaaa"), ("aaaba", "a a a"))),
    "adjacent_equal": (1, 2, (("b", "bb"), ("aaaa", "aaa"), ("bab", "bbbb"))),
    "mirror_matches": (2, 4, (("cc", "c"), ("abba", "ab ba"), ("ababa", "abab"))),
    "vowel_initial_words": (1, 1, (("c", "e"), ("a e", "ae"), ("ba", "e a"))),
    "first_minus_last": (-2, 2, (("aa", "aae"), ("c", "gc"), ("kg", "ag"))),
    "ab_ba_pairs": (1, 2, (("b", "ba"), ("abab", "aab"), ("aa", "baba"))),
    "leading_ab_run": (1, 3, (("a", "c"), ("aab", "aaba"), ("baaa", "caaa"))),
    "digit_sum": (3, 8, (("1", "3"), ("9", "5"), ("a", "9a"))),
    "digits_mod_50": (10, 30, (("11", "1"), ("12", "92"), ("97", "7"))),
    "letter_runs": (1, 1, (("-", "a"), ("a-a", "-a"), ("--", "a-b"))),
    "first_char_rank": (1, 2, (("ba", "a"), ("baa", "baaa"), ("caaa", "aaa"))),
    "ord_sum_popcount": (4, 5, (("b", "e"), ("cddd", "cdd"), ("dddd", "dcdd"))),
    "tail_after_space": (1, 3, (("a b", "ab"), ("a a a", "a a aa"), ("a aaaa", "aaaaa"))),
    "last_word_len": (2, 2, (("b", "bc"), ("aab", "ab"), ("a a", "aaa"))),
    "ab_collapse_len": (3, 5, (("a d", "ad"), ("aaaaa", "aaaaaa"), ("acbacb", "abab"))),
    "ascents": (1, 1, (("b", "bd"), ("abd", "ad"), ("aa", "aabc"))),
    "longest_gap_between_a": (2, 2, (("bd", "d"), ("bc", "bbc"), ("bbb", "bab"))),
    "max_frequency": (2, 2, (("d", "dd"), ("bbb", "bb"), ("c", "ccc"))),
    "a_b_product": (1, 2, (("ba", "aa"), ("aba", "abaa"), ("aaba", "aaa"))),
    "palindrome_words": (1, 2, (("ac", "c"), ("a a c", "aa c"), ("ccb", "c c b"))),
    "duplicate_words": (1, 1, (("b b", "bb"), ("a a b", "a a a"), ("b b b", "b bb"))),
    "alpha_position_sum": (4, 9, (("a", "d"), ("ee", "e"), ("b", "bce"))),
    "a_span": (1, 1, (("aac", "ac"), ("aab", "aaa"), ("aba", "ab"))),
}

RULES: tuple[Rule, ...] = tuple(
    Rule(key, expr, compute, check, *_PLACEMENT[key]) for key, expr, compute, check in _SPECS
)
