"""Word- and phone-level alignment of an ASR hypothesis to its reference.

Word level
----------
Dynamic programming over word lists with six moves:

====== ==================================================== ==============
op     meaning                                              cost
====== ==================================================== ==============
C      ref word == hyp word                                 (0, 0, 0)
S      substitution                                         (1, 1, d)
D      deletion (ref word, no hyp word)                     (1, 1, 0)
I      insertion (hyp word, no ref word)                    (1, 0, 0)
SPLIT  1 ref word <-> 2..``max_span`` hyp words             (1, 1, 0)
MERGE  k = 2..``max_span`` ref words <-> 1 hyp word         (1, k, 0)
====== ==================================================== ==============

Path costs are tuples, summed move by move and compared lexicographically
over the *whole path*: (1) number of edit moves, (2) number of reference
tokens that are not C, (3) sum over substitutions of ``d``, the normalised
phone distance of the two words (so equal-error paths pair phonetically
close words). Remaining exact ties are broken by the last move in the order
C, SPLIT/MERGE, S, D, I (deterministic).

SPLIT/MERGE is allowed only when the concatenation matches *exactly*: equal
strings without spaces, or equal G2P phone strings (:func:`concat_match`).
A fuzzy match (phone distance / longer length <= ``split_tau``) is never an
op; it is recorded as a diagnostic (``TokenAlignment.fuzzy``) on S tokens
whose neighbours are insertions (fuzzy split) or deletions (fuzzy merge).

The G2P is run in lenient mode (:func:`salproj.g2p.safe_g2p`), so no
hypothesis or reference text makes :func:`align` raise. Words the G2P had to
repair carry ``hyp_malformed`` / ``ref_malformed``.

Two token error definitions (the pre-registration chooses one):

``err_string``
    1 iff op != C (string equality after the caller's normalisation).
``err_phone``
    1 iff the phones of the aligned hypothesis differ from the phones of the
    reference after orthographic normalisation (``nukta`` mode). SPLIT and
    MERGE compare concatenated phones: either the per-word phones joined, or
    the G2P of the joined words, so a pure word-boundary difference
    (हिंदुस्तान / हिंदु स्तान) is 0. D is 1; C is 0. Empty phones never match.
    Because SPLIT/MERGE need an exact match, their ``err_phone`` is always 0.

Insertion records (op I, no reference token) carry ``err_string = err_phone
= 1``, so the error count of an utterance is the sum over ``ops``; per
reference token use ``tokens``.

Phone level
-----------
Levenshtein over phone symbols. Insertion and deletion cost 1.
``cost="feature"`` (default): substitution cost :func:`sub_cost`, a feature
distance in [0, 1] (``ʈ↔t̪`` = 0.25, ``tʃ↔s`` = 0.55, ``ʈ↔m`` = 1.0).
``cost="unit"``: every substitution costs 1. For SPLIT the ref phones are
aligned to the concatenated hyp phones; for MERGE the concatenated ref phones
are aligned to the hyp phones and the pairs are given back to each ref token
by ref-phone position.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from salproj import hindi_phones as hp
from salproj.g2p import G2PResult, safe_g2p
from salproj.normalize import orth_word

__all__ = [
    "COSTS",
    "INDEL_COST",
    "Alignment",
    "PhonePair",
    "PhoneStatus",
    "TokenAlignment",
    "align",
    "align_phones",
    "concat_match",
    "coopt_final_epenthesis",
    "coopt_final_vowel_insertion",
    "coopt_phone_status",
    "phone_distance",
    "sub_cost",
    "unit_cost",
]

INDEL_COST = 1.0
COSTS = ("feature", "unit")


_CORONAL = {"dental", "alveolar", "retroflex", "postalveolar", "palatal"}
_LABIAL = {"bilabial", "labiodental"}
_DORSAL = {"velar", "uvular"}
_MANNER_CLASS = {
    "stop": "obstruent",
    "affricate": "obstruent",
    "fricative": "obstruent",
    "nasal": "nasal",
    "trill": "liquid",
    "flap": "liquid",
    "lateral": "liquid",
    "approximant": "liquid",
}
_HEIGHT_IDX = {h: i for i, h in enumerate(hp.HEIGHTS)}
_BACK_IDX = {b: i for i, b in enumerate(hp.BACKNESS)}
_GLIDE_VOWEL = {"j": {"ɪ", "iː", "ɪ̃", "ĩː"}, "ʋ": {"ʊ", "uː", "ʊ̃", "ũː"}}

# Feature weights (documented in docs/pipeline.md).
W_PLACE_NEAR = 0.25  # within coronal or within dorsal
W_PLACE_LABIAL = 0.10  # bilabial <-> labiodental
W_PLACE_FAR = 0.40
W_MANNER_NEAR = 0.30  # same manner class
W_MANNER_FAR = 0.50
W_VOICE = 0.20
W_ASP = 0.15
W_BREATHY = 0.15
W_HEIGHT_STEP = 0.08
W_BACK_STEP = 0.15
W_ROUND = 0.10
W_LENGTH = 0.15
W_NASAL = 0.15
W_GLIDE_VOWEL = 0.50


def _place_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    for group in (_CORONAL, _DORSAL):
        if a in group and b in group:
            return W_PLACE_NEAR
    if a in _LABIAL and b in _LABIAL:
        return W_PLACE_LABIAL
    return W_PLACE_FAR


def sub_cost(a: str, b: str) -> float:
    """Feature-based substitution cost between two inventory phones, in [0, 1]."""
    if a == b:
        return 0.0
    fa, fb = hp.features(a), hp.features(b)
    if fa.kind == "consonant" and fb.kind == "consonant":
        c = _place_cost(fa.place, fb.place)
        if fa.manner != fb.manner:
            same = _MANNER_CLASS[fa.manner] == _MANNER_CLASS[fb.manner]
            c += W_MANNER_NEAR if same else W_MANNER_FAR
        c += W_VOICE * (fa.voiced != fb.voiced)
        c += W_ASP * (fa.aspirated != fb.aspirated)
        c += W_BREATHY * (fa.breathy != fb.breathy)
        return min(1.0, round(c, 4))
    if fa.kind == "vowel" and fb.kind == "vowel":
        c = W_HEIGHT_STEP * abs(_HEIGHT_IDX[fa.height] - _HEIGHT_IDX[fb.height])
        c += W_BACK_STEP * abs(_BACK_IDX[fa.backness] - _BACK_IDX[fb.backness])
        c += W_ROUND * (fa.rounded != fb.rounded)
        c += W_LENGTH * (fa.long != fb.long)
        c += W_NASAL * (fa.nasal != fb.nasal)
        return min(1.0, round(c, 4))
    cons, vow = (a, b) if fa.kind == "consonant" else (b, a)
    if vow in _GLIDE_VOWEL.get(cons, ()):
        return W_GLIDE_VOWEL
    return 1.0


@dataclass(frozen=True)
class PhonePair:
    ref: str | None
    hyp: str | None
    cost: float

    @property
    def op(self) -> str:
        if self.ref is None:
            return "I"
        if self.hyp is None:
            return "D"
        return "C" if self.ref == self.hyp else "S"


def unit_cost(a: str, b: str) -> float:
    """Unit substitution cost: 0 if equal, else 1."""
    return 0.0 if a == b else 1.0


def _cost_fn(cost: str) -> Callable[[str, str], float]:
    if cost == "feature":
        return sub_cost
    if cost == "unit":
        return unit_cost
    raise ValueError(f"cost must be one of {COSTS}, got {cost!r}")


def align_phones(ref: Sequence[str], hyp: Sequence[str], cost: str = "feature") -> list[PhonePair]:
    """Minimum-cost phone alignment (ties: substitution, deletion, insertion)."""
    sc = _cost_fn(cost)
    n, m = len(ref), len(hyp)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i * INDEL_COST
    for j in range(1, m + 1):
        d[0][j] = j * INDEL_COST
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j - 1] + sc(ref[i - 1], hyp[j - 1]),
                d[i - 1][j] + INDEL_COST,
                d[i][j - 1] + INDEL_COST,
            )
    pairs: list[PhonePair] = []
    i, j = n, m
    eps = 1e-9
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c = sc(ref[i - 1], hyp[j - 1])
            if abs(d[i][j] - (d[i - 1][j - 1] + c)) < eps:
                pairs.append(PhonePair(ref[i - 1], hyp[j - 1], c))
                i, j = i - 1, j - 1
                continue
        if i > 0 and abs(d[i][j] - (d[i - 1][j] + INDEL_COST)) < eps:
            pairs.append(PhonePair(ref[i - 1], None, INDEL_COST))
            i -= 1
        else:
            pairs.append(PhonePair(None, hyp[j - 1], INDEL_COST))
            j -= 1
    pairs.reverse()
    return pairs


def phone_distance(ref: Sequence[str], hyp: Sequence[str], cost: str = "feature") -> float:
    """Total cost of :func:`align_phones`."""
    return sum(p.cost for p in align_phones(ref, hyp, cost))


# ---------------------------------------------------------------------------
# Co-optimal unit-cost alignments (pre-registration §5.1, P1 outcome)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PhoneStatus:
    """Fate of one reference phone over all co-optimal unit-cost alignments.

    ``outcomes``: the hypothesis phones aligned to this phone in at least one
    co-optimal alignment; ``None`` in the set means "deleted".
    ``y``: 1 if every co-optimal alignment substitutes or deletes the phone,
    0 if every one matches it to an identical phone, ``None`` otherwise
    (ambiguous: the prereg drops and counts such rows).
    """

    index: int
    ref: str
    y: int | None
    outcomes: frozenset

    @property
    def ambiguous(self) -> bool:
        return self.y is None

    @property
    def hyp(self) -> str | None:
        """The single substituting hypothesis phone if ``y == 1`` and every
        co-optimal alignment agrees on it; ``None`` otherwise (deleted or ambiguous)."""
        if self.y == 1 and len(self.outcomes) == 1:
            (h,) = self.outcomes
            return h
        return None

    @property
    def deleted(self) -> bool | None:
        """True if deleted in every co-optimal alignment, False if never, None if mixed."""
        if self.outcomes == frozenset({None}):
            return True
        return None if None in self.outcomes else False


def _unit_tables(ref: Sequence[str], hyp: Sequence[str]):
    """Prefix (F) and suffix (B) unit-cost edit-distance tables."""
    n, m = len(ref), len(hyp)
    F = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 or j == 0:
                F[i][j] = i + j
            else:
                F[i][j] = min(
                    F[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), F[i - 1][j] + 1, F[i][j - 1] + 1
                )
    B = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i == n or j == m:
                B[i][j] = (n - i) + (m - j)
            else:
                B[i][j] = min(
                    B[i + 1][j + 1] + (ref[i] != hyp[j]), B[i + 1][j] + 1, B[i][j + 1] + 1
                )
    return F, B


def coopt_phone_status(ref: Sequence[str], hyp: Sequence[str]) -> list[PhoneStatus]:
    """Status of every reference phone over all co-optimal unit-cost alignments.

    An edge of the edit graph lies on some optimal path iff prefix cost + edge
    cost + suffix cost equals the optimum; every optimal path consumes
    reference phone ``i`` through exactly one diagonal or deletion edge of row
    ``i``, so the union over those edges is the set of its fates.
    """
    ref = [hp.canon(p) for p in ref]
    hyp = [hp.canon(p) for p in hyp]
    n, m = len(ref), len(hyp)
    F, B = _unit_tables(ref, hyp)
    opt = F[n][m]
    out: list[PhoneStatus] = []
    for i in range(n):
        fates: set = set()
        for j in range(m + 1):
            if j < m and F[i][j] + (ref[i] != hyp[j]) + B[i + 1][j + 1] == opt:
                fates.add(hyp[j])
            if F[i][j] + 1 + B[i + 1][j] == opt:
                fates.add(None)
        if fates == {ref[i]}:
            y: int | None = 0
        elif ref[i] not in fates:
            y = 1
        else:
            y = None
        out.append(PhoneStatus(i, ref[i], y, frozenset(fates)))
    return out


def _trailing_insertions(ref: Sequence[str], hyp: Sequence[str]) -> dict[int, int]:
    """For each column k: number of co-optimal unit-cost alignments whose
    insertions after the last reference phone are exactly ``hyp[k:]``.

    Once a path reaches row n (all reference phones consumed) it can only
    insert, so its trailing insertions are fixed by the column k where it
    enters row n.
    """
    ref = [hp.canon(p) for p in ref]
    hyp = [hp.canon(p) for p in hyp]
    n, m = len(ref), len(hyp)
    if n == 0:
        return {0: 1}
    F, B = _unit_tables(ref, hyp)
    opt = F[n][m]
    # C[i][j]: number of optimal-edge paths from (0, 0) to (i, j) on optimal paths
    C = [[0] * (m + 1) for _ in range(n + 1)]
    C[0][0] = 1
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) == (0, 0) or F[i][j] + B[i][j] != opt:
                continue
            c = 0
            if i > 0 and j > 0 and F[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]) == F[i][j]:
                c += C[i - 1][j - 1]
            if i > 0 and F[i - 1][j] + 1 == F[i][j]:
                c += C[i - 1][j]
            if j > 0 and F[i][j - 1] + 1 == F[i][j] and i < n:
                c += C[i][j - 1]  # insertions inside the word; row n handled below
            C[i][j] = c
    out: dict[int, int] = {}
    for k in range(m + 1):
        if F[n][k] + B[n][k] == opt and C[n][k]:
            out[k] = C[n][k]  # entered row n at column k (from row n - 1)
    return out


def coopt_final_vowel_insertion(ref: Sequence[str], hyp: Sequence[str]) -> int | None:
    """1 if every co-optimal unit-cost alignment inserts a vowel after the last
    reference phone, 0 if none does, ``None`` if only some do."""
    hyp = [hp.canon(p) for p in hyp]
    counts = _trailing_insertions(ref, hyp)
    has = [any(hp.is_vowel(h) for h in hyp[k:]) for k in counts]
    if all(has):
        return 1
    if not any(has):
        return 0
    return None


def coopt_final_epenthesis(ref: Sequence[str], hyp: Sequence[str]) -> int | None:
    """Final epenthesis over co-optimal unit-cost alignments (prereg §5.2.1).

    1 iff in every co-optimal alignment exactly one phone is inserted after
    the last reference phone and that phone is a vowel; 0 iff no co-optimal
    alignment inserts a vowel after the last reference phone; ``None``
    otherwise (ambiguous, or two or more phones inserted there).
    """
    hyp = [hp.canon(p) for p in hyp]
    counts = _trailing_insertions(ref, hyp)
    one_vowel = [len(hyp) - k == 1 and hp.is_vowel(hyp[k]) for k in counts]
    any_vowel = [any(hp.is_vowel(h) for h in hyp[k:]) for k in counts]
    if all(one_vowel):
        return 1
    if not any(any_vowel):
        return 0
    return None


@dataclass
class TokenAlignment:
    """Alignment record for one reference token (or one inserted hyp word).

    ``op`` is one of C, S, D, I, SPLIT, MERGE. ``hyp_indices`` lists the hyp
    words aligned to this token; for MERGE, ``group_ref_indices`` lists all
    ref tokens that share the hyp word. ``phone_pairs`` holds the pairs that
    belong to this token. ``err_string`` / ``err_phone``: see module doc.
    ``fuzzy``: ``None``, or ``("split", hyp indices)`` / ``("merge", ref
    indices)`` when an S token and its inserted/deleted neighbours match
    fuzzily after concatenation (diagnostic only).
    """

    ref_index: int | None
    ref_word: str | None
    hyp_indices: tuple[int, ...]
    hyp_words: tuple[str, ...]
    op: str
    phone_pairs: list[PhonePair] = field(default_factory=list)
    group_ref_indices: tuple[int, ...] = ()
    concat_match: str | None = None  # "string" | "phones" for SPLIT/MERGE
    err_string: int = 0
    err_phone: int = 0
    ref_malformed: bool = False
    hyp_malformed: bool = False
    hyp_latin: bool = False  # some hyp word is (partly) Latin script (G2P flag code_mixed)
    fuzzy: tuple | None = None

    @property
    def correct(self) -> bool:
        return self.op == "C"

    @property
    def ref_phones(self) -> list[str]:
        return [p.ref for p in self.phone_pairs if p.ref is not None]

    @property
    def hyp_phones(self) -> list[str]:
        return [p.hyp for p in self.phone_pairs if p.hyp is not None]


@dataclass
class Alignment:
    ref_words: list[str]
    hyp_words: list[str]
    ops: list[TokenAlignment]  # in order, including insertions
    cost: str = "feature"

    @property
    def tokens(self) -> list[TokenAlignment]:
        """One record per reference token, in reference order."""
        return [t for t in self.ops if t.ref_index is not None]

    @property
    def insertions(self) -> list[TokenAlignment]:
        return [t for t in self.ops if t.op == "I"]

    def counts(self) -> dict[str, int]:
        out = {k: 0 for k in ("C", "S", "D", "I", "SPLIT", "MERGE")}
        for t in self.ops:
            out[t.op] += 1
        return out


PhoneFn = Callable[[str], Sequence[str]]
G2PFn = Callable[[str], G2PResult]


def _safe_phones(word: str) -> tuple[str, ...]:
    return safe_g2p(word).phones


def concat_match(
    left: Sequence[str],
    right: Sequence[str],
    phones: PhoneFn = _safe_phones,
    split_tau: float = 0.25,
    cost: str = "feature",
) -> str | None:
    """Does the concatenation of ``left`` words match that of ``right`` words?

    Returns ``"string"``, ``"phones"``, ``"fuzzy"`` or ``None``. Only the
    first two allow a SPLIT/MERGE op in :func:`align`.
    """
    if "".join(left) == "".join(right):
        return "string"
    pl = [p for w in left for p in phones(w)]
    pr = [p for w in right for p in phones(w)]
    if pl == pr and pl:
        return "phones"
    close = pl and pr and phone_distance(pl, pr, cost) / max(len(pl), len(pr)) <= split_tau
    if split_tau > 0 and close:
        return "fuzzy"
    return None


_RANK = {"C": 0, "SPLIT": 1, "MERGE": 1, "S": 2, "D": 3, "I": 4}


def _add(a: tuple, b: tuple) -> tuple:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def align(
    ref: Sequence[str] | str,
    hyp: Sequence[str] | str,
    g2p: G2PFn = safe_g2p,
    max_span: int = 4,
    split_tau: float = 0.25,
    word_equal: Callable[[str, str], bool] | None = None,
    cost: str = "feature",
    nukta: str = "keep",
    fuzzy_cost: str | None = None,
) -> Alignment:
    """Align hypothesis words to reference words; then phones within each pair.

    ``ref``/``hyp`` are word lists or whitespace-separated strings that are
    already normalised. ``g2p`` maps a word to a :class:`G2PResult` and must
    not raise (default: lenient G2P). ``word_equal`` decides a C match
    (default: string equality). ``split_tau`` only controls the fuzzy
    diagnostic. ``cost`` is the phone substitution cost (``"feature"`` or
    ``"unit"``). ``nukta`` is the nukta mode used for ``err_phone``.
    ``fuzzy_cost`` (default: ``cost``) is the phone cost used only to find
    the fuzzy split/merge window (prereg robustness R16: ``"unit"``); it does
    not change the word alignment.
    """
    sc_name = cost
    _cost_fn(sc_name)
    R = ref.split() if isinstance(ref, str) else list(ref)
    H = hyp.split() if isinstance(hyp, str) else list(hyp)
    eq = word_equal or (lambda a, b: a == b)
    n, m = len(R), len(H)

    def ph(w: str) -> tuple[str, ...]:
        return g2p(w).phones

    def malformed(ws: Sequence[str]) -> bool:
        return any("malformed" in g2p(w).flags for w in ws)

    def latin(ws: Sequence[str]) -> bool:
        return any("code_mixed" in g2p(w).flags for w in ws)

    cm_cache: dict[tuple[int, int, int, int], str | None] = {}

    def cm(i0: int, i1: int, j0: int, j1: int) -> str | None:
        key = (i0, i1, j0, j1)
        if key not in cm_cache:
            cm_cache[key] = concat_match(R[i0:i1], H[j0:j1], ph, split_tau, sc_name)
        return cm_cache[key]

    sd_cache: dict[tuple[int, int], float] = {}

    def sub_dist(i: int, j: int) -> float:
        if (i, j) not in sd_cache:
            pr, phh = list(ph(R[i])), list(ph(H[j]))
            L = max(len(pr), len(phh), 1)
            sd_cache[(i, j)] = min(1.0, phone_distance(pr, phh, sc_name) / L)
        return sd_cache[(i, j)]

    INF = (float("inf"), float("inf"), float("inf"))
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    bp: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    d[0][0] = (0, 0, 0.0)
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            cands: list[tuple[tuple, int, tuple]] = []
            if i > 0 and j > 0:
                if eq(R[i - 1], H[j - 1]):
                    cands.append((d[i - 1][j - 1], _RANK["C"], ("C", i - 1, j - 1, None)))
                else:
                    c = (1, 1, sub_dist(i - 1, j - 1))
                    cands.append((_add(d[i - 1][j - 1], c), _RANK["S"], ("S", i - 1, j - 1, None)))
            if i > 0:
                cands.append((_add(d[i - 1][j], (1, 1, 0)), _RANK["D"], ("D", i - 1, j, None)))
            if j > 0:
                cands.append((_add(d[i][j - 1], (1, 0, 0)), _RANK["I"], ("I", i, j - 1, None)))
            for k in range(2, max_span + 1):
                if i > 0 and j - k >= 0:
                    how = cm(i - 1, i, j - k, j)
                    if how in ("string", "phones"):
                        c = _add(d[i - 1][j - k], (1, 1, 0))
                        cands.append((c, _RANK["SPLIT"], ("SPLIT", i - 1, j - k, how)))
                if j > 0 and i - k >= 0:
                    how = cm(i - k, i, j - 1, j)
                    if how in ("string", "phones"):
                        c = _add(d[i - k][j - 1], (1, k, 0))
                        cands.append((c, _RANK["MERGE"], ("MERGE", i - k, j - 1, how)))
            best = min(cands, key=lambda c: (c[0], c[1]))
            d[i][j] = best[0]
            bp[i][j] = best[2]

    steps = []
    i, j = n, m
    while i > 0 or j > 0:
        op, pi, pj, how = bp[i][j]
        steps.append((op, pi, i, pj, j, how))
        i, j = pi, pj
    steps.reverse()

    def orth_forms(ws: Sequence[str]) -> list[list[str]]:
        """Phones of the words after orthographic normalisation: the per-word
        concatenation and, for several words, the G2P of the joined string."""
        norm = [orth_word(w, nukta)[0] for w in ws]
        forms = [[p for w in norm for p in ph(w)]]
        if len(norm) > 1:
            forms.append(list(ph("".join(norm))))
        return forms

    def phone_error(rws: Sequence[str], hws: Sequence[str]) -> int:
        a, b = orth_forms(rws), orth_forms(hws)
        return int(not any(x == y and x for x in a for y in b))

    ops: list[TokenAlignment] = []
    for op, i0, i1, j0, j1, how in steps:
        rws, hws = R[i0:i1], H[j0:j1]
        hidx = tuple(range(j0, j1))
        hm = malformed(hws)
        hl = latin(hws)
        if op == "I":
            pairs = [PhonePair(None, p, INDEL_COST) for p in ph(hws[0])]
            ops.append(
                TokenAlignment(
                    None,
                    None,
                    hidx,
                    tuple(hws),
                    "I",
                    pairs,
                    err_string=1,
                    err_phone=1,
                    hyp_malformed=hm,
                    hyp_latin=hl,
                )
            )
            continue
        rm = malformed(rws)
        if op == "D":
            pairs = [PhonePair(p, None, INDEL_COST) for p in ph(rws[0])]
            ops.append(
                TokenAlignment(i0, rws[0], (), (), "D", pairs, err_string=1, err_phone=1,
                               ref_malformed=rm)
            )  # fmt: skip
            continue
        e_phone = 0 if op == "C" else phone_error(rws, hws)
        if op in ("C", "S", "SPLIT"):
            hp_ = [p for w in hws for p in ph(w)]
            pairs = align_phones(list(ph(rws[0])), hp_, sc_name)
            ops.append(
                TokenAlignment(
                    i0, rws[0], hidx, tuple(hws), op, pairs, concat_match=how,
                    err_string=int(op != "C"), err_phone=e_phone,
                    ref_malformed=rm, hyp_malformed=hm, hyp_latin=hl,
                )
            )  # fmt: skip
        else:  # MERGE
            per_ref = [list(ph(w)) for w in rws]
            pairs = align_phones([p for x in per_ref for p in x], list(ph(hws[0])), sc_name)
            buckets = _distribute(pairs, [len(x) for x in per_ref])
            group = tuple(range(i0, i1))
            for k, w in enumerate(rws):
                ops.append(
                    TokenAlignment(
                        i0 + k, w, hidx, tuple(hws), "MERGE", buckets[k], group,
                        concat_match=how, err_string=1, err_phone=e_phone,
                        ref_malformed=malformed([w]), hyp_malformed=hm, hyp_latin=hl,
                    )
                )  # fmt: skip
    fz = sc_name if fuzzy_cost is None else fuzzy_cost
    _cost_fn(fz)
    _mark_fuzzy(ops, R, H, ph, split_tau, max_span, fz)
    return Alignment(R, H, ops, sc_name)


def _mark_fuzzy(ops, R, H, ph, split_tau, max_span, cost) -> None:
    """Diagnostic: S tokens whose I/D neighbours would form a fuzzy SPLIT/MERGE."""
    if split_tau <= 0:
        return
    for k, t in enumerate(ops):
        if t.op != "S":
            continue
        # fuzzy split: the S hyp word plus adjacent inserted words
        lo = k
        while lo > 0 and ops[lo - 1].op == "I":
            lo -= 1
        hi = k
        while hi + 1 < len(ops) and ops[hi + 1].op == "I":
            hi += 1
        hyp_ids = [j for o in ops[lo : hi + 1] for j in o.hyp_indices]
        pos = hyp_ids.index(t.hyp_indices[0])
        found = _fuzzy_window(
            [t.ref_word], hyp_ids, pos, lambda ids: [H[x] for x in ids], ph, split_tau,
            max_span, cost, side="hyp",
        )  # fmt: skip
        if found:
            t.fuzzy = ("split", tuple(found))
            continue
        # fuzzy merge: the S ref word plus adjacent deleted ref words
        lo = k
        while lo > 0 and ops[lo - 1].op == "D":
            lo -= 1
        hi = k
        while hi + 1 < len(ops) and ops[hi + 1].op == "D":
            hi += 1
        ref_ids = [o.ref_index for o in ops[lo : hi + 1]]
        pos = ref_ids.index(t.ref_index)
        found = _fuzzy_window(
            [t.hyp_words[0]], ref_ids, pos, lambda ids: [R[x] for x in ids], ph, split_tau,
            max_span, cost, side="ref",
        )  # fmt: skip
        if found:
            for o in ops[lo : hi + 1]:
                if o.ref_index in found:
                    o.fuzzy = ("merge", tuple(found))


def _fuzzy_window(one, ids, pos, words_of, ph, split_tau, max_span, cost, side):
    for size in range(2, max_span + 1):
        for start in range(max(0, pos - size + 1), min(pos, len(ids) - size) + 1):
            window = ids[start : start + size]
            many = words_of(window)
            left, right = (one, many) if side == "hyp" else (many, one)
            if concat_match(left, right, ph, split_tau, cost) == "fuzzy":
                return window
    return None


def _distribute(pairs: list[PhonePair], lengths: list[int]) -> list[list[PhonePair]]:
    """Give each phone pair to the ref word that owns its ref phone.

    Insertions go to the word of the preceding ref phone (the first word if
    they come before any ref phone).
    """
    buckets: list[list[PhonePair]] = [[] for _ in lengths]
    bounds = []
    acc = 0
    for L in lengths:
        acc += L
        bounds.append(acc)
    seen = 0
    for p in pairs:
        if p.ref is not None:
            seen += 1
            k = next(b for b, end in enumerate(bounds) if seen <= end)
        else:
            k = next((b for b, end in enumerate(bounds) if seen <= end and seen > 0), None)
            if k is None:
                k = 0 if seen == 0 else len(lengths) - 1
        buckets[k].append(p)
    return buckets
