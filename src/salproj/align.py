"""Word- and phone-level alignment of an ASR hypothesis to its reference.

Word level
----------
Levenshtein alignment over word lists with five moves:

====== ==================================================== ======
op     meaning                                              cost
====== ==================================================== ======
C      ref word == hyp word                                 0
S      substitution                                         1
D      deletion (ref word, no hyp word)                     1
I      insertion (hyp word, no ref word)                    1
SPLIT  1 ref word <-> 2..``max_span`` hyp words             1
MERGE  2..``max_span`` ref words <-> 1 hyp word             1
====== ==================================================== ======

A SPLIT/MERGE move is allowed only when the two sides match after
concatenation (see :func:`concat_match`): the strings without spaces are
equal, or their G2P phone strings are equal, or (fuzzy) the feature-weighted
phone distance divided by the longer length is at most ``split_tau``.
A substitution costs ``1 + S_TIEBREAK * d`` where ``d`` is the normalised
phone distance of the two words, so equal-error alignments prefer
phonetically close pairs. Remaining ties are broken in the order C,
SPLIT/MERGE, S, D, I.

Phone level
-----------
Weighted Levenshtein over phone symbols. Insertion and deletion cost 1.
Substitution cost is :func:`sub_cost`, a feature distance in [0, 1]
(``ʈ↔t̪`` = 0.25, ``tʃ↔s`` = 0.55, ``ʈ↔m`` = 1.0). For SPLIT the ref phones
are aligned to the concatenated hyp phones; for MERGE the concatenated ref
phones are aligned to the hyp phones and the pairs are given back to each
ref token by ref-phone position.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from salproj import hindi_phones as hp
from salproj.g2p import phones_of

__all__ = [
    "INDEL_COST",
    "Alignment",
    "PhonePair",
    "TokenAlignment",
    "align",
    "align_phones",
    "concat_match",
    "phone_distance",
    "sub_cost",
]

INDEL_COST = 1.0
# Word-level substitutions cost 1 + S_TIEBREAK * (normalised phone distance),
# so that among alignments with the same number of errors the one that pairs
# phonetically closer words wins. Small enough never to change the error count
# for utterances shorter than 1/S_TIEBREAK words.
S_TIEBREAK = 1e-4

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


def align_phones(ref: Sequence[str], hyp: Sequence[str]) -> list[PhonePair]:
    """Minimum-cost phone alignment (ties: substitution, deletion, insertion)."""
    n, m = len(ref), len(hyp)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i * INDEL_COST
    for j in range(1, m + 1):
        d[0][j] = j * INDEL_COST
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j - 1] + sub_cost(ref[i - 1], hyp[j - 1]),
                d[i - 1][j] + INDEL_COST,
                d[i][j - 1] + INDEL_COST,
            )
    pairs: list[PhonePair] = []
    i, j = n, m
    eps = 1e-9
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            c = sub_cost(ref[i - 1], hyp[j - 1])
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


def phone_distance(ref: Sequence[str], hyp: Sequence[str]) -> float:
    """Total cost of :func:`align_phones`."""
    return sum(p.cost for p in align_phones(ref, hyp))


@dataclass
class TokenAlignment:
    """Alignment record for one reference token (or one inserted hyp word).

    ``op`` is one of C, S, D, I, SPLIT, MERGE. ``hyp_indices`` lists the hyp
    words aligned to this token; for MERGE, ``group_ref_indices`` lists all
    ref tokens that share the hyp word. ``phone_pairs`` holds the pairs that
    belong to this token.
    """

    ref_index: int | None
    ref_word: str | None
    hyp_indices: tuple[int, ...]
    hyp_words: tuple[str, ...]
    op: str
    phone_pairs: list[PhonePair] = field(default_factory=list)
    group_ref_indices: tuple[int, ...] = ()
    concat_match: str | None = None  # "string" | "phones" | "fuzzy" for SPLIT/MERGE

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


def concat_match(
    left: Sequence[str],
    right: Sequence[str],
    phones: PhoneFn = phones_of,
    split_tau: float = 0.25,
) -> str | None:
    """Does the concatenation of ``left`` words match that of ``right`` words?

    Returns ``"string"``, ``"phones"``, ``"fuzzy"`` or ``None``.
    """
    if "".join(left) == "".join(right):
        return "string"
    pl = [p for w in left for p in phones(w)]
    pr = [p for w in right for p in phones(w)]
    if pl == pr:
        return "phones"
    if split_tau > 0 and pl and pr and phone_distance(pl, pr) / max(len(pl), len(pr)) <= split_tau:
        return "fuzzy"
    return None


def align(
    ref: Sequence[str] | str,
    hyp: Sequence[str] | str,
    phones: PhoneFn = phones_of,
    max_span: int = 4,
    split_tau: float = 0.25,
    word_equal: Callable[[str, str], bool] | None = None,
) -> Alignment:
    """Align hypothesis words to reference words; then phones within each pair.

    ``ref``/``hyp`` are word lists or whitespace-separated strings that are
    already normalised. ``word_equal`` decides a C match (default: string
    equality). ``split_tau=0`` disables fuzzy SPLIT/MERGE.
    """
    R = ref.split() if isinstance(ref, str) else list(ref)
    H = hyp.split() if isinstance(hyp, str) else list(hyp)
    eq = word_equal or (lambda a, b: a == b)
    n, m = len(R), len(H)
    INF = float("inf")
    # cost, tie-rank (lower is preferred), back-pointer
    rank = {"C": 0, "SPLIT": 1, "MERGE": 1, "S": 2, "D": 3, "I": 4}
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    bp: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0.0
    cm_cache: dict[tuple[int, int, int, int], str | None] = {}

    def cm(i0: int, i1: int, j0: int, j1: int) -> str | None:
        key = (i0, i1, j0, j1)
        if key not in cm_cache:
            cm_cache[key] = concat_match(R[i0:i1], H[j0:j1], phones, split_tau)
        return cm_cache[key]

    sd_cache: dict[tuple[int, int], float] = {}

    def sub_dist(i: int, j: int) -> float:
        """Normalised phone distance of a substituted word pair, in [0, 1]."""
        if (i, j) not in sd_cache:
            pr, ph = list(phones(R[i])), list(phones(H[j]))
            L = max(len(pr), len(ph), 1)
            sd_cache[(i, j)] = min(1.0, phone_distance(pr, ph) / L)
        return sd_cache[(i, j)]

    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            cands: list[tuple[float, int, tuple]] = []
            if i > 0 and j > 0:
                op = "C" if eq(R[i - 1], H[j - 1]) else "S"
                c = 0.0 if op == "C" else 1.0 + S_TIEBREAK * sub_dist(i - 1, j - 1)
                cands.append((d[i - 1][j - 1] + c, rank[op], (op, i - 1, j - 1, None)))
            if i > 0:
                cands.append((d[i - 1][j] + 1, rank["D"], ("D", i - 1, j, None)))
            if j > 0:
                cands.append((d[i][j - 1] + 1, rank["I"], ("I", i, j - 1, None)))
            if i > 0:
                for k in range(2, max_span + 1):
                    if j - k < 0:
                        break
                    how = cm(i - 1, i, j - k, j)
                    if how:
                        cands.append(
                            (d[i - 1][j - k] + 1, rank["SPLIT"], ("SPLIT", i - 1, j - k, how))
                        )
            if j > 0:
                for k in range(2, max_span + 1):
                    if i - k < 0:
                        break
                    how = cm(i - k, i, j - 1, j)
                    if how:
                        cands.append(
                            (d[i - k][j - 1] + 1, rank["MERGE"], ("MERGE", i - k, j - 1, how))
                        )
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

    ops: list[TokenAlignment] = []
    for op, i0, i1, j0, j1, how in steps:
        rws, hws = R[i0:i1], H[j0:j1]
        hidx = tuple(range(j0, j1))
        if op == "I":
            pairs = [PhonePair(None, p, INDEL_COST) for p in phones(hws[0])]
            ops.append(TokenAlignment(None, None, hidx, tuple(hws), "I", pairs))
        elif op == "D":
            pairs = [PhonePair(p, None, INDEL_COST) for p in phones(rws[0])]
            ops.append(TokenAlignment(i0, rws[0], (), (), "D", pairs))
        elif op in ("C", "S", "SPLIT"):
            hp_ = [p for w in hws for p in phones(w)]
            pairs = align_phones(list(phones(rws[0])), hp_)
            ops.append(TokenAlignment(i0, rws[0], hidx, tuple(hws), op, pairs, concat_match=how))
        else:  # MERGE
            per_ref = [list(phones(w)) for w in rws]
            pairs = align_phones([p for ph in per_ref for p in ph], list(phones(hws[0])))
            buckets = _distribute(pairs, [len(ph) for ph in per_ref])
            group = tuple(range(i0, i1))
            for k, w in enumerate(rws):
                ops.append(
                    TokenAlignment(
                        i0 + k, w, hidx, tuple(hws), "MERGE", buckets[k], group, concat_match=how
                    )
                )
    return Alignment(R, H, ops)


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
