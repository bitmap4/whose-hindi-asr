"""Phone-level outcomes for the pre-registered P1/O1/D1 models.

Pre-registration §5.1: inside an erroneous token, the reference phones
(surface G2P) and the hypothesis phones are aligned with unit cost. A
reference phone is

* ``y = 1`` if every co-optimal unit-cost alignment substitutes or deletes it,
* ``y = 0`` if every one matches it to an identical phone,
* ``y = None`` (ambiguous) otherwise; the prereg drops and counts such rows.

``outcomes`` gives *to what* the phone was changed: the set of hypothesis
phones aligned to it over the co-optimal alignments (``None`` = deleted).

Hypothesis phones of a token: the surface phones of its hypothesis words,
concatenated in order (SPLIT: several words). For MERGE the reference phones
of the whole merged group are concatenated, aligned once to the hypothesis
word, and the statuses are given back to each reference token by position.

Outcome view (prereg §5.1, round-2 review R2-2)
-----------------------------------------------
Word-level e_t, WER and token eligibility use the exact alignment: SPLIT and
MERGE exist only for an exact string or phone match, so their ``err_phone``
is always 0 and they are never rows. A split with a changed phone
(मेघालय -> मेघा लाय) is an S token plus insertions, marked
``tok.fuzzy == ("split", hyp indices)`` by :func:`salproj.align.align`
(window found with the align defaults: feature cost, ``split_tau=0.25``).
For phone-level outcomes the ``view`` argument decides the hypothesis words
of such an S token:

``"no_single_vowel"`` (``VIEW_DEFAULT``)
    the S token's own hypothesis word plus every other word of its fuzzy
    window, except words whose surface phones are a single vowel (fillers
    such as अ, ए are never reattached);
``"exact"`` (robustness R14)
    only the S token's own hypothesis word;
``"fuzzy"`` (robustness R15)
    every word of the fuzzy window.

A fuzzy merge (S token with deleted neighbours) is not changed by the view:
the S token is a row with its own hypothesis word; the deleted neighbours are
D tokens and never rows.

This module only computes outcomes; L_s, eligibility of speakers and the
models are W4's. ``p1_eligible`` mirrors the token conditions of prereg §5.2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from salproj import hindi_phones as hp
from salproj.align import (
    Alignment,
    PhoneStatus,
    TokenAlignment,
    coopt_final_epenthesis,
    coopt_final_vowel_insertion,
    coopt_phone_status,
)
from salproj.g2p import G2PResult, g2p_word, safe_g2p
from salproj.phonology import manner_classes, phone_roles, positions

__all__ = [
    "VIEWS",
    "VIEW_DEFAULT",
    "PhoneRow",
    "hyp_words_for_outcome",
    "p1_eligible",
    "phone_rows",
    "schwa_final_outcome",
    "token_phone_status",
]

G2PFn = Callable[[str], G2PResult]
P1_OPS = ("S",)  # exact SPLIT/MERGE have err_phone = 0 by construction
VIEWS = ("no_single_vowel", "exact", "fuzzy")
VIEW_DEFAULT = "no_single_vowel"


@dataclass(frozen=True)
class PhoneRow:
    """One reference phone of one token, with its role for one contrast."""

    ref_index: int
    ref_word: str
    op: str
    contrast: str
    phone_index: int  # index within the reference word's surface phones
    phone: str
    role: str  # "T" or "C"
    pos: str  # initial / medial / final
    mclass: str | None
    y: int | None  # 1 changed, 0 kept, None ambiguous
    outcomes: frozenset  # hyp phones over co-optimal alignments; None = deleted
    hyp: str | None  # the substituting phone when y == 1 and unambiguous

    @property
    def ambiguous(self) -> bool:
        return self.y is None


def p1_eligible(tok: TokenAlignment) -> bool:
    """Token conditions of prereg §5.2 (speaker and L1 conditions are W4's):
    ``err_phone == 1``, op = S, no malformed or Latin (``hyp_latin``) hyp word.

    Eligibility always uses the exact alignment; reattached fuzzy-window words
    do not change it."""
    return (
        tok.ref_index is not None
        and tok.err_phone == 1
        and tok.op in P1_OPS
        and not tok.hyp_malformed
        and not tok.hyp_latin
    )


def _phones(words, g2p: G2PFn) -> list[str]:
    return [p for w in words for p in g2p(w).phones]


def _single_vowel(word: str, g2p: G2PFn) -> bool:
    ph = g2p(word).phones
    return len(ph) == 1 and hp.is_vowel(ph[0])


def hyp_words_for_outcome(
    al: Alignment, tok: TokenAlignment, view: str = VIEW_DEFAULT, g2p: G2PFn = safe_g2p
) -> list[str]:
    """Hypothesis words of a token under an outcome view (see module doc)."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if view == "exact" or not (tok.op == "S" and tok.fuzzy and tok.fuzzy[0] == "split"):
        return list(tok.hyp_words)
    own = tok.hyp_indices[0]
    return [
        al.hyp_words[j]
        for j in tok.fuzzy[1]
        if j == own or view == "fuzzy" or not _single_vowel(al.hyp_words[j], g2p)
    ]


def token_phone_status(
    al: Alignment, tok: TokenAlignment, g2p: G2PFn = safe_g2p, view: str = VIEW_DEFAULT
) -> list[PhoneStatus]:
    """Unit-cost co-optimal status of each surface phone of a reference token.

    C: every phone y = 0. D: every phone y = 1, deleted. S/SPLIT: the token's
    phones against the concatenated hypothesis phones. MERGE: the group's
    concatenated phones against the hypothesis word, sliced back to this token.
    """
    if tok.ref_index is None:
        raise ValueError("insertions have no reference phones")
    ref = list(g2p(tok.ref_word).phones)
    if tok.op == "C":
        return [PhoneStatus(i, p, 0, frozenset({p})) for i, p in enumerate(ref)]
    if tok.op == "D":
        return [PhoneStatus(i, p, 1, frozenset({None})) for i, p in enumerate(ref)]
    hyp = _phones(hyp_words_for_outcome(al, tok, view, g2p), g2p)
    if tok.op in ("S", "SPLIT"):
        return coopt_phone_status(ref, hyp)
    group = [al.ref_words[k] for k in tok.group_ref_indices]
    offset = sum(len(g2p(w).phones) for w in group[: tok.group_ref_indices.index(tok.ref_index)])
    statuses = coopt_phone_status(_phones(group, g2p), hyp)[offset : offset + len(ref)]
    return [PhoneStatus(i, s.ref, s.y, s.outcomes) for i, s in enumerate(statuses)]


def phone_rows(
    al: Alignment,
    contrast_id: str,
    g2p: G2PFn = safe_g2p,
    only_p1: bool = True,
    view: str = VIEW_DEFAULT,
) -> list[PhoneRow]:
    """T and C rows (``phonology.phone_roles``) of every reference token.

    With ``only_p1`` (default), only tokens that pass :func:`p1_eligible`.
    Ambiguous rows are returned with ``y = None``; the caller drops and counts
    them.
    """
    rows: list[PhoneRow] = []
    for tok in al.tokens:
        if only_p1 and not p1_eligible(tok):
            continue
        ref = list(g2p(tok.ref_word).phones)
        if not ref:
            continue
        roles = phone_roles(ref, contrast_id, tok.ref_word)
        if not any(roles):
            continue
        statuses = token_phone_status(al, tok, g2p, view)
        pos = positions(len(ref))
        mcl = manner_classes(ref)
        for i, (role, st) in enumerate(zip(roles, statuses, strict=True)):
            if role is None:
                continue
            rows.append(
                PhoneRow(
                    tok.ref_index, tok.ref_word, tok.op, contrast_id, i, hp.canon(ref[i]),
                    role, pos[i], mcl[i], st.y, st.outcomes, st.hyp,
                )
            )  # fmt: skip
    return rows


def schwa_final_outcome(
    al: Alignment, tok: TokenAlignment, g2p: G2PFn = safe_g2p, view: str = VIEW_DEFAULT
) -> int | None:
    """SCHWA_FINAL outcome y of prereg §5.2.1 (round-2 text) for an S token.

    Hypothesis phones come from the outcome view. y = 1 iff (a) they equal the
    reference's ``underlying=True`` form, or (b) ``coopt_final_epenthesis`` = 1
    (exactly one phone, a vowel, inserted after the last reference phone in
    every co-optimal unit-cost alignment). y = 0 iff no co-optimal alignment
    inserts a vowel after the last reference phone. Otherwise ``None``
    (dropped and counted).
    """
    if tok.op != "S":
        raise ValueError(f"SCHWA_FINAL rows are S tokens, got {tok.op}")
    hyp = _phones(hyp_words_for_outcome(al, tok, view, g2p), g2p)
    underlying = list(g2p_word(tok.ref_word, strict=False, underlying=True).phones)
    if hyp == underlying:
        return 1
    ref = list(g2p(tok.ref_word).phones)
    if coopt_final_epenthesis(ref, hyp) == 1:
        return 1
    if coopt_final_vowel_insertion(ref, hyp) == 0:
        return 0
    return None
