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

SPLIT and MERGE are exact-only in :func:`salproj.align.align`, so their
``err_phone`` is always 0 and they never pass :func:`p1_eligible`. A split
with a changed phone (मेघालय -> मेघा लाय) is an S token plus insertions with
``tok.fuzzy == ("split", hyp indices)``. ``fuzzy_split=True`` (off by default,
i.e. the prereg text) uses all those hypothesis words as the token's
hypothesis, so an epenthetic vowel in the inserted word is seen.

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
    coopt_final_vowel_insertion,
    coopt_phone_status,
)
from salproj.g2p import G2PResult, g2p_word, safe_g2p
from salproj.phonology import manner_classes, phone_roles, positions

__all__ = [
    "PhoneRow",
    "p1_eligible",
    "phone_rows",
    "schwa_final_outcome",
    "token_phone_status",
]

G2PFn = Callable[[str], G2PResult]
P1_OPS = ("S", "SPLIT", "MERGE")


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
    ``err_phone == 1``, op in S/SPLIT/MERGE, no malformed or Latin hyp word."""
    return (
        tok.ref_index is not None
        and tok.err_phone == 1
        and tok.op in P1_OPS
        and not tok.hyp_malformed
        and not tok.hyp_latin
    )


def _phones(words, g2p: G2PFn) -> list[str]:
    return [p for w in words for p in g2p(w).phones]


def _hyp_words(al: Alignment, tok: TokenAlignment, fuzzy_split: bool) -> list[str]:
    if fuzzy_split and tok.op == "S" and tok.fuzzy and tok.fuzzy[0] == "split":
        return [al.hyp_words[j] for j in tok.fuzzy[1]]
    return list(tok.hyp_words)


def token_phone_status(
    al: Alignment, tok: TokenAlignment, g2p: G2PFn = safe_g2p, fuzzy_split: bool = False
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
    hyp = _phones(_hyp_words(al, tok, fuzzy_split), g2p)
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
    fuzzy_split: bool = False,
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
        statuses = token_phone_status(al, tok, g2p, fuzzy_split)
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
    al: Alignment, tok: TokenAlignment, g2p: G2PFn = safe_g2p, fuzzy_split: bool = False
) -> int | None:
    """SCHWA_FINAL outcome y of prereg §5.2.1 for an S or SPLIT token.

    1 iff the token is a SPLIT, or the hypothesis phones equal the reference's
    ``underlying=True`` form, or every co-optimal unit-cost alignment inserts a
    vowel after the last reference phone. 0 iff none of these holds and no
    co-optimal alignment inserts such a vowel. ``None`` if only some
    co-optimal alignments insert it (ambiguous).
    """
    if tok.op not in ("S", "SPLIT"):
        raise ValueError(f"SCHWA_FINAL rows are S or SPLIT tokens, got {tok.op}")
    if tok.op == "SPLIT":
        return 1
    hyp = _phones(_hyp_words(al, tok, fuzzy_split), g2p)
    underlying = list(g2p_word(tok.ref_word, strict=False, underlying=True).phones)
    if hyp == underlying:
        return 1
    return coopt_final_vowel_insertion(list(g2p(tok.ref_word).phones), hyp)
