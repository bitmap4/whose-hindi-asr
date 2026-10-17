"""Linguistic-level tagging of ASR word errors.

Each erroneous reference token gets a set of applicable ``tags`` and one
``primary`` tag chosen by ``PRECEDENCE``. Inserted hyp words are tagged too.

Tags (definitions)
------------------
segmentation
    The token is part of a SPLIT (1 ref -> n hyp) or MERGE (n ref -> 1 hyp)
    found by :func:`salproj.align.align`.
orthographic
    Substitution whose two words are equal after
    :func:`salproj.normalize.normalize_orthographic` (with the configured
    nukta mode), or whose G2P phone strings are identical.
morphosyntactic
    (a) Substitution where ref and hyp share a stem and differ only in
    inflectional suffixes from ``INFLECTION_SUFFIXES`` (agreement ा/ी/े,
    ता/ती/ते, ना/नी/ने, plural ें/ों, future गा/गी/गे, ...), or only in a
    final anusvara (है/हैं); or same lemma if a lemmatiser is given.
    (b) Deletion of ref ``ने`` or insertion of hyp ``ने`` (ergative marker).
phonological
    Substitution with 1..``min(k, max(1, n_ref // 2))`` non-identical phone
    pairs in the phone alignment (``n_ref`` = number of reference phones, so
    at most half of a word may change), each of which is *feature-small*: a
    substitution with
    :func:`salproj.align.sub_cost` <= ``delta``, or the insertion/deletion
    of a short vowel in ``indel_ok`` (default ə ɪ ʊ). Defaults ``k=2``,
    ``delta=0.6``. With the weights in ``align``, ``delta=0.6`` admits one
    change of place within coronals/dorsals, voicing, aspiration, breathy
    voice, stop/affricate/fricative manner, vowel length, height, backness
    or nasality (and pairs of these up to 0.6, e.g. tʃ->s = 0.55), but not
    e.g. ʈ->m (1.0) or p->m (0.7). Also added for fuzzy SPLIT/MERGE.
named_entity
    The reference word is in the supplied NE list (``ne_source="list"``),
    or, if no list matches and ``ne_heuristic`` is on, matches the built-in
    gazetteer or a place/person-name ending (``ne_source="heuristic"``).
    The heuristic is crude; supply a real list for analysis.
lexical
    Any other substitution (different word). If a frequency table is
    supplied, ``details["delta_logfreq"]`` = log(f_hyp+1) - log(f_ref+1).
deletion / insertion
    Ref word with no hyp word / hyp word with no ref word, when no other
    tag applies.

Precedence (primary tag): segmentation > orthographic > morphosyntactic >
phonological > named_entity > lexical > deletion/insertion.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

from salproj.align import Alignment, TokenAlignment, align, sub_cost
from salproj.g2p import phones_of
from salproj.normalize import normalize_minimal, normalize_orthographic

__all__ = [
    "INFLECTION_SUFFIXES",
    "PRECEDENCE",
    "TAGS",
    "TaggerConfig",
    "TokenTag",
    "is_morphosyntactic",
    "is_orthographic",
    "is_phonological",
    "ne_source",
    "tag_alignment",
    "tag_pair",
]

TAGS = (
    "segmentation",
    "orthographic",
    "morphosyntactic",
    "phonological",
    "named_entity",
    "lexical",
    "deletion",
    "insertion",
)
PRECEDENCE = TAGS


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


ERGATIVE = "ने"

# Inflectional endings (after orthographic normalisation; ँ -> ं).
INFLECTION_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            _nfc(s)
            for s in [
                # adjective / noun / genitive / perfective agreement
                "ा", "ी", "े", "ीं", "ें", "ों", "ियां", "ियों", "एं", "ओं",
                "या", "यी", "ये", "ई", "ए", "ईं",
                # imperfective participle
                "ता", "ती", "ते", "तीं",
                # infinitive / oblique infinitive
                "ना", "नी", "ने",
                # future
                "ेगा", "ेगी", "ेंगे", "ेंगी", "ूंगा", "ूंगी", "ोगे", "ोगी",
                "एगा", "एगी", "एंगे", "एंगी",
                # imperative / subjunctive
                "ो", "ें", "िए", "िये", "ूं",
            ]
        },
        key=len,
        reverse=True,
    )
)  # fmt: skip

_NE_GAZETTEER = frozenset(
    _nfc(w)
    for w in [
        "भारत",
        "दिल्ली",
        "मुंबई",
        "कोलकाता",
        "चेन्नई",
        "बेंगलुरु",
        "हैदराबाद",
        "पटना",
        "लखनऊ",
        "जयपुर",
        "भोपाल",
        "गुवाहाटी",
        "शिलांग",
        "असम",
        "मेघालय",
        "बिहार",
        "गुजरात",
        "राजस्थान",
        "केरल",
        "कर्नाटक",
        "तमिलनाडु",
        "तेलंगाना",
        "आंध्र",
        "ओडिशा",
        "बंगाल",
        "पंजाब",
        "हरियाणा",
        "उत्तराखंड",
        "हिमाचल",
        "झारखंड",
        "छत्तीसगढ़",
        "मणिपुर",
        "मिज़ोरम",
        "नागालैंड",
        "त्रिपुरा",
        "सिक्किम",
        "गोवा",
        "महाराष्ट्र",
        "कश्मीर",
        "लद्दाख",
        "अरुणाचल",
        "हिमालय",
        "गंगा",
        "यमुना",
        "ब्रह्मपुत्र",
    ]
)
_NE_ENDINGS = tuple(
    _nfc(s) for s in ("पुर", "नगर", "गढ़", "आबाद", "गंज", "स्तान", "प्रदेश", "सिंह", "कुमार")
)


@dataclass
class TaggerConfig:
    nukta: str = "keep"
    k: int = 2
    delta: float = 0.6
    indel_ok: frozenset[str] = frozenset({"ə", "ɪ", "ʊ"})
    ne_list: frozenset[str] | None = None
    ne_heuristic: bool = True
    lemmatizer: Callable[[str], str] | None = None
    freq: Mapping[str, float] | None = None
    phones: Callable[[str], tuple[str, ...]] = phones_of

    def __post_init__(self) -> None:
        if self.ne_list is not None:
            self.ne_list = frozenset(self.ne_list)


@dataclass
class TokenTag:
    ref_index: int | None
    ref_word: str | None
    hyp_words: tuple[str, ...]
    op: str
    primary: str | None  # None for correct tokens
    tags: frozenset[str] = frozenset()
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------
@lru_cache(maxsize=200_000)
def _orth(word: str, nukta: str) -> str:
    return normalize_orthographic(word, nukta=nukta).text


@lru_cache(maxsize=64)
def _orth_set(words: frozenset[str], nukta: str) -> frozenset[str]:
    return frozenset(_orth(w, nukta) for w in words)


def is_orthographic(ref: str, hyp: str, cfg: TaggerConfig | None = None) -> bool:
    cfg = cfg or TaggerConfig()
    if _orth(ref, cfg.nukta) == _orth(hyp, cfg.nukta):
        return True
    return tuple(cfg.phones(ref)) == tuple(cfg.phones(hyp))


def _splits(word: str) -> list[tuple[str, str]]:
    out = [(word, "")]
    for s in INFLECTION_SUFFIXES:
        if word.endswith(s) and len(word) > len(s):
            out.append((word[: -len(s)], s))
    return out


def is_morphosyntactic(ref: str, hyp: str, cfg: TaggerConfig | None = None) -> bool:
    cfg = cfg or TaggerConfig()
    r, h = _orth(ref, cfg.nukta), _orth(hyp, cfg.nukta)
    if r == h:
        return False
    if cfg.lemmatizer is not None and cfg.lemmatizer(r) == cfg.lemmatizer(h):
        return True
    if r + "ं" == h or h + "ं" == r:
        return True
    for rs, rsuf in _splits(r):
        for hs, hsuf in _splits(h):
            has_consonant = any("\u0915" <= ch <= "\u0939" for ch in rs)
            if rs == hs and rsuf != hsuf and (rsuf or hsuf) and has_consonant:
                return True
    return False


def _phon_edits(pairs, cfg: TaggerConfig) -> tuple[int, bool]:
    """(number of non-identity pairs, all of them feature-small)."""
    n, small = 0, True
    for p in pairs:
        if p.op == "C":
            continue
        n += 1
        if p.op == "S":
            small &= sub_cost(p.ref, p.hyp) <= cfg.delta
        elif p.op == "D":
            small &= p.ref in cfg.indel_ok
        else:
            small &= p.hyp in cfg.indel_ok
    return n, small


def _phon_ok(pairs, cfg: TaggerConfig) -> tuple[int, bool]:
    n, small = _phon_edits(pairs, cfg)
    n_ref = sum(1 for p in pairs if p.ref is not None)
    return n, small and 1 <= n <= min(cfg.k, max(1, n_ref // 2))


def is_phonological(tok: TokenAlignment, cfg: TaggerConfig | None = None) -> bool:
    cfg = cfg or TaggerConfig()
    return _phon_ok(tok.phone_pairs, cfg)[1]


def ne_source(word: str, cfg: TaggerConfig | None = None) -> str | None:
    """``"list"``, ``"heuristic"`` or ``None``."""
    cfg = cfg or TaggerConfig()
    w = _orth(word, cfg.nukta)
    if cfg.ne_list is not None and w in _orth_set(cfg.ne_list, cfg.nukta):
        return "list"
    if cfg.ne_heuristic:
        if w in _orth_set(_NE_GAZETTEER, cfg.nukta):
            return "heuristic"
        if any(w.endswith(e) and len(w) > len(e) + 1 for e in _NE_ENDINGS):
            return "heuristic"
    return None


# ---------------------------------------------------------------------------
# Tagging
# ---------------------------------------------------------------------------
def _primary(tags: set[str]) -> str:
    for t in PRECEDENCE:
        if t in tags:
            return t
    raise AssertionError("no tag")


def _tag_token(tok: TokenAlignment, cfg: TaggerConfig) -> TokenTag:
    tags: set[str] = set()
    details: dict = {}
    if tok.op == "C":
        return TokenTag(tok.ref_index, tok.ref_word, tok.hyp_words, tok.op, None)
    if tok.op == "I":
        hw = tok.hyp_words[0]
        tags.add("morphosyntactic" if _orth(hw, cfg.nukta) == ERGATIVE else "insertion")
        return TokenTag(None, None, tok.hyp_words, "I", _primary(tags), frozenset(tags))
    ne = ne_source(tok.ref_word, cfg)
    if ne:
        tags.add("named_entity")
        details["ne_source"] = ne
    if tok.op == "D":
        if _orth(tok.ref_word, cfg.nukta) == ERGATIVE:
            tags.add("morphosyntactic")
        tags.add("deletion")
    elif tok.op in ("SPLIT", "MERGE"):
        tags.add("segmentation")
        details["concat_match"] = tok.concat_match
        if tok.concat_match == "fuzzy" and is_phonological(tok, cfg):
            tags.add("phonological")
    else:  # S
        ref, hyp = tok.ref_word, tok.hyp_words[0]
        if is_orthographic(ref, hyp, cfg):
            tags.add("orthographic")
        if is_morphosyntactic(ref, hyp, cfg):
            tags.add("morphosyntactic")
        n_edits, ok = _phon_ok(tok.phone_pairs, cfg)
        details["phone_edits"] = n_edits
        if ok:
            tags.add("phonological")
        tags.add("lexical")
        if cfg.freq is not None:
            fr, fh = cfg.freq.get(ref, 0.0), cfg.freq.get(hyp, 0.0)
            details["delta_logfreq"] = math.log(fh + 1) - math.log(fr + 1)
    return TokenTag(
        tok.ref_index, tok.ref_word, tok.hyp_words, tok.op, _primary(tags), frozenset(tags), details
    )


def tag_alignment(al: Alignment, cfg: TaggerConfig | None = None) -> list[TokenTag]:
    """Tag every entry of ``al.ops`` (ref tokens and insertions, in order)."""
    cfg = cfg or TaggerConfig()
    return [_tag_token(t, cfg) for t in al.ops]


def tag_pair(
    ref_text: str, hyp_text: str, cfg: TaggerConfig | None = None, **align_kw
) -> tuple[Alignment, list[TokenTag]]:
    """Minimal-normalise both texts, align them and tag the result.

    Word equality for the C/S decision is string equality after *minimal*
    normalisation, so orthographic variants surface as S tokens tagged
    ``orthographic``.
    """
    cfg = cfg or TaggerConfig()
    ref = normalize_minimal(ref_text).text
    hyp = normalize_minimal(hyp_text).text
    al = align(ref, hyp, phones=cfg.phones, **align_kw)
    return al, tag_alignment(al, cfg)
