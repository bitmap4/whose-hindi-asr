"""Linguistic-level tagging of ASR word errors.

Each erroneous reference token gets a set of applicable ``tags`` and one
``primary`` tag chosen by ``PRECEDENCE``. Inserted hyp words are tagged too.

Tags (definitions)
------------------
segmentation
    The token is part of an exact SPLIT (1 ref -> n hyp) or MERGE (n ref ->
    1 hyp) found by :func:`salproj.align.align`. Fuzzy near-splits are not
    ops; they appear as ``details["fuzzy"]`` on S tokens.
orthographic
    Substitution whose two words are equal after
    :func:`salproj.normalize.normalize_orthographic` (configured nukta mode).
homophone
    Substitution whose words differ after orthographic normalisation but
    have identical G2P phones (गुरु/गुरू: a spelling variant without an ORTH
    rule; जाति/जाती: different words that sound the same).
morphosyntactic
    (a) Substitution where ref and hyp are the same stem with two *different*
    endings from one alternation class in ``ALTERNATIONS`` (closed list:
    ा/ी/े agreement, perfective या/ई/ए, verbal ता/ती/ते, ना/नी/ने, future
    गा/गी/गे, noun plural ∅/ें/ों, ा/े/ों, ी/ियां/ियों, ∅/एं/ओं), or the same
    lemma if a lemmatiser is given. The stem must not be a single consonant
    letter unless the pair is in ``SHORT_PARADIGMS`` (का/की/के, था/थी/थे).
    Closed-class words in ``CLOSED_CLASS`` never match. A difference only in
    nasalisation (है/हैं, में/मे) or an added final vowel (बस/बसो) is NOT
    morphosyntactic; it is left to the phonological test.
    (b) Deletion of ref ``ने`` or insertion of hyp ``ने`` (ergative marker).
phonological
    Substitution whose phone alignment has n >= 1 non-identical pairs, each
    *feature-small* (a substitution with ``sub_cost <= delta``, or the
    insertion/deletion of a short vowel ə ɪ ʊ), and at most
    ``max(1, floor(rate * n_ref))`` of them are not predicted transfer pairs
    (``PREDICTED_PAIRS``; n_ref = number of surface reference phones). Predicted pairs never
    count against the cap, so the test does not depend on word length for
    predicted errors. The test is run on the surface phones and on the
    underlying phones (no schwa deletion, no final lengthening, see
    ``g2p_word(underlying=True)``); it passes if either passes, so a final
    vowel added by the speaker (बस -> बसु: ə -> ʊ) is one predicted change.
    Defaults: ``delta = 0.75`` (every predicted pair costs <= 0.70, none sits
    at the threshold), ``rate = 0.5``.
named_entity
    The reference word is in the supplied NE list (``ne_source="list"``),
    or, if no list matches and ``ne_heuristic`` is on, matches the built-in
    gazetteer or a place/person-name ending (``ne_source="heuristic"``).
lexical
    Any other substitution. With a frequency table,
    ``details["delta_logfreq"]`` = log(f_hyp+1) - log(f_ref+1).
deletion / insertion
    Ref word with no hyp word / hyp word with no ref word, when no other
    tag applies.

Precedence (primary tag): segmentation > orthographic > homophone >
morphosyntactic > phonological > named_entity > lexical > deletion/insertion.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

from salproj import hindi_phones as hp
from salproj.align import Alignment, PhonePair, TokenAlignment, align, align_phones, sub_cost
from salproj.g2p import G2PResult, g2p_word, safe_g2p
from salproj.normalize import normalize_minimal, normalize_orthographic

__all__ = [
    "ALTERNATIONS",
    "CLOSED_CLASS",
    "PRECEDENCE",
    "PREDICTED_PAIRS",
    "PREDICTED_SUBSTITUTIONS",
    "SHORT_PARADIGMS",
    "TAGS",
    "TaggerConfig",
    "TokenTag",
    "is_morphosyntactic",
    "is_orthographic",
    "is_phonological",
    "ne_source",
    "phonological_edits",
    "tag_alignment",
    "tag_pair",
]

TAGS = (
    "segmentation",
    "orthographic",
    "homophone",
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

# ---------------------------------------------------------------------------
# Morphosyntax: closed lists (after orthographic normalisation: ँ -> ं)
# ---------------------------------------------------------------------------
_FUT = ["ेगा", "ेगी", "ेंगे", "ेंगी", "ूंगा", "ूंगी", "ोगे", "ोगी",
        "एगा", "एगी", "एंगे", "एंगी", "ऊंगा", "ऊंगी", "ओगे", "ओगी"]  # fmt: skip
ALTERNATIONS: tuple[frozenset[str], ...] = tuple(
    frozenset(_nfc(x) for x in cls)
    for cls in [
        ["ा", "ी", "े", "ीं"],  # adjective / genitive / perfective agreement
        ["या", "ई", "ए", "ईं"],  # perfective after a vowel-final stem
        ["ता", "ती", "ते", "तीं", "ना", "नी", "ने", *_FUT, "ा", "ी", "े"],  # verb forms
        ["", "ें", "ों"],  # consonant-final nouns: बात/बातें/बातों
        ["ा", "े", "ों"],  # लड़का/लड़के/लड़कों
        ["ी", "ियां", "ियों"],  # लड़की/लड़कियां/लड़कियों
        ["", "एं", "ओं"],  # माला/मालाएं/मालाओं
    ]
)
_SUFFIXES = tuple(sorted({x for cls in ALTERNATIONS for x in cls if x}, key=len, reverse=True))
SHORT_PARADIGMS: tuple[frozenset[str], ...] = tuple(
    frozenset(_nfc(x) for x in p) for p in [["का", "की", "के"], ["था", "थी", "थे", "थीं"]]
)
CLOSED_CLASS = frozenset(
    _nfc(w)
    for w in [
        "में",
        "नहीं",
        "मैं",
        "हूं",
        "हैं",
        "है",
        "कहां",
        "यहां",
        "वहां",
        "जहां",
        "क्यों",
        "हां",
        "को",
        "से",
        "तो",
        "जो",
        "ही",
        "भी",
        "ने",
        "पर",
        "ये",
        "वे",
        "वो",
        "यह",
        "वह",
        "या",
        "कि",
        "ना",
        "न",
        "सा",
        "सी",
    ]
)

# ---------------------------------------------------------------------------
# Predicted transfer substitutions (prereg/predictions.csv, column
# predicted_substitution). Each distinct text is mapped to the project phone
# pairs it predicts; a test checks that every text in the CSV is covered.
# Pairs are unordered. SCHWA texts map to (ə, V): the underlying final schwa
# realised as a full vowel.
# ---------------------------------------------------------------------------
_NASAL_PAIRS = [
    (hp.nasalize(v), v) for v in ["ə", "aː", "ɪ", "iː", "ʊ", "uː", "eː", "ɛː", "oː", "ɔː"]
]
_BREATHY = [("bʱ", "b"), ("d̪ʱ", "d̪"), ("ɖʱ", "ɖ"), ("dʒʱ", "dʒ"), ("ɡʱ", "ɡ")]
_BREATHY_DEVOICED = [("bʱ", "p"), ("d̪ʱ", "t̪"), ("ɖʱ", "ʈ"), ("dʒʱ", "tʃ"), ("ɡʱ", "k")]
_AFFRIC = [("tʃ", "s"), ("tʃʰ", "s"), ("dʒ", "z"), ("dʒʱ", "z")]
PREDICTED_SUBSTITUTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    _nfc(k): tuple((hp.canon(a), hp.canon(b)) for a, b in v)
    for k, v in {
        "none predicted": [],
        "f -> pʰ": [("f", "pʰ")],
        "f -> p": [("f", "p")],
        "z -> d̠ʒ": [("z", "dʒ")],
        "ɽ -> ɖ": [("ɽ", "ɖ"), ("ɽʱ", "ɖʱ"), ("ɽʱ", "ɽ")],
        "ɽ -> r / ɾ": [("ɽ", "r"), ("ɽʱ", "r")],
        "ʃ -> s": [("ʃ", "s"), ("ʂ", "s")],
        "s ~ ʃ merged (direction not fixed by inventories)": [("s", "ʃ"), ("s", "ʂ")],
        "Ṽ -> V (oral) or V + nasal consonant": _NASAL_PAIRS,
        "ɪ, iː -> i; ʊ, uː -> u": [("ɪ", "iː"), ("ʊ", "uː"), ("ɪ̃", "ĩː"), ("ʊ̃", "ũː")],
        "Cʱ -> plain voiced C (bʱ->b, d̪ʱ->d̪, ɖʱ->ɖ, dʒʱ->dʒ, ɡʱ->ɡ)": _BREATHY,
        "Cʱ -> C + tone; word-initial Cʱ devoiced (ɡ̤ -> k + low tone)": _BREATHY + _BREATHY_DEVOICED,
        "Cʰ -> C (pʰ->p, t̪ʰ->t̪, ʈʰ->ʈ, tʃʰ->tʃ, kʰ->k)": [
            ("pʰ", "p"), ("t̪ʰ", "t̪"), ("ʈʰ", "ʈ"), ("tʃʰ", "tʃ"), ("kʰ", "k"),
        ],
        "ʋ -> b": [("ʋ", "b")],
        "t̪, ʈ -> one L1 coronal stop series (alveolar t, d); aspirated and breathy forms alike": [
            ("t̪", "ʈ"), ("t̪ʰ", "ʈʰ"), ("d̪", "ɖ"), ("d̪ʱ", "ɖʱ"),
        ],
        "t̠ʃ -> s, d̠ʒ -> z": _AFFRIC,
        "t̠ʃ -> s, d̠ʒ -> d / dz": [*_AFFRIC, ("dʒ", "d̪"), ("dʒ", "ɖ")],
        "t̠ʃ -> ts, d̠ʒ -> dz": _AFFRIC,  # ts/dz are heard and written as स/च, ज़/ज
        "voiced -> voiceless word-initially (b->p, d̪->t̪, ɖ->ʈ, ɡ->k, dʒ->tʃ); "
        "voiceless -> voiced between vowels": [
            ("b", "p"), ("d̪", "t̪"), ("ɖ", "ʈ"), ("ɡ", "k"), ("dʒ", "tʃ"),
        ],
        "C# -> Cu (epenthetic final u)": [("ə", "ʊ"), ("ə", "uː")],
        "C# -> Cu (enunciative vowel) after obstruents": [("ə", "ʊ"), ("ə", "uː")],
        "C# -> Cɨ (enunciative vowel) after obstruents": [("ə", "ɪ"), ("ə", "iː")],
        "C# -> Cɔ (inherent vowel kept)": [("ə", "ɔ"), ("ə", "oː")],
        "C# -> C + short final vowel": [
            ("ə", "ʊ"), ("ə", "ɪ"), ("ə", "ɔ"), ("ə", "uː"), ("ə", "iː"), ("ə", "oː"),
        ],
    }.items()
}  # fmt: skip
PREDICTED_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(p) for pairs in PREDICTED_SUBSTITUTIONS.values() for p in pairs
)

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
    _nfc(s) for s in ("पुर", "नगर", "गढ़", "आबाद", "ाबाद", "गंज", "स्तान", "प्रदेश", "सिंह", "कुमार")
)


@dataclass
class TaggerConfig:
    nukta: str = "keep"
    digits: str = "words"
    delta: float = 0.75
    rate: float = 0.5
    indel_ok: frozenset[str] = frozenset({"ə", "ɪ", "ʊ"})
    predicted_pairs: frozenset[frozenset[str]] = PREDICTED_PAIRS
    ne_list: frozenset[str] | None = None
    ne_heuristic: bool = True
    lemmatizer: Callable[[str], str] | None = None
    freq: Mapping[str, float] | None = None
    g2p: Callable[[str], G2PResult] = safe_g2p
    cost: str = "feature"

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
    """Equal after orthographic normalisation."""
    cfg = cfg or TaggerConfig()
    return _orth(ref, cfg.nukta) == _orth(hyp, cfg.nukta)


def _is_homophone(ref: str, hyp: str, cfg: TaggerConfig) -> bool:
    a = cfg.g2p(_orth(ref, cfg.nukta) or ref).phones
    b = cfg.g2p(_orth(hyp, cfg.nukta) or hyp).phones
    return bool(a) and a == b


def _splits(word: str) -> list[tuple[str, str]]:
    out = [(word, "")]
    for s in _SUFFIXES:
        if word.endswith(s) and len(word) > len(s):
            out.append((word[: -len(s)], s))
    return out


def _single_consonant(stem: str) -> bool:
    return len(stem) == 1 and "क" <= stem <= "ह"


def is_morphosyntactic(ref: str, hyp: str, cfg: TaggerConfig | None = None) -> bool:
    """Same stem, two different endings of one closed alternation class."""
    cfg = cfg or TaggerConfig()
    r, h = _orth(ref, cfg.nukta), _orth(hyp, cfg.nukta)
    if r == h:
        return False
    if cfg.lemmatizer is not None and cfg.lemmatizer(r) == cfg.lemmatizer(h):
        return True
    if any(frozenset({r, h}) <= p for p in SHORT_PARADIGMS):
        return True
    if r in CLOSED_CLASS or h in CLOSED_CLASS:
        return False
    for rs, rsuf in _splits(r):
        for hs, hsuf in _splits(h):
            if rs != hs or rsuf == hsuf or _single_consonant(rs):
                continue
            if any(rsuf in cls and hsuf in cls for cls in ALTERNATIONS):
                return True
    return False


def _edits(pairs: list[PhonePair], cfg: TaggerConfig, n_ref: int) -> tuple[int, bool]:
    """(number of non-identity pairs, whether the phonological test passes)."""
    n = unpredicted = 0
    small = True
    for p in pairs:
        if p.op == "C":
            continue
        n += 1
        if p.op == "S":
            small &= sub_cost(p.ref, p.hyp) <= cfg.delta
            if frozenset({p.ref, p.hyp}) not in cfg.predicted_pairs:
                unpredicted += 1
        else:
            small &= (p.ref if p.op == "D" else p.hyp) in cfg.indel_ok
            unpredicted += 1
    cap = max(1, math.floor(cfg.rate * n_ref))
    return n, small and n >= 1 and unpredicted <= cap


def phonological_edits(
    ref_words: list[str], hyp_words: list[str], cfg: TaggerConfig | None = None
) -> tuple[int, bool]:
    """(edits, passes) of the phonological test, best of surface and underlying phones."""
    cfg = cfg or TaggerConfig()
    best: tuple[int, bool] | None = None
    n_ref = sum(len(_ph(w, cfg, False)) for w in ref_words)  # surface length sets the cap
    for underlying in (False, True):
        rp = [p for w in ref_words for p in _ph(w, cfg, underlying)]
        hp_ = [p for w in hyp_words for p in _ph(w, cfg, underlying)]
        n, ok = _edits(align_phones(rp, hp_, cfg.cost), cfg, n_ref)
        cand = (n, ok)
        if best is None or (ok, -n) > (best[1], -best[0]):
            best = cand
    return best


def _ph(word: str, cfg: TaggerConfig, underlying: bool) -> tuple[str, ...]:
    if underlying:
        return g2p_word(word, strict=False, underlying=True).phones
    return cfg.g2p(word).phones


def is_phonological(tok: TokenAlignment, cfg: TaggerConfig | None = None) -> bool:
    cfg = cfg or TaggerConfig()
    refs = [tok.ref_word] if tok.ref_word else []
    return phonological_edits(refs, list(tok.hyp_words), cfg)[1]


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
    details: dict = {
        "err_string": tok.err_string,
        "err_phone": tok.err_phone,
        "ref_malformed": tok.ref_malformed,
        "hyp_malformed": tok.hyp_malformed,
    }
    if tok.op == "C":
        return TokenTag(tok.ref_index, tok.ref_word, tok.hyp_words, tok.op, None, details=details)
    if tok.op == "I":
        hw = tok.hyp_words[0]
        tags.add("morphosyntactic" if _orth(hw, cfg.nukta) == ERGATIVE else "insertion")
        return TokenTag(None, None, tok.hyp_words, "I", _primary(tags), frozenset(tags), details)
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
    else:  # S
        ref, hyp = tok.ref_word, tok.hyp_words[0]
        if tok.fuzzy:
            details["fuzzy"] = tok.fuzzy
        if is_orthographic(ref, hyp, cfg):
            tags.add("orthographic")
        elif _is_homophone(ref, hyp, cfg):
            tags.add("homophone")
        if is_morphosyntactic(ref, hyp, cfg):
            tags.add("morphosyntactic")
        n_edits, ok = phonological_edits([ref], [hyp], cfg)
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
    """Minimal-normalise both texts (``cfg.digits``), align them and tag the result.

    Word equality for the C/S decision is string equality after *minimal*
    normalisation, so orthographic variants surface as S tokens tagged
    ``orthographic``. Never raises on hypothesis text.
    """
    cfg = cfg or TaggerConfig()
    ref = normalize_minimal(ref_text, digits=cfg.digits).text
    hyp = normalize_minimal(hyp_text, digits=cfg.digits).text
    align_kw.setdefault("cost", cfg.cost)
    align_kw.setdefault("nukta", cfg.nukta)
    al = align(ref, hyp, g2p=cfg.g2p, **align_kw)
    return al, tag_alignment(al, cfg)
