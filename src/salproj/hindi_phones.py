"""Canonical Hindi phoneme inventory (IPA) with feature tags.

This module is the single source of phone symbols for the whole project.
G2P output, alignment costs and contrast definitions (W2) all use the
symbols defined here. Keep it stable: add symbols, never rename them.

Symbol conventions
------------------
The spelling follows PHOIBLE segment conventions with two project choices:

* aspiration is ``ʰ`` (``pʰ``) and breathy voice is ``ʱ`` (``bʱ``);
  PHOIBLE 2.0 writes breathy voice with a subscript diaeresis (``b̤``);
* affricates are written ``tʃ dʒ`` without a tie bar or retraction mark;
  PHOIBLE 2.0 writes ``t̠ʃ d̠ʒ``.

Use :func:`to_phoible` to convert a project symbol to the PHOIBLE 2.0
spelling before you intersect it with a PHOIBLE inventory.

Other choices (documented, fixed):

* dental stops carry ``̪`` (``t̪ d̪``); the dental nasal and lateral are
  written plain ``n l`` because Hindi has no alveolar/dental contrast for
  them (PHOIBLE Hindi inventories differ: ``n̪`` in SPA/UPSID, ``n`` in PH);
* ``र`` is ``r`` (realised mostly as a tap [ɾ]; PHOIBLE Hindi inventories
  use ``r`` in SPA, UPSID and EA, ``ɾ`` in RA and PH);
* ``ड़ ढ़`` are the retroflex flaps ``ɽ ɽʱ``;
* long vowels carry ``ː``; nasal vowels carry U+0303 on the base letter
  before ``ː`` (``ãː``, ``ə̃``), as in PHOIBLE;
* ``ɡ`` is U+0261 (IPA script g), not ASCII ``g``;
* symbols are stored in Unicode NFD, as in PHOIBLE (``ãː`` is
  ``a`` + U+0303 + ``ː``). :func:`canon` converts any input to this form;
  :func:`features` and :func:`is_phone` accept NFC input as well.

Loan-only phones (``q x ɣ f z ʒ``) come from Perso-Arabic and English
loans and are written with nukta in Devanagari. Many speakers merge them
with native phones (``q→k``, ``x→kʰ``, ``ɣ→ɡ``, ``f→pʰ``, ``z→dʒ``).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

__all__ = [
    "BACKNESS",
    "CONSONANTS",
    "HEIGHTS",
    "LOAN_PHONES",
    "MANNERS",
    "NASAL_VOWELS",
    "ORAL_VOWELS",
    "PHOIBLE_EQUIV",
    "PHONES",
    "PLACES",
    "VOWELS",
    "Phone",
    "canon",
    "denasalize",
    "feature_tags",
    "features",
    "is_consonant",
    "is_phone",
    "is_vowel",
    "nasalize",
    "to_phoible",
    "validate",
]

NASAL_MARK = "̃"  # combining tilde
LONG = "ː"

PLACES = (
    "bilabial",
    "labiodental",
    "dental",
    "alveolar",
    "retroflex",
    "postalveolar",
    "palatal",
    "velar",
    "uvular",
    "glottal",
)
MANNERS = ("stop", "affricate", "fricative", "nasal", "trill", "flap", "lateral", "approximant")
HEIGHTS = ("close", "near-close", "close-mid", "mid", "open-mid", "open")
BACKNESS = ("front", "central", "back")


@dataclass(frozen=True)
class Phone:
    """One phone and its features.

    Consonant fields: ``place``, ``manner``, ``voiced``, ``aspirated``,
    ``breathy``, ``retroflex`` (place is retroflex), ``sibilant``.
    Vowel fields: ``height``, ``backness``, ``rounded``, ``long``, ``nasal``.
    ``loan_only`` is true for phones that occur only in loanwords.
    ``devanagari`` gives a typical spelling (for documentation only).
    """

    symbol: str
    kind: str  # "consonant" or "vowel"
    devanagari: str = ""
    place: str | None = None
    manner: str | None = None
    voiced: bool = False
    aspirated: bool = False
    breathy: bool = False
    sibilant: bool = False
    loan_only: bool = False
    height: str | None = None
    backness: str | None = None
    rounded: bool = False
    long: bool = False
    nasal: bool = False
    notes: str = field(default="", compare=False)

    @property
    def is_vowel(self) -> bool:
        return self.kind == "vowel"

    @property
    def retroflex(self) -> bool:
        return self.place == "retroflex"

    @property
    def obstruent(self) -> bool:
        return self.manner in ("stop", "affricate", "fricative")


def _c(sym, dev, place, manner, voiced, asp=False, br=False, sib=False, loan=False, notes=""):
    return Phone(sym, "consonant", dev, place, manner, voiced, asp, br, sib, loan, notes=notes)


_CONSONANT_LIST = [
    # stops
    _c("p", "प", "bilabial", "stop", False),
    _c("pʰ", "फ", "bilabial", "stop", False, asp=True),
    _c("b", "ब", "bilabial", "stop", True),
    _c("bʱ", "भ", "bilabial", "stop", True, br=True),
    _c("t̪", "त", "dental", "stop", False),
    _c("t̪ʰ", "थ", "dental", "stop", False, asp=True),
    _c("d̪", "द", "dental", "stop", True),
    _c("d̪ʱ", "ध", "dental", "stop", True, br=True),
    _c("ʈ", "ट", "retroflex", "stop", False),
    _c("ʈʰ", "ठ", "retroflex", "stop", False, asp=True),
    _c("ɖ", "ड", "retroflex", "stop", True),
    _c("ɖʱ", "ढ", "retroflex", "stop", True, br=True),
    _c("k", "क", "velar", "stop", False),
    _c("kʰ", "ख", "velar", "stop", False, asp=True),
    _c("ɡ", "ग", "velar", "stop", True),
    _c("ɡʱ", "घ", "velar", "stop", True, br=True),
    _c("q", "क़", "uvular", "stop", False, loan=True),
    # affricates
    _c("tʃ", "च", "postalveolar", "affricate", False, sib=True),
    _c("tʃʰ", "छ", "postalveolar", "affricate", False, asp=True, sib=True),
    _c("dʒ", "ज", "postalveolar", "affricate", True, sib=True),
    _c("dʒʱ", "झ", "postalveolar", "affricate", True, br=True, sib=True),
    # fricatives
    _c("f", "फ़", "labiodental", "fricative", False, loan=True),
    _c("s", "स", "alveolar", "fricative", False, sib=True),
    _c("z", "ज़", "alveolar", "fricative", True, sib=True, loan=True),
    _c("ʃ", "श", "postalveolar", "fricative", False, sib=True),
    _c("ʒ", "झ़", "postalveolar", "fricative", True, sib=True, loan=True),
    _c(
        "ʂ",
        "ष",
        "retroflex",
        "fricative",
        False,
        sib=True,
        notes="Spelling-based; most speakers say [ʃ] for ष.",
    ),
    _c("x", "ख़", "velar", "fricative", False, loan=True),
    _c("ɣ", "ग़", "velar", "fricative", True, loan=True),
    _c("ɦ", "ह", "glottal", "fricative", True, notes="Breathy-voiced glottal fricative."),
    # nasals
    _c("m", "म", "bilabial", "nasal", True),
    _c("n", "न", "dental", "nasal", True, notes="Dental; PHOIBLE n̪ in some inventories."),
    _c("ɳ", "ण", "retroflex", "nasal", True),
    _c("ɲ", "ञ", "palatal", "nasal", True),
    _c("ŋ", "ङ", "velar", "nasal", True),
    # liquids and glides
    _c("r", "र", "alveolar", "trill", True, notes="Usually a tap [ɾ]."),
    _c("ɽ", "ड़", "retroflex", "flap", True),
    _c("ɽʱ", "ढ़", "retroflex", "flap", True, br=True),
    _c("l", "ल", "alveolar", "lateral", True),
    _c("ʋ", "व", "labiodental", "approximant", True),
    _c("j", "य", "palatal", "approximant", True),
]


def _v(sym, dev, height, back, rounded, long, loan=False, notes=""):
    return Phone(
        sym,
        "vowel",
        dev,
        voiced=True,
        loan_only=loan,
        height=height,
        backness=back,
        rounded=rounded,
        long=long,
        notes=notes,
    )


_ORAL_VOWEL_LIST = [
    _v("ə", "अ", "mid", "central", False, False),
    _v("aː", "आ", "open", "central", False, True),
    _v("ɪ", "इ", "near-close", "front", False, False),
    _v("iː", "ई", "close", "front", False, True),
    _v("ʊ", "उ", "near-close", "back", True, False),
    _v("uː", "ऊ", "close", "back", True, True),
    _v("eː", "ए", "close-mid", "front", False, True),
    _v("ɛː", "ऐ", "open-mid", "front", False, True),
    _v("oː", "ओ", "close-mid", "back", True, True),
    _v("ɔː", "औ", "open-mid", "back", True, True),
    _v("ɛ", "ऍ", "open-mid", "front", False, False, loan=True, notes="English loans (candra e)."),
    _v("ɔ", "ऑ", "open-mid", "back", True, False, loan=True, notes="English loans (candra o)."),
]


def _nasal_symbol(sym: str) -> str:
    return sym[0] + NASAL_MARK + sym[1:]


_NASAL_VOWEL_LIST = [
    Phone(
        _nasal_symbol(v.symbol),
        "vowel",
        v.devanagari + "ँ",
        voiced=True,
        loan_only=v.loan_only,
        height=v.height,
        backness=v.backness,
        rounded=v.rounded,
        long=v.long,
        nasal=True,
    )
    for v in _ORAL_VOWEL_LIST
]

PHONES: dict[str, Phone] = {
    p.symbol: p for p in _CONSONANT_LIST + _ORAL_VOWEL_LIST + _NASAL_VOWEL_LIST
}
assert all(unicodedata.is_normalized("NFD", s) for s in PHONES), "inventory must be NFD"
CONSONANTS: frozenset[str] = frozenset(p.symbol for p in _CONSONANT_LIST)
ORAL_VOWELS: frozenset[str] = frozenset(p.symbol for p in _ORAL_VOWEL_LIST)
NASAL_VOWELS: frozenset[str] = frozenset(p.symbol for p in _NASAL_VOWEL_LIST)
VOWELS: frozenset[str] = ORAL_VOWELS | NASAL_VOWELS
LOAN_PHONES: frozenset[str] = frozenset(s for s, p in PHONES.items() if p.loan_only)

_NASALIZE = {v.symbol: _nasal_symbol(v.symbol) for v in _ORAL_VOWEL_LIST}
_DENASALIZE = {n: o for o, n in _NASALIZE.items()}

# Project symbol -> PHOIBLE 2.0 spelling. Symbols not listed are identical.
PHOIBLE_EQUIV: dict[str, str] = {
    "bʱ": "b̤",
    "d̪ʱ": "d̪̤",
    "ɖʱ": "ɖ̤",
    "ɡʱ": "ɡ̤",
    "dʒʱ": "d̠ʒ̤",
    "ɽʱ": "ɽ̤",
    "tʃ": "t̠ʃ",
    "tʃʰ": "t̠ʃʰ",
    "dʒ": "d̠ʒ",
    "n": "n̪",
    "ɦ": "ɦ",
}


def canon(symbol: str) -> str:
    """Canonical (NFD) spelling of a phone symbol."""
    return unicodedata.normalize("NFD", symbol)


def is_phone(symbol: str) -> bool:
    """True if ``symbol`` (NFC or NFD) is in the inventory."""
    return canon(symbol) in PHONES


def is_vowel(symbol: str) -> bool:
    return canon(symbol) in VOWELS


def is_consonant(symbol: str) -> bool:
    return canon(symbol) in CONSONANTS


def features(symbol: str) -> Phone:
    """Return the :class:`Phone` record. Raises ``KeyError`` for unknown symbols."""
    try:
        return PHONES[canon(symbol)]
    except KeyError:
        raise KeyError(f"not a Hindi phone in the inventory: {symbol!r}") from None


def feature_tags(symbol: str) -> frozenset[str]:
    """Flat set of feature tags, for set-based contrast definitions.

    Consonant tags: ``consonant``, place, manner, ``voiced``/``voiceless``,
    ``aspirated``, ``breathy``, ``retroflex``, ``sibilant``, ``obstruent``/
    ``sonorant``, ``loan``. Vowel tags: ``vowel``, height, backness,
    ``rounded``/``unrounded``, ``long``/``short``, ``nasal``/``oral``, ``loan``.
    """
    p = features(symbol)
    tags: set[str] = {p.kind}
    if p.kind == "consonant":
        tags |= {p.place, p.manner, "voiced" if p.voiced else "voiceless"}
        tags.add("obstruent" if p.obstruent else "sonorant")
        if p.aspirated:
            tags.add("aspirated")
        if p.breathy:
            tags.add("breathy")
        if p.retroflex:
            tags.add("retroflex")
        if p.sibilant:
            tags.add("sibilant")
    else:
        tags |= {p.height, p.backness}
        tags.add("rounded" if p.rounded else "unrounded")
        tags.add("long" if p.long else "short")
        tags.add("nasal" if p.nasal else "oral")
    if p.loan_only:
        tags.add("loan")
    return frozenset(tags)


def nasalize(vowel: str) -> str:
    """Return the nasal counterpart of an oral vowel (idempotent on nasal vowels)."""
    if vowel in NASAL_VOWELS:
        return vowel
    try:
        return _NASALIZE[vowel]
    except KeyError:
        raise KeyError(f"not an oral vowel: {vowel!r}") from None


def denasalize(vowel: str) -> str:
    """Return the oral counterpart of a vowel (idempotent on oral vowels)."""
    if vowel in ORAL_VOWELS:
        return vowel
    try:
        return _DENASALIZE[vowel]
    except KeyError:
        raise KeyError(f"not a vowel: {vowel!r}") from None


def to_phoible(symbol: str) -> str:
    """Project symbol -> PHOIBLE 2.0 spelling (nasal vowels and length kept)."""
    sym = features(symbol).symbol
    return canon(PHOIBLE_EQUIV.get(sym, sym))


def validate(phones: list[str]) -> None:
    """Raise ``ValueError`` if any symbol is outside the inventory or not NFD."""
    bad = [p for p in phones if p not in PHONES]
    if bad:
        raise ValueError(f"phones outside the Hindi inventory: {bad}")
