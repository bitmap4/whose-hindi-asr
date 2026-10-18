"""Phoneme inventories, Hindi contrasts and L1 transfer predictions (workstream W2).

Everything here is derived from phoneme inventories (PHOIBLE 2.0 plus hand-coded
non-PHOIBLE inventories in ``prereg/inventories_nonphoible.csv``) and from the
literature. Nothing here reads ASR output.

Pipeline
--------
1. ``load_inventories`` selects, for each of the 19 LAHAJA L1s, every PHOIBLE
   inventory whose Glottocode or ISO 639-3 code matches, plus documented
   reassignments (``REASSIGNED_INVENTORIES``) and non-PHOIBLE inventories.
2. ``parse_segment`` turns a PHOIBLE segment string into coarse phonetic
   properties (manner, place, voicing, aspiration, breathy voice, length,
   nasalisation). Parsing is on the string, not on PHOIBLE's feature columns,
   because PHOIBLE codes the EA source's voiced aspirates (e.g. ``bʰ``) as
   voiceless.
3. Each contrast in ``CONTRASTS`` has a predicate that returns a lack score in
   [0, 1] for one segment list. Per inventory, the lack score is the mean of the
   score on core segments (marginal ones removed) and on all segments, so a
   contrast attested only by marginal (loanword) segments scores 0.5.
4. ``derive_language`` aggregates over a language's inventories with several
   rules. Primary rule: graded L = mean lack over inventories; status = lack if
   graded L > 0.5, have if < 0.5, tie if = 0.5 (ties are excluded from that
   contrast's primary models).
5. Hand overrides from ``prereg/overrides.csv`` are applied last and flagged;
   each needs a primary source with a page number.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import hindi_phones as hp

# ---------------------------------------------------------------------------
# Provenance of the PHOIBLE data
# ---------------------------------------------------------------------------

PHOIBLE = {
    "repo": "https://github.com/phoible/dev",
    "tag": "v2.0",
    "commit": "862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b",
    "file": "data/phoible.csv",
    "sha256": "cc19b7a15b7614f6c10d359cb62fbbf8692da46aef53feb1de09a561e336b618",
    "licence": "data: CC BY-SA 3.0 (phoible.org); repository code: MIT",
    "citation": "Moran, Steven & McCloy, Daniel (eds.) 2019. PHOIBLE 2.0. Jena: Max Planck "
    "Institute for the Science of Human History. doi:10.5281/zenodo.2626687",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Language:
    code: str  # project code (ISO 639-3 of the individual language)
    name: str
    glottocode: str
    iso_accept: tuple[str, ...]  # ISO codes accepted when selecting PHOIBLE rows
    family: str


LANGUAGES: tuple[Language, ...] = (
    Language("hin", "Hindi", "hind1269", ("hin",), "Indo-Aryan"),
    Language("asm", "Assamese", "assa1263", ("asm",), "Indo-Aryan"),
    Language("ben", "Bengali", "beng1280", ("ben",), "Indo-Aryan"),
    Language("brx", "Bodo", "bodo1269", ("brx",), "Sino-Tibetan"),
    Language("dgo", "Dogri", "dogr1250", ("dgo", "doi"), "Indo-Aryan"),
    Language("guj", "Gujarati", "guja1252", ("guj",), "Indo-Aryan"),
    Language("kan", "Kannada", "nucl1305", ("kan",), "Dravidian"),
    Language("kas", "Kashmiri", "kash1277", ("kas",), "Indo-Aryan"),
    Language("gom", "Konkani", "konk1267", ("knn", "gom", "kok"), "Indo-Aryan"),
    Language("mai", "Maithili", "mait1250", ("mai",), "Indo-Aryan"),
    Language("mal", "Malayalam", "mala1464", ("mal",), "Dravidian"),
    Language("mar", "Marathi", "mara1378", ("mar",), "Indo-Aryan"),
    Language("npi", "Nepali", "nepa1254", ("npi", "nep"), "Indo-Aryan"),
    Language("ory", "Odia", "oriy1255", ("ory", "ori"), "Indo-Aryan"),
    Language("pan", "Punjabi", "panj1256", ("pan",), "Indo-Aryan"),
    Language("snd", "Sindhi", "sind1272", ("snd",), "Indo-Aryan"),
    Language("tam", "Tamil", "tami1289", ("tam",), "Dravidian"),
    Language("tel", "Telugu", "telu1262", ("tel",), "Dravidian"),
    Language("urd", "Urdu", "urdu1245", ("urd",), "Indo-Aryan"),
)
LANG_BY_CODE = {lang.code: lang for lang in LANGUAGES}

# PHOIBLE inventories whose Glottocode is wrong for our purpose, with evidence.
REASSIGNED_INVENTORIES: dict[str, tuple[str, str]] = {
    "1714": (
        "brx",
        ("PHOIBLE codes it bwo/boro1277 (Boro of Ethiopia), but its source is Bhat, D.N.S. 1968, "
        "'Boro Vocabulary (with a grammatical sketch)', Deccan College, Poona: a description of "
        "Bodo of Assam (PHOIBLE's own Bhat1968 entry carries ISO brx). The inventory has two "
        "tones, /x ɣ ɸ/ and no ejectives, which fits Bodo, not Omotic Boro."),
    ),
    "1197": (
        "brx",
        ("PHOIBLE codes it bwo/boro1277, but its source is Bhattacharya, Pramod Chandra 1977, "
        "'A Descriptive Analysis of the Boro Language', Gauhati University: Bodo of Assam. "
        "The inventory has three tones and no ejectives."),
    ),
}

# L1s whose tones come from lost voiced aspiration, so Hindi Cʱ is predicted to surface as
# C + tone (substitution text only; L_s is still derived from the inventories).
# Dogri: Ghai 1980: 53-54. Punjabi: Shackle 2003 (in Cardona & Jain, The Indo-Aryan Languages).
# Bodo tone is lexical and not from aspirate loss, so it is not listed.
ASPIRATE_TONOGENESIS = {"dgo", "pan"}

# Source hierarchy for the 'best-source' sensitivity rule (most detailed first).
# PH/UZ entries in our set are JIPA Illustrations or phonetic monographs.
SOURCE_RANK = {"ph": 0, "uz": 0, "ea": 1, "upsid": 2, "spa": 3, "ra": 4, "nonphoible": 1}

# ---------------------------------------------------------------------------
# Segment parsing
# ---------------------------------------------------------------------------

COMB_BREATHY = "̤"  # combining diaeresis below
COMB_DENTAL = "̪"
COMB_LAMINAL = "̻"
COMB_APICAL = "̺"
COMB_LOWERED = "̞"
COMB_TILDE = "̃"
COMB_NONSYL = "̯"
LENGTH = "ː"
HALF_LONG = "ˑ"
TONE_LETTERS = set("˥˦˧˨˩")
MODIFIERS = set("ʰʱʲʷˠˤ˞ʼ") | {LENGTH, HALF_LONG} | TONE_LETTERS

VOWEL_CHARS = set("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚ")

STOPS = {
    "p": ("lab", False), "b": ("lab", True),
    "t": ("cor", False), "d": ("cor", True),
    "ʈ": ("ret", False), "ɖ": ("ret", True),
    "c": ("pal", False), "ɟ": ("pal", True),
    "k": ("vel", False), "ɡ": ("vel", True), "g": ("vel", True),
    "q": ("uvu", False), "ɢ": ("uvu", True),
    "ʔ": ("glot", False),
}
AFFRICATES = {
    "tʃ": ("pal", False), "dʒ": ("pal", True),
    "cç": ("pal", False), "ɟʝ": ("pal", True),
    "tɕ": ("pal", False), "dʑ": ("pal", True),
    "ts": ("alv", False), "dz": ("alv", True),
    "ʈʂ": ("ret", False), "ɖʐ": ("ret", True),
    "pf": ("lab", False), "bv": ("lab", True),
}
FRICATIVES = {
    "f": ("labdent", False), "v": ("labdent", True),
    "ɸ": ("lab", False), "β": ("lab", True),
    "θ": ("den", False), "ð": ("den", True),
    "s": ("alv", False), "z": ("alv", True),
    "ʃ": ("pal", False), "ʒ": ("pal", True),
    "ɕ": ("pal", False), "ʑ": ("pal", True),
    "ʂ": ("ret", False), "ʐ": ("ret", True),
    "ç": ("palatal", False), "ʝ": ("palatal", True),
    "x": ("vel", False), "ɣ": ("vel", True),
    "χ": ("uvu", False), "ʁ": ("uvu", True),
    "ħ": ("phar", False), "ʕ": ("phar", True),
    "h": ("glot", False), "ɦ": ("glot", True),
}
NASALS = {"m": "lab", "ɱ": "labdent", "n": "cor", "ɳ": "ret", "ɲ": "pal", "ŋ": "vel", "ɴ": "uvu"}
APPROX = {"ʋ": "labdent", "w": "labvel", "j": "pal", "ɰ": "vel", "ɥ": "labpal"}
RHOTICS = {"r": "alv", "ɾ": "alv", "ɹ": "alv", "ɺ": "alv", "ɽ": "ret", "ɻ": "ret", "ʀ": "uvu"}
LATERALS = {"l": "alv", "ɭ": "ret", "ʎ": "pal", "ɬ": "alv", "ɮ": "alv", "ʟ": "vel"}
IMPLOSIVES = {"ɓ": "lab", "ɗ": "cor", "ᶑ": "ret", "ʄ": "pal", "ɠ": "vel"}


@dataclass(frozen=True)
class Seg:
    raw: str
    kind: str  # stop affricate fricative nasal approx rhotic lateral implosive vowel diph tone other
    base: str
    place: str = ""
    voiced: bool = False
    asp: bool = False  # voiceless aspirated
    breathy: bool = False  # breathy voiced / voiced aspirated
    long: bool = False
    nasalized: bool = False
    marginal: bool = False


def nfd(s: str) -> str:
    return unicodedata.normalize("NFD", s)


def parse_segment(raw: str, marginal: bool = False) -> Seg:
    """Parse one PHOIBLE segment string into coarse properties."""
    # UPSID rows in PHOIBLE give alternatives as 'z̪|z'; the first one is used.
    # NFD splits ç into c + U+0327; keep it as one base letter.
    s = nfd(raw.split("|")[0]).replace("c\u0327", "ç")
    combining = {ch for ch in s if unicodedata.combining(ch)}
    mods = {ch for ch in s if ch in MODIFIERS}
    base = "".join(ch for ch in s if not unicodedata.combining(ch) and ch not in MODIFIERS)
    long = LENGTH in mods
    nasalized = COMB_TILDE in combining
    spacing = [ch for ch in s if not unicodedata.combining(ch)]
    if spacing and all(ch in TONE_LETTERS for ch in spacing):
        return Seg(raw, "tone", "".join(spacing), marginal=marginal)
    breathy = COMB_BREATHY in combining or "ʱ" in mods
    # 'bɦ' style breathy (Sindhi, PH source)
    if len(base) >= 2 and base.endswith("ɦ") and base[:-1] in {**STOPS, **AFFRICATES, **NASALS,
                                                                 **LATERALS, **RHOTICS}:
        base = base[:-1]
        breathy = True
    vowels_in_base = [ch for ch in base if ch in VOWEL_CHARS]
    if vowels_in_base and len(vowels_in_base) == len(base):
        if len(base) > 1 or COMB_NONSYL in combining:
            return Seg(raw, "diph", base, long=long, nasalized=nasalized, marginal=marginal)
        b = base
        if COMB_LOWERED in combining and b in {"i", "u"}:
            b = {"i": "ɪ", "u": "ʊ"}[b]
        return Seg(raw, "vowel", b, long=long, nasalized=nasalized, marginal=marginal)
    if base in AFFRICATES:
        place, voiced = AFFRICATES[base]
        kind = "affricate"
    elif base in STOPS:
        place, voiced = STOPS[base]
        if place == "cor":
            place = "den" if (COMB_DENTAL in combining or COMB_LAMINAL in combining) else "alv"
        kind = "stop"
    elif base in IMPLOSIVES:
        return Seg(raw, "implosive", base, IMPLOSIVES[base], True, marginal=marginal)
    elif base in FRICATIVES:
        place, voiced = FRICATIVES[base]
        kind = "fricative"
        if base == "β" and COMB_LOWERED in combining:
            return Seg(raw, "approx", "β̞", "lab", True, marginal=marginal)
    elif base in NASALS:
        return Seg(raw, "nasal", base, NASALS[base], True, breathy=breathy, long=long,
                   marginal=marginal)
    elif base in APPROX:
        return Seg(raw, "approx", base, APPROX[base], True, breathy=breathy, long=long,
                   marginal=marginal)
    elif base in RHOTICS:
        return Seg(raw, "rhotic", base, RHOTICS[base], True, breathy=breathy, long=long,
                   marginal=marginal)
    elif base in LATERALS:
        return Seg(raw, "lateral", base, LATERALS[base], True, breathy=breathy, long=long,
                   marginal=marginal)
    else:
        return Seg(raw, "other", base, marginal=marginal)
    if "ʰ" in mods:
        if voiced:  # EA writes voiced aspirates as bʰ
            breathy = True
        else:
            return Seg(raw, kind, base, place, voiced, asp=True, long=long, marginal=marginal)
    return Seg(raw, kind, base, place, voiced, breathy=breathy, long=long, marginal=marginal)


# ---------------------------------------------------------------------------
# Hindi contrasts
# ---------------------------------------------------------------------------

Predicate = Callable[[list[Seg]], float]  # returns lack score in [0, 1]

# Voiceless non-anterior sibilants. RA and SPA write श as ``ç`` (review F-M2).
NONANT_SIBILANTS = ("ʃ", "ɕ", "ʂ", "ç")


def _obstruent_stops(segs: Iterable[Seg]) -> list[Seg]:
    return [s for s in segs if s.kind in ("stop", "affricate")]


def lack_dental_retroflex(segs: list[Seg]) -> float:
    places = {s.place for s in segs if s.kind == "stop" and s.place in ("den", "alv", "ret")}
    return 0.0 if len(places) >= 2 else 1.0


def lack_aspiration(segs: list[Seg]) -> float:
    return 0.0 if any(s.asp for s in _obstruent_stops(segs)) else 1.0


def lack_breathy(segs: list[Seg]) -> float:
    return 0.0 if any(s.breathy for s in _obstruent_stops(segs)) else 1.0


def lack_voicing(segs: list[Seg]) -> float:
    plain = [s for s in segs if s.kind == "stop" and not s.asp and not s.breathy]
    vl = {s.place for s in plain if not s.voiced}
    vd = {s.place for s in plain if s.voiced}
    return 0.0 if vl & vd else 1.0


def _sibilants(segs: list[Seg]) -> tuple[bool, bool]:
    fr = [s for s in segs if s.kind == "fricative" and not s.voiced]
    ant = any(s.base == "s" for s in fr)
    non = any(s.base in NONANT_SIBILANTS for s in fr)
    return ant, non


def lack_sib_sh(segs: list[Seg]) -> float:
    """Hindi ʃ is at risk iff the L1 has no voiceless non-anterior sibilant."""
    return 0.0 if _sibilants(segs)[1] else 1.0


def lack_sib_s(segs: list[Seg]) -> float:
    """Hindi s is at risk iff the L1 has no /s/."""
    return 0.0 if _sibilants(segs)[0] else 1.0


def lack_affricate(segs: list[Seg]) -> float:
    st = _obstruent_stops(segs)
    if any(s.place == "pal" for s in st):  # t̠ʃ, cç, tɕ, and palatal stops c ɟ
        return 0.0
    if any(s.kind == "affricate" and s.place == "alv" for s in st):
        return 0.5  # affricate manner present, but only alveolar ts/dz
    return 1.0


def lack_coronal_ne(segs: list[Seg]) -> float:
    """DENT_RETRO and AFFRIC merged (review F-B1): the worse of the two."""
    return max(lack_dental_retroflex(segs), lack_affricate(segs))


def lack_v_b(segs: list[Seg]) -> float:
    ok = any(
        (s.kind == "approx" and s.base in ("ʋ", "w", "β̞"))
        or (s.kind == "fricative" and s.base in ("v", "β"))
        for s in segs
    )
    return 0.0 if ok else 1.0


def lack_z(segs: list[Seg]) -> float:
    """Hindi z vs d̠ʒ is kept if the L1 has z, or has dz alongside a voiced palatal affricate/stop
    (then z -> dz stays distinct from d̠ʒ: two-category assimilation in PAM-L2)."""
    if any(s.kind == "fricative" and s.base == "z" for s in segs):
        return 0.0
    has_dz = any(s.kind == "affricate" and s.place == "alv" and s.voiced for s in segs)
    has_pal = any(s.place == "pal" and s.voiced and not s.breathy for s in _obstruent_stops(segs))
    return 0.0 if (has_dz and has_pal) else 1.0


def lack_z_old(segs: list[Seg]) -> float:
    """The first Z rule (z only); robustness variant R5 (review F-m4)."""
    return 0.0 if any(s.kind == "fricative" and s.base == "z" for s in segs) else 1.0


def lack_f(segs: list[Seg]) -> float:
    return 0.0 if any(s.kind == "fricative" and s.base in ("f", "ɸ") for s in segs) else 1.0


def lack_flap(segs: list[Seg]) -> float:
    """[ɽ] as a phoneme or allophone. A nasalised flap [ɽ̃] (allophone of /n/ or /ŋ/ in some
    inventories) does not count (round-2 review R2-6)."""
    return 0.0 if any(s.kind == "rhotic" and s.base == "ɽ" and COMB_TILDE not in nfd(s.raw)
                      for s in segs) else 1.0


def lack_vowel_length(segs: list[Seg]) -> float:
    oral = [s for s in segs if s.kind == "vowel" and not s.nasalized]
    front = {(s.base, s.long) for s in oral if s.base in ("i", "ɪ")}
    back = {(s.base, s.long) for s in oral if s.base in ("u", "ʊ")}
    return ((len(front) < 2) + (len(back) < 2)) / 2


def lack_nasal_vowel(segs: list[Seg]) -> float:
    return 0.0 if any(s.kind == "vowel" and s.nasalized for s in segs) else 1.0


@dataclass(frozen=True)
class Contrast:
    id: str
    name: str
    targets: tuple[str, ...]  # Hindi phones (salproj.hindi_phones symbols) that make C_w = 1
    partners: tuple[str, ...]  # Hindi phones excluded from the comparison set
    default_substitution: str
    theory: str
    predicate: Predicate | None  # None: coded from the literature (prereg/schwa_coding.csv)
    note: str = ""
    candidate: bool = False  # candidate for the confirmatory family (prereg §3)
    domain: str = "consonant"  # comparison phones: consonant | vowel | word (token-level)
    non_final: bool = False  # targets and comparisons exclude the word-final phone
    use_allophones: bool = False  # the predicate also sees PHOIBLE allophones

    @property
    def targets_phoible(self) -> tuple[str, ...]:
        return tuple(hp.to_phoible(t) for t in self.targets)


_NASAL_V = tuple(sorted(hp.NASAL_VOWELS - {hp.nasalize(v) for v in ("ɛ", "ɔ")}))
_DR = ("t̪", "t̪ʰ", "d̪", "d̪ʱ", "ʈ", "ʈʰ", "ɖ", "ɖʱ")
_AFF = ("tʃ", "tʃʰ", "dʒ", "dʒʱ")
_THEORY = ("Contrastive analysis (Lado 1957) gives the candidate; the L_s = 1 cell is a candidate "
           "single-category assimilation (PAM-L2, Best & Tyler 2007) inferred from the inventory.")

# Targets use the project phone symbols of salproj.hindi_phones (the G2P alphabet):
# breathy voice ʱ, affricates tʃ dʒ. ``Contrast.targets_phoible`` gives PHOIBLE 2.0 spellings.
CONTRASTS: tuple[Contrast, ...] = (
    # --- candidates for the confirmatory family ---------------------------------------------
    Contrast(
        "CORONAL_NE", "dental vs retroflex stops, and postalveolar affricates",
        _DR + _AFF, ("s", "z", "ʃ", "ʂ"),
        "dental and retroflex -> one alveolar series; tʃ -> s, dʒ -> z",
        _THEORY + " One L1 coronal stop series and no affricate (North-East India).",
        lack_coronal_ne,
        "DENT_RETRO and AFFRIC merged into one unit (review F-B1): both rest on the same two L1s.",
        candidate=True,
    ),
    Contrast(
        "BREATHY", "breathy-voiced (voiced aspirated) stops",
        ("bʱ", "d̪ʱ", "ɖʱ", "dʒʱ", "ɡʱ"), ("b", "d̪", "ɖ", "dʒ", "ɡ"),
        "Cʱ -> plain voiced C (bʱ->b, d̪ʱ->d̪, ɖʱ->ɖ, dʒʱ->dʒ, ɡʱ->ɡ)",
        _THEORY + " C and Cʱ map onto the L1 voiced stop.",
        lack_breathy, candidate=True,
    ),
    Contrast(
        "SIB_SH", "ʃ (vs s)",
        ("ʃ", "ʂ"), ("s",),
        "ʃ -> s",
        _THEORY + " s and ʃ map onto the L1 /s/.",
        lack_sib_sh,
        "Targets ʃ only (the G2P writes ष as ʃ; ʂ kept for older G2P output). L1 lacks iff no "
        "voiceless non-anterior sibilant (ʃ ɕ ʂ ç) is a phoneme.",
        candidate=True,
    ),
    Contrast(
        "FLAP", "retroflex flap [ɽ] after vowels",
        ("ɽ", "ɽʱ"), ("ɖ", "ɖʱ", "r"),
        "ɽ -> ɖ (L1 has ɖ) or r",
        _THEORY + " With no [ɽ], Hindi ɽ maps onto L1 ɖ or r.",
        lack_flap,
        "Coded by phone availability: ɽ as a phoneme or as a PHOIBLE allophone (review F-B4).",
        candidate=True, use_allophones=True,
    ),
    Contrast(
        "VLEN", "length / tenseness in high vowels",
        ("ɪ", "iː", "ʊ", "uː", "ɪ̃", "ĩː", "ʊ̃", "ũː"), (),
        "ɪ, iː -> i; ʊ, uː -> u",
        _THEORY + " Short-lax and long-tense high vowels map onto one L1 vowel.",
        lack_vowel_length,
        "Word-final vowels are excluded (the G2P lengthens final ɪ ʊ; review F-B3).",
        candidate=True, domain="vowel", non_final=True,
    ),
    Contrast(
        "SCHWA_FINAL", "word-final obstruent after a deleted final schwa",
        (), (),
        "final vowel added, or the word is split",
        "Phonotactic transfer (Lado 1957): an L1 whose native words cannot end in an obstruent "
        "adds a final vowel.",
        None,
        "L_s from prereg/schwa_coding.csv. Token-level: T = 1 iff the surface form ends in an "
        "obstruent and the underlying form has one more final ə; T = 0 iff it ends in a vowel.",
        candidate=True, domain="word",
    ),
    # --- exploratory ------------------------------------------------------------------------
    Contrast(
        "DENT_RETRO", "dental vs retroflex stops (part of CORONAL_NE)",
        _DR, (), "both series -> one alveolar series", _THEORY, lack_dental_retroflex,
    ),
    Contrast(
        "AFFRIC", "postalveolar affricates (part of CORONAL_NE)",
        _AFF, ("s", "z", "ʃ", "ʂ"),
        "tʃ -> s, dʒ -> z (no affricates); tʃ -> ts, dʒ -> dz (only alveolar affricates)",
        _THEORY, lack_affricate, "Lack 0.5 when the L1 has only alveolar ts/dz.",
    ),
    Contrast(
        "Z", "z (loans) vs dʒ",
        ("z",), ("dʒ",), "z -> dʒ", _THEORY, lack_z,
        "Loan contrast, exploratory (review F-M3). Old rule (z only) is robustness R5.",
    ),
    Contrast(
        "F", "f (loans) vs pʰ",
        ("f",), ("pʰ",), "f -> pʰ (p where the L1 has no pʰ); or pʰ -> f", _THEORY, lack_f,
        "Loan contrast, exploratory. Phone availability: f/ɸ as phoneme or allophone.",
        use_allophones=True,
    ),
    Contrast(
        "NASAL_LEX", "lexical nasal vowels",
        _NASAL_V, (), "Ṽ -> V or VN", _THEORY, lack_nasal_vowel,
        "Exploratory. No है/हैं; no nasal vowel in a final inflectional ending (-ें -ों -ीं -एँ).",
        domain="vowel",
    ),
    Contrast(
        "SIB_S", "s (vs ʃ)",
        ("s",), ("ʃ", "ʂ"), "s -> ʃ", _THEORY, lack_sib_s, "Exploratory (Bengali type).",
    ),
    Contrast(
        "ASP", "voiceless aspiration",
        ("pʰ", "t̪ʰ", "ʈʰ", "tʃʰ", "kʰ"), ("p", "t̪", "ʈ", "tʃ", "k"),
        "Cʰ -> C", _THEORY, lack_aspiration,
    ),
    Contrast(
        "VOICING", "voicing in plain stops",
        ("b", "d̪", "ɖ", "dʒ", "ɡ"), ("p", "t̪", "ʈ", "tʃ", "k"),
        "voiced -> voiceless word-initially", _THEORY, lack_voicing,
    ),
    Contrast(
        "V_B", "ʋ vs b",
        ("ʋ",), ("b",), "ʋ -> b", _THEORY, lack_v_b, "L1 has the contrast if it has ʋ v w β β̞.",
    ),
)
CONTRAST_BY_ID = {c.id: c for c in CONTRASTS}
CANDIDATES = tuple(c.id for c in CONTRASTS if c.candidate)
for _c in CONTRASTS:
    hp.validate([hp.canon(t) for t in _c.targets + _c.partners])

# Variants used only for robustness (R5): same targets, old predicate.
ROBUSTNESS_PREDICATES: dict[str, Predicate] = {"Z": lack_z_old}

_NASAL_LEX_EXCLUDED_WORDS = {unicodedata.normalize("NFC", w) for w in ("है", "हैं")}
_NASAL_LEX_SUFFIXES = tuple(unicodedata.normalize("NFC", s)
                            for s in ("ें", "ों", "ीं", "एँ", "एं", "ओं", "ईं", "ाएँ", "ाएं"))


def _manner_class(p: str) -> str:
    m = hp.features(p).manner
    return {"trill": "liquid", "flap": "liquid", "lateral": "liquid",
            "approximant": "glide"}.get(m, m)


def phone_roles(phones: Iterable[str], contrast_id: str, word: str | None = None
                ) -> list[str | None]:
    """Role of each phone of a reference word for the phone-level model P1.

    'T' = target phone of the contrast, 'C' = comparison phone, None = not a row.
    Comparison phones: same domain (consonant or vowel), not a target, not a partner.
    VLEN: the word-final phone is never a row. NASAL_LEX needs ``word``.
    """
    c = CONTRAST_BY_ID[contrast_id]
    if c.domain == "word":
        raise ValueError(f"{contrast_id} is token-level; use token_role()")
    ph = [hp.canon(p) for p in phones]
    targets = {hp.canon(t) for t in c.targets}
    partners = {hp.canon(t) for t in c.partners}
    roles: list[str | None] = []
    for i, p in enumerate(ph):
        if p not in hp.PHONES:
            roles.append(None)
            continue
        dom = "vowel" if hp.is_vowel(p) else "consonant"
        if c.non_final and i == len(ph) - 1:
            roles.append(None)
        elif p in targets:
            roles.append("T")
        elif dom == c.domain and p not in partners:
            roles.append("C")
        else:
            roles.append(None)
    if contrast_id == "NASAL_LEX":
        if word is None:
            raise ValueError("NASAL_LEX needs the word")
        w = unicodedata.normalize("NFC", word)
        if w in _NASAL_LEX_EXCLUDED_WORDS:
            return [None] * len(ph)
        if w.endswith(_NASAL_LEX_SUFFIXES):
            last_v = max((i for i, p in enumerate(ph) if hp.is_vowel(p)), default=None)
            if last_v is not None and roles[last_v] == "T":
                roles[last_v] = None
    return roles


def token_role(word: str, phones: Iterable[str]) -> str | None:
    """SCHWA_FINAL: 'T' if the surface form ends in an obstruent after a deleted final schwa,
    'C' if it ends in a vowel, None otherwise."""
    surf = [hp.canon(p) for p in phones]
    if not surf or surf[-1] not in hp.PHONES:
        return None
    if hp.is_vowel(surf[-1]):
        return "C"
    und = _underlying(word)
    if (len(und) >= 2 and und[-1] == hp.canon("ə") and und[-2] == surf[-1]
            and hp.features(surf[-1]).obstruent):
        return "T"
    return None


def _underlying(word: str) -> list[str]:
    from salproj.g2p import g2p_word

    return [hp.canon(p) for p in g2p_word(word, strict=False, underlying=True).phones]


def manner_classes(phones: Iterable[str]) -> list[str | None]:
    return [(_manner_class(hp.canon(p)) if hp.is_consonant(p) else None) for p in phones]


def positions(n: int) -> list[str]:
    """Position class of each phone of an n-phone word."""
    if n == 1:
        return ["final"]
    return ["initial"] + ["medial"] * (n - 2) + ["final"]


def contains_contrast(phones: Iterable[str], contrast_id: str, word: str | None = None) -> bool:
    """True iff some phone of the word has role 'T' for the contrast (phone-level contrasts)."""
    return "T" in phone_roles(phones, contrast_id, word)


def c_w(phones: Iterable[str], flags: Iterable[str], contrast_id: str,
        word: str | None = None) -> int:
    """C_w for a word from its G2P result. SCHWA_FINAL and NASAL_LEX need ``word``."""
    if contrast_id == "SCHWA_FINAL":
        if word is None:
            raise ValueError("SCHWA_FINAL needs the word")
        return int(token_role(word, phones) == "T")
    return int(contains_contrast(phones, contrast_id, word))


# ---------------------------------------------------------------------------
# Inventories
# ---------------------------------------------------------------------------


@dataclass
class Inventory:
    inventory_id: str
    lang: str
    source: str  # ph, uz, ea, upsid, spa, ra, nonphoible
    reference: str
    dialect: str
    segs: list[Seg] = field(default_factory=list)
    allo: list[Seg] = field(default_factory=list)  # PHOIBLE allophones (marginal if parent is)

    def core(self, allophones: bool = False) -> list[Seg]:
        out = [s for s in self.segs if not s.marginal]
        if allophones:
            out += [s for s in self.allo if not s.marginal]
        return out

    def all(self, allophones: bool = False) -> list[Seg]:
        return self.segs + (self.allo if allophones else [])

    @property
    def has_tone(self) -> bool:
        return any(s.kind == "tone" for s in self.segs)


def read_commented_csv(path: Path) -> pd.DataFrame:
    """Read a CSV whose leading lines may start with '#' (provenance or notes).

    Only whole lines starting with '#' are skipped; '#' inside fields is kept.
    """
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    from io import StringIO

    return pd.read_csv(StringIO("".join(lines)), dtype=str, keep_default_na=False)


def load_phoible(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"InventoryID", "Glottocode", "ISO6393", "Phoneme", "Allophones", "Marginal", "Source"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"PHOIBLE file lacks columns {missing}")
    return df


def select_inventory_ids(df: pd.DataFrame) -> dict[str, list[str]]:
    """Mechanical selection: Glottocode or accepted ISO code, plus documented reassignments."""
    out: dict[str, list[str]] = {}
    inv = df.drop_duplicates("InventoryID")[["InventoryID", "Glottocode", "ISO6393"]]
    for lang in LANGUAGES:
        m = (inv.Glottocode == lang.glottocode) | inv.ISO6393.isin(lang.iso_accept)
        ids = list(inv.loc[m, "InventoryID"])
        ids += [i for i, (code, _) in REASSIGNED_INVENTORIES.items() if code == lang.code]
        out[lang.code] = sorted(set(ids), key=int)
    return out


def load_inventories(phoible_csv: Path, bib_map_csv: Path | None,
                     nonphoible_csv: Path) -> dict[str, list[Inventory]]:
    df = load_phoible(phoible_csv)
    refs: dict[str, str] = {}
    if bib_map_csv is not None:
        bm = pd.read_csv(bib_map_csv, dtype=str, keep_default_na=False)
        refs = bm.groupby("InventoryID")["BibtexKey"].apply(lambda x: "; ".join(x)).to_dict()
    ids = select_inventory_ids(df)
    out: dict[str, list[Inventory]] = {code: [] for code in LANG_BY_CODE}
    for code, inv_ids in ids.items():
        for i in inv_ids:
            rows = df[df.InventoryID == i]
            inv = Inventory(i, code, rows.Source.iloc[0], refs.get(i, ""),
                            rows.SpecificDialect.iloc[0] if "SpecificDialect" in rows else "")
            inv.segs = [parse_segment(p, m == "TRUE") for p, m in zip(rows.Phoneme, rows.Marginal)]
            for a, m in zip(rows.Allophones, rows.Marginal):
                if a and a != "NA":
                    inv.allo += [parse_segment(x, m == "TRUE") for x in a.split()]
            out[code].append(inv)
    np_df = read_commented_csv(nonphoible_csv)
    for (inv_id, code), rows in np_df.groupby(["inventory_id", "lang"], sort=False):
        if code not in LANG_BY_CODE:
            raise ValueError(f"unknown language {code} in {nonphoible_csv}")
        inv = Inventory(inv_id, code, "nonphoible", rows.reference.iloc[0], rows.dialect.iloc[0])
        inv.segs = [parse_segment(p, m.upper() == "TRUE") for p, m in zip(rows.phoneme,
                                                                           rows.marginal)]
        out[code].append(inv)
    for code, invs in out.items():
        if not invs:
            raise ValueError(f"no inventory for {code}")
    return out


# ---------------------------------------------------------------------------
# Derivation of L_s
# ---------------------------------------------------------------------------


def inventory_lack(contrast: Contrast, inv: Inventory,
                   predicate: Predicate | None = None) -> float:
    """Lack score of one inventory: mean of the score on core and on all segments."""
    pred = predicate or contrast.predicate
    assert pred is not None
    a = contrast.use_allophones
    return (pred(inv.core(a)) + pred(inv.all(a))) / 2


def _pooled(invs: list[Inventory], allophones: bool = False) -> list[Seg]:
    """Union of segment strings (NFD) across inventories; marginal iff marginal everywhere."""
    sets = [{nfd(s.raw): s for s in inv.all(allophones)} for inv in invs]
    keys = set().union(*sets)
    segs = []
    for k in sorted(keys):
        listed = [x[k] for x in sets if k in x]
        marginal = all(s.marginal for s in listed)
        segs.append(parse_segment(k, marginal))
    return segs


# An "intersection" rule was tried and dropped: it fails the Hindi check (Hindi would lack 9
# of 12 contrasts) because single sources omit segments.
RULES = ("primary_mean", "union", "best_source", "ra_only", "old_rule")


def derive_language(contrast: Contrast, invs: list[Inventory]) -> dict[str, float]:
    """Graded lack per aggregation rule for one language and contrast."""
    assert contrast.predicate is not None
    per_inv = [inventory_lack(contrast, inv) for inv in invs]
    res: dict[str, float] = {"primary_mean": float(np.mean(per_inv))}
    segs = _pooled(invs, contrast.use_allophones)
    core = [s for s in segs if not s.marginal]
    res["union"] = (contrast.predicate(core) + contrast.predicate(segs)) / 2
    best_rank = min(SOURCE_RANK[inv.source] for inv in invs)
    best = [x for x, inv in zip(per_inv, invs) if SOURCE_RANK[inv.source] == best_rank]
    res["best_source"] = float(np.mean(best))
    ra = [x for x, inv in zip(per_inv, invs) if inv.source == "ra"]
    res["ra_only"] = float(np.mean(ra)) if ra else float("nan")
    # old rule: the predicate as in the first draft (no allophones; old Z rule)
    old = ROBUSTNESS_PREDICATES.get(contrast.id, contrast.predicate)
    res["old_rule"] = float(np.mean([(old(inv.core()) + old(inv.segs)) / 2 for inv in invs]))
    return res


def status(graded: float) -> str:
    """lack iff graded > 0.5; have iff graded < 0.5; tie iff graded = 0.5 (review F-M1)."""
    if np.isnan(graded):
        return "undefined"
    if abs(graded - 0.5) < 1e-9:
        return "tie"
    return "lack" if graded > 0.5 else "have"


def binary(graded: float) -> int:
    """Old binary rule (> 0.5); kept for the sensitivity columns."""
    if np.isnan(graded):
        return -1
    return int(graded > 0.5)


def predicted_substitution(contrast: Contrast, invs: list[Inventory]) -> str:
    """Substitution implied by the L1 inventories (pooled, all segments)."""
    segs = _pooled(invs)
    has = {(s.kind, s.base) for s in segs}
    tonal = bool(invs) and invs[0].lang in ASPIRATE_TONOGENESIS
    cid = contrast.id
    if cid == "BREATHY":
        if tonal:
            return "Cʱ -> C + tone; word-initial Cʱ devoiced (ɡʱ -> k + low tone)"
        if lack_voicing([s for s in segs if not s.marginal]) >= 1:
            return "Cʱ -> voiceless C (bʱ -> p)"
        return contrast.default_substitution
    if cid in ("AFFRIC", "CORONAL_NE"):
        n_alv = sum(any(s.kind == "affricate" and s.place == "alv" for s in inv.segs)
                    for inv in invs)
        aff = ("tʃ -> ts, dʒ -> dz" if n_alv > len(invs) / 2 else
               "tʃ -> s, dʒ -> z" if ("fricative", "z") in has else "tʃ -> s, dʒ -> d / dz")
        if cid == "AFFRIC":
            return aff
        return "dental and retroflex -> one alveolar series; " + aff
    if cid == "Z":
        pal = any(s.place == "pal" and s.voiced for s in _obstruent_stops(segs))
        if not pal and ("affricate", "dz") in has:
            return "z -> dz"
        return "z -> dʒ"
    if cid == "F":
        return "f -> pʰ" if any(s.asp and s.place == "lab" for s in segs) else "f -> p"
    if cid == "FLAP":
        return "ɽ -> ɖ" if ("stop", "ɖ") in has else "ɽ -> r"
    return contrast.default_substitution


# Predicted hypothesis phones per target (project symbols), used for the direction test D1.
def predicted_hyp_phones(contrast_id: str, substitution: str) -> dict[str, set[str]]:
    sw = {"t̪": "ʈ", "ʈ": "t̪", "d̪": "ɖ", "ɖ": "d̪", "t̪ʰ": "ʈʰ", "ʈʰ": "t̪ʰ",
          "d̪ʱ": "ɖʱ", "ɖʱ": "d̪ʱ"}
    if contrast_id in ("CORONAL_NE", "DENT_RETRO", "AFFRIC"):
        out: dict[str, set[str]] = {}
        if contrast_id != "AFFRIC":
            out.update({k: {v} for k, v in sw.items()})
        if contrast_id != "DENT_RETRO":
            if "ts" in substitution:  # alveolar affricates: no Hindi phone; s/z nearest
                out.update({"tʃ": {"s"}, "tʃʰ": {"s"}, "dʒ": {"z", "dʒ"}, "dʒʱ": {"z", "dʒ"}})
            else:
                out.update({"tʃ": {"s"}, "tʃʰ": {"s"}, "dʒ": {"z"}, "dʒʱ": {"z"}})
        return out
    if contrast_id == "BREATHY":
        plain = {"bʱ": "b", "d̪ʱ": "d̪", "ɖʱ": "ɖ", "dʒʱ": "dʒ", "ɡʱ": "ɡ"}
        dev = {"bʱ": "p", "d̪ʱ": "t̪", "ɖʱ": "ʈ", "dʒʱ": "tʃ", "ɡʱ": "k"}
        if "tone" in substitution or "voiceless" in substitution:
            return {k: {plain[k], dev[k]} for k in plain}
        return {k: {v} for k, v in plain.items()}
    if contrast_id == "SIB_SH":
        out = {"ʃ": {"s"}, "ʂ": {"s"}}
        if "tʃ" in substitution:
            out = {"ʃ": {"s", "tʃ"}, "ʂ": {"s", "tʃ"}}
        return out
    if contrast_id == "SIB_S":
        return {"s": {"ʃ"}}
    if contrast_id == "FLAP":
        return {"ɽ": {"ɖ", "r"}, "ɽʱ": {"ɖʱ", "ɖ", "r", "ɽ"}}
    if contrast_id == "VLEN":
        pairs = {"ɪ": "iː", "iː": "ɪ", "ʊ": "uː", "uː": "ʊ",
                 "ɪ̃": "ĩː", "ĩː": "ɪ̃", "ʊ̃": "ũː", "ũː": "ʊ̃"}
        return {hp.canon(k): {hp.canon(v)} for k, v in pairs.items()}
    if contrast_id == "Z":
        return {"z": {"dʒ"}}
    if contrast_id == "F":
        return {"f": {"pʰ", "p"}}
    if contrast_id == "ASP":
        return {"pʰ": {"p"}, "t̪ʰ": {"t̪"}, "ʈʰ": {"ʈ"}, "tʃʰ": {"tʃ"}, "kʰ": {"k"}}
    if contrast_id == "VOICING":
        return {"b": {"p"}, "d̪": {"t̪"}, "ɖ": {"ʈ"}, "dʒ": {"tʃ"}, "ɡ": {"k"}}
    if contrast_id == "V_B":
        return {"ʋ": {"b"}}
    if contrast_id == "NASAL_LEX":
        return {v: {hp.denasalize(v)} for v in _NASAL_V}
    return {}


# ---------------------------------------------------------------------------
# Overrides and literature coding
# ---------------------------------------------------------------------------

_PAGE = r"\d{4}.*:\s*\d"  # "Author 2004 (Journal): 112" style page citation


def load_overrides(path: Path) -> pd.DataFrame:
    """Hand overrides. Every row needs a reason and a primary citation with a page."""
    import re

    ov = read_commented_csv(path)
    need = {"lang", "contrast", "field", "value", "reason", "citation"}
    if need - set(ov.columns):
        raise ValueError(f"{path} lacks columns {need - set(ov.columns)}")
    for _, r in ov.iterrows():
        if r.lang not in LANG_BY_CODE or r.contrast not in CONTRAST_BY_ID:
            raise ValueError(f"bad override row {r.to_dict()}")
        if r.field not in ("graded", "substitution"):
            raise ValueError(f"override field must be graded or substitution: {r.to_dict()}")
        if not r.reason.strip() or not re.search(_PAGE, r.citation):
            raise ValueError(f"override without reason or page citation: {r.to_dict()}")
    return ov


def load_schwa_coding(path: Path) -> pd.DataFrame:
    import re

    sc = read_commented_csv(path)
    missing = set(LANG_BY_CODE) - set(sc.lang)
    if missing:
        raise ValueError(f"schwa coding lacks {missing}")
    sc["graded"] = sc.graded.astype(float)
    for r in sc.itertuples():
        if r.graded != 0.5 and not re.search(_PAGE, r.citation):
            raise ValueError(f"schwa coding for {r.lang} is not a tie but has no page: {r}")
    return sc.set_index("lang")


# ---------------------------------------------------------------------------
# Main derivation
# ---------------------------------------------------------------------------


def derive_predictions(invs: dict[str, list[Inventory]], overrides: pd.DataFrame,
                       schwa: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lang in LANGUAGES:
        li = invs[lang.code]
        for c in CONTRASTS:
            row = {
                "l1": lang.name, "l1_code": lang.code, "glottocode": lang.glottocode,
                "family": lang.family, "contrast": c.id, "contrast_name": c.name,
                "candidate": int(c.candidate),
                "inventory_ids": ";".join(i.inventory_id for i in li),
                "n_inventories": len(li),
            }
            if c.predicate is None:
                g = float(schwa.loc[lang.code, "graded"])
                row.update({r: g for r in RULES})
                row["per_inventory_lack"] = ""
                row["derived_graded"] = g
                row["substitution"] = schwa.loc[lang.code, "substitution"] or (
                    "none predicted" if g < 0.5 else c.default_substitution)
                row["source"] = "literature: " + schwa.loc[lang.code, "citation"]
            else:
                d = derive_language(c, li)
                row.update(d)
                row["per_inventory_lack"] = ";".join(
                    f"{inv.inventory_id}:{inventory_lack(c, inv):g}" for inv in li)
                row["derived_graded"] = d["primary_mean"]
                row["substitution"] = (predicted_substitution(c, li)
                                       if d["primary_mean"] > 0 else "none predicted")
                row["source"] = "inventory: " + "; ".join(
                    f"{inv.source.upper()} {inv.inventory_id} ({inv.reference})" for inv in li)
            row["graded"] = row["derived_graded"]
            row["override"] = ""
            sel = overrides[(overrides.lang == lang.code) & (overrides.contrast == c.id)]
            for _, o in sel.iterrows():
                if o.field == "graded":
                    row["graded"] = float(o.value)
                    if row["substitution"] == "none predicted" and row["graded"] > 0.5:
                        row["substitution"] = (predicted_substitution(c, li) if c.predicate
                                               else c.default_substitution)
                else:
                    row["substitution"] = o.value
                row["override"] += f"{o.field}={o.value} ({o.citation}); "
            row["override"] = row["override"].strip()
            row["status"] = status(row["graded"])
            row["lacks_contrast"] = {"lack": "1", "have": "0"}.get(row["status"], "")
            if row["status"] == "have":
                row["substitution"] = "none predicted"
            rows.append(row)
    out = pd.DataFrame(rows)
    hin = out[out.l1_code == "hin"]
    bad = hin[hin.status != "have"]
    if len(bad):
        raise AssertionError(f"Hindi does not have status 'have' for: {list(bad.contrast)}")
    return out


def family_counts(pred: pd.DataFrame, n_speakers: dict[str, int] | None = None) -> pd.DataFrame:
    """Per contrast: non-native L1s and speakers that lack / have / tie."""
    rows = []
    nn = pred[pred.l1_code != "hin"]
    for cid in [c.id for c in CONTRASTS]:
        g = nn[nn.contrast == cid]
        r = {"contrast": cid, "candidate": int(CONTRAST_BY_ID[cid].candidate)}
        for st in ("lack", "have", "tie"):
            ls = list(g[g.status == st].l1_code)
            r[f"l1_{st}"] = " ".join(ls)
            r[f"n_l1_{st}"] = len(ls)
            if n_speakers is not None:
                r[f"n_speakers_{st}"] = int(sum(n_speakers.get(x, 0) for x in ls))
        rows.append(r)
    return pd.DataFrame(rows)


def confirmatory_rule(row: pd.Series, power: float | None) -> tuple[bool, str]:
    """prereg §3: candidate, >= 2 L1s lack, >= 3 have, >= 10 lacking speakers, power >= 0.5."""
    why = []
    if not row["candidate"]:
        why.append("not a candidate")
    if row["n_l1_lack"] < 2:
        why.append("< 2 L1s lack")
    if row["n_l1_have"] < 3:
        why.append("< 3 L1s have")
    if row.get("n_speakers_lack", 10) < 10:
        why.append("< 10 lacking speakers")
    if power is None:
        why.append("power not computed")
    elif power < 0.5:
        why.append(f"power {power:.2f} < 0.5")
    return (not why), "; ".join(why)


# ---------------------------------------------------------------------------
# Distances for H2
# ---------------------------------------------------------------------------

_CANON_VOWEL = {
    "ɑ": "a", "ä": "a", "ɐ": "ə", "ʌ": "ə", "ɜ": "ə", "ɘ": "ə", "ɒ": "ɔ", "ɵ": "o", "ʉ": "u",
}


def coarse(seg: Seg) -> str | None:
    """Coarse canonical glyph for cross-source comparison (PHOIBLE glyphs), or None."""
    k = seg.kind
    if k in ("tone", "diph", "other"):
        return None
    if k == "vowel":
        b = _CANON_VOWEL.get(seg.base, seg.base)
        return nfd(b + (COMB_TILDE if seg.nasalized else ""))
    if k in ("stop", "affricate"):
        if k == "affricate" or seg.place == "pal":
            b = {"pal": ("t̠ʃ", "d̠ʒ"), "alv": ("ts", "dz"), "ret": ("ʈʂ", "ɖʐ"),
                 "lab": ("pf", "bv")}[seg.place][int(seg.voiced)]
        elif seg.base in ("t", "d"):
            b = seg.base  # dental and alveolar merged (sources write both as t)
        else:
            b = "ɡ" if seg.base == "g" else seg.base
        if seg.asp:
            return nfd(b + "ʰ")
        if seg.breathy:
            return nfd(b + "ʱ")
        return nfd(b)
    if k == "fricative":
        b = {"ɕ": "ʃ", "ç": "ʃ", "ʑ": "ʒ", "β": "ʋ", "v": "ʋ"}.get(seg.base, seg.base)
        return nfd(b)
    if k == "approx":
        return "ʋ" if seg.base in ("ʋ", "w", "β̞") else seg.base
    if k == "rhotic":
        return "ɽ" if seg.base == "ɽ" else ("ɻ" if seg.base == "ɻ" else "r")
    if k in ("nasal", "lateral", "implosive"):
        return {"ɱ": "m"}.get(seg.base, seg.base)
    return None


def consensus_inventory(invs: list[Inventory]) -> set[str]:
    """Coarse segments present (non-marginal = 1, marginal = 0.5) in >= half the inventories."""
    weights: dict[str, list[float]] = {}
    for inv in invs:
        w: dict[str, float] = {}
        for s in inv.segs:
            c = coarse(s)
            if c is None:
                continue
            w[c] = max(w.get(c, 0.0), 0.5 if s.marginal else 1.0)
        for c, v in w.items():
            weights.setdefault(c, []).append(v)
    n = len(invs)
    return {c for c, v in weights.items() if sum(v) / n >= 0.5}


def feature_table(phoible: pd.DataFrame) -> pd.DataFrame:
    first = phoible.columns.get_loc("tone")
    feats = list(phoible.columns[first:])
    t = phoible.drop_duplicates("Phoneme").set_index("Phoneme")[feats]
    t.index = [nfd(i) for i in t.index]
    return t


def feature_distance(a: str, b: str, ft: pd.DataFrame) -> float:
    for x in (a, b):
        if x not in ft.index:
            raise KeyError(f"no PHOIBLE features for {x!r}")
    va, vb = ft.loc[a].to_numpy(), ft.loc[b].to_numpy()
    return float(np.mean(va != vb))


def distances(invs: dict[str, list[Inventory]], pred: pd.DataFrame, ft: pd.DataFrame,
              tested: list[str]) -> pd.DataFrame:
    """L1-Hindi distances. ``tested``: the contrasts d_contrast is averaged over."""
    hindi = consensus_inventory(invs["hin"])
    rows = []
    for lang in LANGUAGES:
        l1 = consensus_inventory(invs[lang.code])
        p = pred[pred.l1_code == lang.code].set_index("contrast")
        jac = 1 - len(l1 & hindi) / len(l1 | hindi)
        cons_h = {x for x in hindi if not _is_vowel_glyph(x)}
        cons_l = {x for x in l1 if not _is_vowel_glyph(x)}
        jac_c = 1 - len(cons_l & cons_h) / len(cons_l | cons_h)
        # PAM-style asymmetric distance: each Hindi segment to its nearest L1 segment
        nearest = [min(feature_distance(h, x, ft) for x in l1) for h in sorted(hindi)]
        t = p.loc[tested]
        cand = p.loc[list(CANDIDATES)]
        coded = cand[~cand.source.str.contains("none read", regex=False)]
        rows.append({
            "l1": lang.name, "l1_code": lang.code, "family": lang.family,
            "d_contrast_graded_candidates": float(coded.graded.astype(float).mean()),
            "n_candidates_coded": len(coded),
            "d_contrast_graded_tested": float(t.graded.astype(float).mean()),
            "d_contrast_mechanical_tested": float(t.primary_mean.astype(float).mean()),
            "n_tested_lack": int((t.status == "lack").sum()),
            "n_tested_tie": int((t.status == "tie").sum()),
            "d_contrast_graded_all_inventory": float(
                p[p.index.isin([c.id for c in CONTRASTS if c.predicate is not None])]
                .graded.astype(float).mean()),
            "d_jaccard_inventory": jac,
            "d_jaccard_consonants": jac_c,
            "d_feature_hindi_to_l1": float(np.mean(nearest)),
            "hindi_segments_missing": " ".join(sorted(hindi - l1)),
            "n_consensus_segments": len(l1),
        })
    return pd.DataFrame(rows)


def _is_vowel_glyph(g: str) -> bool:
    return any(ch in VOWEL_CHARS for ch in g) and not any(
        ch.isalpha() and ch not in VOWEL_CHARS for ch in g)
