"""Text normalisation for Hindi ASR references and hypotheses.

Two levels:

``normalize_minimal``
    Unicode NFC, punctuation and symbol removal, whitespace collapse,
    lower-case Latin, digit policy. Use it for "raw" WER.

``normalize_orthographic``
    ``normalize_minimal`` plus rules that remove Devanagari spelling
    variation that does not change pronunciation (rules ``ORTH_*`` below).
    Use it for "orthography-normalised" WER and for the orthographic tag.

Both return a :class:`NormResult` with the text and a list of
:class:`RuleFiring` records, so the amount of orthographic noise can be
measured (count of firings per rule).

Note on NFC: the precomposed nukta letters U+0958..U+095F (क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़)
are Unicode composition exclusions, so NFC always yields the decomposed
form (base letter + U+093C NUKTA). All code in this package works on that form.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

__all__ = [
    "BRACKET_TAG_RE",
    "DEFAULT_RULE_IDS",
    "DIGIT_POLICIES",
    "G2P_CANONICAL_RULE_IDS",
    "LOAN_VARIANTS",
    "NUKTA_MODES",
    "NUMBER_VARIANTS",
    "ORTH_RULES",
    "NormResult",
    "RuleFiring",
    "normalize_minimal",
    "normalize_orthographic",
    "number_to_hindi",
    "orth_word",
]

# ---------------------------------------------------------------------------
# Unicode constants
# ---------------------------------------------------------------------------
NUKTA = "़"
VIRAMA = "्"
ANUSVARA = "ं"
CHANDRABINDU = "ँ"
VISARGA = "ः"
ZERO_WIDTH = "\u200b‌‍﻿­⁠"

DEV_CONSONANTS = "".join(chr(c) for c in range(0x0915, 0x093A))
DEV_VOWEL_SIGNS = "".join(chr(c) for c in range(0x093E, 0x094D)) + "ॢॣ"
DEV_INDEP_VOWELS = "".join(chr(c) for c in range(0x0904, 0x0915)) + "ॠॡ"
DEV_DIGITS = "०१२३४५६७८९"

NUKTA_MODES = ("keep", "strip_loan", "strip_all")
DIGIT_POLICIES = ("keep", "ascii", "words")


@dataclass(frozen=True)
class RuleFiring:
    """One application of a rule to one word."""

    rule: str
    before: str
    after: str


@dataclass
class NormResult:
    text: str
    level: str
    params: dict = field(default_factory=dict)
    fired: list[RuleFiring] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.fired:
            out[f.rule] = out.get(f.rule, 0) + 1
        return out

    @property
    def words(self) -> list[str]:
        return self.text.split()


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
_HINDI_0_99 = [
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पाँच",
    "छह",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "सोलह",
    "सत्रह",
    "अठारह",
    "उन्नीस",
    "बीस",
    "इक्कीस",
    "बाईस",
    "तेईस",
    "चौबीस",
    "पच्चीस",
    "छब्बीस",
    "सत्ताईस",
    "अट्ठाईस",
    "उनतीस",
    "तीस",
    "इकतीस",
    "बत्तीस",
    "तैंतीस",
    "चौंतीस",
    "पैंतीस",
    "छत्तीस",
    "सैंतीस",
    "अड़तीस",
    "उनतालीस",
    "चालीस",
    "इकतालीस",
    "बयालीस",
    "तैंतालीस",
    "चवालीस",
    "पैंतालीस",
    "छियालीस",
    "सैंतालीस",
    "अड़तालीस",
    "उनचास",
    "पचास",
    "इक्यावन",
    "बावन",
    "तिरपन",
    "चौवन",
    "पचपन",
    "छप्पन",
    "सत्तावन",
    "अट्ठावन",
    "उनसठ",
    "साठ",
    "इकसठ",
    "बासठ",
    "तिरसठ",
    "चौंसठ",
    "पैंसठ",
    "छियासठ",
    "सड़सठ",
    "अड़सठ",
    "उनहत्तर",
    "सत्तर",
    "इकहत्तर",
    "बहत्तर",
    "तिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छिहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उन्यासी",
    "अस्सी",
    "इक्यासी",
    "बयासी",
    "तिरासी",
    "चौरासी",
    "पचासी",
    "छियासी",
    "सत्तासी",
    "अट्ठासी",
    "नवासी",
    "नब्बे",
    "इक्यानवे",
    "बानवे",
    "तिरानवे",
    "चौरानवे",
    "पंचानवे",
    "छियानवे",
    "सत्तानवे",
    "अट्ठानवे",
    "निन्यानवे",
]
assert len(_HINDI_0_99) == 100
_HINDI_0_99 = [unicodedata.normalize("NFC", w) for w in _HINDI_0_99]
_SCALES = [
    (10**9, unicodedata.normalize("NFC", "अरब")),
    (10**7, unicodedata.normalize("NFC", "करोड़")),
    (10**5, "लाख"),
    (10**3, "हजार"),  # spelled without nukta, see ORTH_NUMBER_VARIANT
    (10**2, "सौ"),
]


def number_to_hindi(n: int, hundreds_reading: bool = True) -> str:
    """Cardinal number in Hindi words, Indian grouping (सौ, हजार, लाख, करोड़, अरब).

    With ``hundreds_reading`` (default), 1100..1999 are read as hundreds, the
    usual reading of years and amounts (1947 -> उन्नीस सौ सैंतालीस, 1500 ->
    पंद्रह सौ). ``हजार`` is written without nukta (ORTH_NUMBER_VARIANT).

    >>> number_to_hindi(1947, hundreds_reading=False)
    'एक हजार नौ सौ सैंतालीस'
    """
    if hundreds_reading and 1100 <= n <= 1999:
        rest = n % 100
        words = [_HINDI_0_99[n // 100], "सौ"]
        return " ".join(words + ([_HINDI_0_99[rest]] if rest else []))
    if n < 0:
        raise ValueError("negative numbers are not supported")
    if n >= 10**11:
        raise ValueError(f"number too large for Hindi cardinal words: {n}")
    if n < 100:
        return _HINDI_0_99[n]
    parts: list[str] = []
    for value, word in _SCALES:
        q, n = divmod(n, value)
        if q:
            parts += [number_to_hindi(q, hundreds_reading=False), word]
    if n:
        parts.append(_HINDI_0_99[n])
    return " ".join(parts)


def _digits_to_words(token: str) -> str:
    """Spell a digit string. Leading zeros or > 9 digits: digit by digit."""
    if "." in token:
        whole, frac = token.split(".", 1)
        left = _digits_to_words(whole) if whole else _HINDI_0_99[0]
        return left + " दशमलव " + " ".join(_HINDI_0_99[int(d)] for d in frac)
    if not token or any(ch not in "0123456789" for ch in token):
        raise ValueError(f"not an ASCII digit string: {token!r}")
    if len(token) > 9 or (len(token) > 1 and token[0] == "0"):
        return " ".join(_HINDI_0_99[int(d)] for d in token)
    return number_to_hindi(int(token))


# ---------------------------------------------------------------------------
# Minimal level
# ---------------------------------------------------------------------------
_DEV_TO_ASCII_DIGITS = str.maketrans(DEV_DIGITS, "0123456789")
ASCII_DIGITS = "0123456789"
_ALL_DIGITS = ASCII_DIGITS + DEV_DIGITS
_NUM_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_GROUP_COMMA_RE = re.compile(f"(?<=[{_ALL_DIGITS}]),(?=[{_ALL_DIGITS}])")
BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")


def _is_punct_or_symbol(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("P", "S")


def normalize_minimal(text: str, digits: str = "ascii") -> NormResult:
    """Minimal normalisation (the single minimal normaliser of the project).

    Steps, in order:

    1. Unicode NFC.
    2. Bracketed annotation tags (``[uhh]``, ``[noise]``) are removed; each
       removal is recorded as ``MIN_BRACKET_TAG``.
    3. Zero-width characters (ZWJ, ZWNJ, ZWSP, word joiner, BOM, soft
       hyphen) are deleted without a space; recorded as ``MIN_ZERO_WIDTH``.
    4. Devanagari digits (०-९) to ASCII digits (unless ``digits="keep"``).
       Commas between digits (Indian grouping ``1,00,000``) are deleted.
    5. With ``digits="words"`` each ASCII number is spelled in Hindi words
       (:func:`number_to_hindi`; ``%`` after a number becomes ``प्रतिशत``).
    6. Every Unicode punctuation (P*) or symbol (S*) character, including
       danda ``।`` and double danda ``॥``, is replaced by a space. Hyphens
       therefore split words (``धीरे-धीरे`` -> ``धीरे धीरे``). A decimal point
       between two ASCII digits is kept.
    7. Latin letters are lower-cased; whitespace is collapsed.
    """
    if digits not in DIGIT_POLICIES:
        raise ValueError(f"digits must be one of {DIGIT_POLICIES}, got {digits!r}")
    fired: list[RuleFiring] = []
    t = unicodedata.normalize("NFC", text)
    for m in BRACKET_TAG_RE.finditer(t):
        fired.append(RuleFiring("MIN_BRACKET_TAG", m.group(0), ""))
    t = BRACKET_TAG_RE.sub(" ", t)
    if any(ch in ZERO_WIDTH for ch in t):
        for word in t.split():
            if any(ch in ZERO_WIDTH for ch in word):
                clean = "".join(ch for ch in word if ch not in ZERO_WIDTH)
                fired.append(RuleFiring("MIN_ZERO_WIDTH", word, clean))
        t = "".join(ch for ch in t if ch not in ZERO_WIDTH)
    if digits in ("ascii", "words"):
        t = t.translate(_DEV_TO_ASCII_DIGITS)
    t = _GROUP_COMMA_RE.sub("", t)
    if digits == "words":
        t = re.sub(r"([0-9])\s*%", r"\1 प्रतिशत", t)
        t = _NUM_RE.sub(lambda m: " " + _digits_to_words(m.group(0)) + " ", t)
    out = []
    for i, ch in enumerate(t):
        between_digits = (
            0 < i < len(t) - 1 and t[i - 1] in ASCII_DIGITS and t[i + 1] in ASCII_DIGITS
        )
        if ch == "." and between_digits:
            out.append(ch)
            continue
        out.append(" " if _is_punct_or_symbol(ch) else ch)
    t = "".join(out)
    t = "".join(ch.lower() if "LATIN" in unicodedata.name(ch, "") else ch for ch in t)
    t = " ".join(t.split())
    return NormResult(text=t, level="minimal", params={"digits": digits}, fired=fired)


# ---------------------------------------------------------------------------
# Orthographic level
# ---------------------------------------------------------------------------
# Homorganic nasal + virama + stop/affricate -> anusvara + stop/affricate.
_CLASS_NASAL = {
    "ङ": "कखगघ",
    "ञ": "चछजझ",
    "ण": "टठडढ",
    "न": "तथदध",
    "म": "पफबभ",
}
_NASAL_CLUSTER_RE = re.compile(
    "|".join(f"{n}{VIRAMA}(?=[{stops}](?!{NUKTA}))" for n, stops in _CLASS_NASAL.items())
)

_LOAN_NUKTA_BASES = "कखगजफझय"

# Contexts for the य-glide rule: a vowel sign, an independent vowel, or a
# consonant (+ nukta) that carries its inherent vowel (गयी, नये).
_VOWEL_CTX = f"[{DEV_VOWEL_SIGNS}{DEV_INDEP_VOWELS}{DEV_CONSONANTS}{NUKTA}]"
_YA_FINAL_RE = re.compile(f"(?<={_VOWEL_CTX})य([ीे])([{ANUSVARA}{CHANDRABINDU}]?)$")
_YA_FUTURE_RE = re.compile(f"(?<={_VOWEL_CTX})ये(?=(?:ं)?(?:गा|गी|गे)$)")

# व glide written between vowels: हुवा -> हुआ, जावो -> जाओ.
_VA_U_RE = re.compile("(?<=[ुू])वा")
_VA_O_RE = re.compile("(?<=ा)वो$")

# Number words with a common nukta-less spelling; the canonical form is the
# one written by number_to_hindi.
NUMBER_VARIANTS: dict[str, str] = {unicodedata.normalize("NFC", "हज़ार"): "हजार"}

# English-loan spelling variants with the same phones under salproj.g2p.
# Key: variant, value: canonical spelling. Each pair is checked in tests to
# give identical G2P output, so the mapping never hides a pronunciation change.
LOAN_VARIANTS: dict[str, str] = {
    unicodedata.normalize("NFC", k): unicodedata.normalize("NFC", v)
    for k, v in {
        "प्रोगराम": "प्रोग्राम",
        "टेकनोलॉजी": "टेक्नोलॉजी",
        "सिगनल": "सिग्नल",
        "मारकेट": "मार्केट",
        "पारटी": "पार्टी",
        "डिगरी": "डिग्री",
    }.items()
}


def _rule_nukta(word: str, mode: str) -> str:
    if mode == "keep":
        return word
    if mode == "strip_all":
        return word.replace(NUKTA, "")
    out = []
    for i, ch in enumerate(word):
        if ch == NUKTA and i > 0 and word[i - 1] in _LOAN_NUKTA_BASES:
            continue
        out.append(ch)
    return "".join(out)


def _rule_chandrabindu(word: str) -> str:
    return word.replace(CHANDRABINDU, ANUSVARA)


def _rule_nasal_cluster(word: str) -> str:
    return _NASAL_CLUSTER_RE.sub(ANUSVARA, word)


def _rule_final_virama(word: str) -> str:
    if len(word) > 1 and word.endswith(VIRAMA) and word[-2] in DEV_CONSONANTS + NUKTA:
        return word[:-1]
    return word


def _rule_ya_glide(word: str) -> str:
    w = _YA_FINAL_RE.sub(lambda m: {"ी": "ई", "े": "ए"}[m.group(1)] + m.group(2), word)
    return _YA_FUTURE_RE.sub("ए", w)


def _rule_loan_variant(word: str) -> str:
    return LOAN_VARIANTS.get(word, word)


def _rule_va_glide(word: str) -> str:
    return _VA_O_RE.sub("ओ", _VA_U_RE.sub("आ", word))


def _rule_number_variant(word: str) -> str:
    return NUMBER_VARIANTS.get(word, word)


def _rule_ssa(word: str) -> str:
    return word.replace("ष", "श")


def _rule_candra_o(word: str) -> str:
    return word.replace("ॉ", "ो").replace("ऑ", "ओ")


@dataclass(frozen=True)
class OrthRule:
    id: str
    description: str
    examples: tuple[tuple[str, str], ...]


ORTH_RULES: tuple[OrthRule, ...] = (
    OrthRule(
        "ORTH_NUKTA",
        "Nukta policy. 'keep': no change (default; ज़/ज is then a phonological "
        "difference). 'strip_loan': delete nukta on क ख ग ज फ झ य (loan "
        "consonants q x ɣ z f ʒ), keep ड़ ढ़ (native flaps ɽ ɽʱ). 'strip_all': "
        "delete every nukta.",
        (("ज़्यादा", "ज्यादा"), ("फ़ोन", "फोन"), ("सड़क", "सड़क (strip_loan)")),
    ),
    OrthRule(
        "ORTH_CHANDRABINDU",
        "Chandrabindu ँ -> anusvara ं. Writers use them interchangeably "
        "(standard spelling replaces ँ by ं when a vowel sign stands above the "
        "headline). The G2P treats both signs alike (one anusvara convention).",
        (("माँ", "मां"), ("आँख", "आंख"), ("गाँव", "गांव")),
    ),
    OrthRule(
        "ORTH_NASAL_CLUSTER",
        "Homorganic nasal + virama + stop/affricate (no nukta) -> anusvara + "
        "stop: ङ्+क-class, ञ्+च-class, ण्+ट-class, न्+त-class, म्+प-class. "
        "Both spellings give the same nasal consonant. Geminates (न्न, म्म) and "
        "nasal + sonorant (न्ह, न्य, म्ह) do not change.",
        (("हिन्दी", "हिंदी"), ("सम्बन्ध", "संबंध"), ("ठण्डा", "ठंडा"), ("पञ्जाब", "पंजाब")),
    ),
    OrthRule(
        "ORTH_FINAL_VIRAMA",
        "Delete a word-final virama (Sanskrit spelling). Modern Hindi deletes "
        "the final schwa anyway.",
        (("जगत्", "जगत"), ("विद्वान्", "विद्वान")),
    ),
    OrthRule(
        "ORTH_YA_GLIDE",
        "After a vowel (vowel sign, independent vowel or a consonant with its "
        "inherent vowel), word-final यी/ये (optionally nasal) -> ई/ए, and ये "
        "before the future suffix गा/गी/गे -> ए. The glide is not contrastive "
        "here (standard spelling prefers ई/ए). Word-initial ये is not changed.",
        (("गयी", "गई"), ("लिये", "लिए"), ("चाहिये", "चाहिए"), ("जायेगा", "जाएगा")),
    ),
    OrthRule(
        "ORTH_LOAN_VARIANT",
        "Curated English-loan spelling variants with identical G2P phones (see LOAN_VARIANTS).",
        (("प्रोगराम", "प्रोग्राम"), ("मारकेट", "मार्केट")),
    ),
    OrthRule(
        "ORTH_VA_GLIDE",
        "व written as a glide between vowels: ु/ू + वा -> ु/ू + आ, word-final "
        "ा + वो -> ा + ओ. दावा, रावण do not change.",
        (("हुवा", "हुआ"), ("जावो", "जाओ"), ("छुवा", "छुआ")),
    ),
    OrthRule(
        "ORTH_NUMBER_VARIANT",
        "Number words: हज़ार -> हजार (the form written by number_to_hindi), so "
        "a number written in digits and in words compare equal.",
        (("हज़ार", "हजार"),),
    ),
    OrthRule(
        "ORTH_SSA",
        "ष -> श. Standard Hindi pronounces both [ʃ] (Ohala 1983; prereg "
        "contrasts.csv: 'ʂ counts as ʃ'); the choice is spelling only.",
        (("भाषा", "भाशा"), ("विशेष", "विशेश")),
    ),
    OrthRule(
        "ORTH_CANDRA_O",
        "OFF by default (sensitivity only; changes pronunciation): candra o ॉ/ऑ -> ो/ओ.",
        (("डॉक्टर", "डोक्टर"), ("ऑफ़िस", "ओफ़िस")),
    ),
)
_RULE_IDS = tuple(r.id for r in ORTH_RULES)
# Rules applied when ``rules=None``. ORTH_CANDRA_O changes phones and is opt-in.
DEFAULT_RULE_IDS = tuple(r for r in _RULE_IDS if r != "ORTH_CANDRA_O")
# Rules that are spelling conventions only: the G2P applies them itself, so
# salproj.g2p output never depends on them (see g2p "canonicalisation").
G2P_CANONICAL_RULE_IDS = (
    "ORTH_CHANDRABINDU",
    "ORTH_NASAL_CLUSTER",
    "ORTH_FINAL_VIRAMA",
    "ORTH_YA_GLIDE",
    "ORTH_LOAN_VARIANT",
    "ORTH_VA_GLIDE",
    "ORTH_NUMBER_VARIANT",
    "ORTH_SSA",
)

_RULE_FUNCS = {
    "ORTH_CHANDRABINDU": _rule_chandrabindu,
    "ORTH_NASAL_CLUSTER": _rule_nasal_cluster,
    "ORTH_FINAL_VIRAMA": _rule_final_virama,
    "ORTH_YA_GLIDE": _rule_ya_glide,
    "ORTH_LOAN_VARIANT": _rule_loan_variant,
    "ORTH_VA_GLIDE": _rule_va_glide,
    "ORTH_NUMBER_VARIANT": _rule_number_variant,
    "ORTH_SSA": _rule_ssa,
    "ORTH_CANDRA_O": _rule_candra_o,
}


def orth_word(
    word: str, nukta: str = "keep", rules: tuple[str, ...] | None = None
) -> tuple[str, list[RuleFiring]]:
    """Apply the orthographic rules to one (minimal-normalised) word."""
    active = DEFAULT_RULE_IDS if rules is None else tuple(rules)
    fired: list[RuleFiring] = []
    w = word
    for rid in _RULE_IDS:
        if rid not in active:
            continue
        new = _rule_nukta(w, nukta) if rid == "ORTH_NUKTA" else _RULE_FUNCS[rid](w)
        if new != w:
            fired.append(RuleFiring(rid, w, new))
            w = new
    return w, fired


def normalize_orthographic(
    text: str,
    nukta: str = "keep",
    digits: str = "ascii",
    rules: tuple[str, ...] | None = None,
) -> NormResult:
    """Minimal normalisation, then the orthographic rules in ``ORTH_RULES`` order.

    ``rules`` selects a subset of rule ids (default: ``DEFAULT_RULE_IDS``,
    all rules except the opt-in ``ORTH_CANDRA_O``). ``ORTH_NUKTA`` is
    a no-op when ``nukta="keep"``. Each rule application that changes a
    word adds a :class:`RuleFiring`.
    """
    if nukta not in NUKTA_MODES:
        raise ValueError(f"nukta must be one of {NUKTA_MODES}, got {nukta!r}")
    active = DEFAULT_RULE_IDS if rules is None else tuple(rules)
    unknown = set(active) - set(_RULE_IDS)
    if unknown:
        raise ValueError(f"unknown rule ids: {sorted(unknown)}")
    base = normalize_minimal(text, digits=digits)
    fired: list[RuleFiring] = list(base.fired)
    out_words = []
    for word in base.text.split():
        w, f = orth_word(word, nukta, active)
        fired += f
        if w:
            out_words.append(w)
    return NormResult(
        text=" ".join(out_words),
        level="orthographic",
        params={"digits": digits, "nukta": nukta, "rules": active},
        fired=fired,
    )
