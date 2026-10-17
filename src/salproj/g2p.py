"""Rule-based Hindi grapheme-to-phoneme conversion (Devanagari -> IPA phones).

Output phones are symbols of :mod:`salproj.hindi_phones`. The output is a
*phonemic citation form*: no allophonic detail (e.g. no [ɛ] for /ə/ next to
/ɦ/, no vowel nasalisation before nasal consonants).

Pipeline for one Devanagari word
--------------------------------
0. Spelling canonicalisation: the orthographic rules in
   :data:`salproj.normalize.G2P_CANONICAL_RULE_IDS` are applied first, so the
   output never depends on those spelling conventions (हिन्दी = हिंदी,
   गयी = गई, हुवा = हुआ, हज़ार = हजार).
1. Exception lexicon (``EXCEPTIONS``) — whole-word lookup; flag ``exception``
   plus the flags the rules would give (``schwa_deleted`` when the listed form
   has fewer schwas than the underlying form).
2. Segmentation into consonant (C) and vowel (V) segments. A consonant
   without a vowel sign or virama gets an *inherent schwa* (``ə``, marked).
   Nukta consonants map to ``q x ɣ z f ʒ ɽ ɽʱ``; ``ज्ञ`` is ``ɡj`` (Hindi
   pronunciation); ``ृ``/``ऋ`` is ``rɪ``; ``ॐ`` is ``oːm``; ``ष`` is ``ʃ``
   (standard Hindi, Ohala 1983; flag ``ssa``).
3. Nasal signs: ONE convention for anusvara and chandrabindu. Before a stop
   or affricate (any preceding vowel) the sign is the homorganic nasal
   consonant (m n ɳ ɲ ŋ) and the vowel stays oral (दांत /d̪aːnt̪/, चाँद
   /tʃaːnd̪/, हिंदी /ɦɪnd̪iː/). Everywhere else (before a fricative, sonorant,
   vowel or at word end) it nasalises the vowel (हंस /ɦə̃s/, में /mẽː/).
4. Schwa deletion (Ohala 1983; algorithm of Narasimhan, Sproat & Kiraz
   2004, without their morphological analyser):

   a. Word-final inherent schwa is deleted, except (i) in a word with only
      one vowel (``न``), (ii) after a consonant cluster that ends in
      ``j r l`` (``सत्य`` /sət̪jə/, ``मित्र`` /mɪt̪rə/; Narasimhan et al.'s
      cluster condition, restricted to the clusters Wiktionary marks with an
      optional final schwa).
   b. Scanning right to left, an inherent, oral schwa is deleted in the
      context V C _ C V (Ohala's rule). Because the scan goes right to left
      and deletion of a schwa creates a CC sequence, the next schwa to the
      left is protected; this gives the alternating pattern of
      Narasimhan et al. (``समझना`` /səmədʒʱnaː/, ``कमला`` /kəmlaː/).

   Compounds and suffixed forms with a morpheme boundary are the main
   known source of errors (``राजमहल``); the exception lexicon covers a few.
5. Visarga: word-final ``ः`` -> ``ɦ``; word-medial ``ः`` is dropped
   (``दुःख`` /d̪ʊkʰ/).
6. Word-final short ``ɪ ʊ`` become ``iː uː`` in words with more than one
   vowel (``व्यक्ति`` /ʋjəkt̪iː/, ``किंतु``); monosyllables keep them (``कि``).

Latin-script tokens (code-mixed English) use ``ENGLISH_LEXICON`` and then a
small documented letter-rule transliteration; flag ``code_mixed`` and
``latin_lexicon`` or ``latin_rules``. Digit strings are spelled with
:func:`salproj.normalize.number_to_hindi`; flag ``numeral``.

Strict mode (default) raises :class:`G2PError` on unknown characters or
malformed sequences. ``strict=False`` never raises: it repairs or skips what
it cannot read (stray vowel sign -> independent vowel, stray nasal sign or
virama -> skipped, unsupported nukta -> base consonant, accented Latin ->
ASCII letters, other scripts and non-ASCII digits -> skipped) and sets the
flag ``malformed``. The phones may then be empty.

``underlying=True`` returns the form before schwa deletion and final vowel
lengthening (no exceptions): every inherent schwa is kept. The tagger uses
it to see a final vowel added by the speaker (बस -> बसु) as one change.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from salproj import hindi_phones as hp
from salproj.normalize import G2P_CANONICAL_RULE_IDS, ZERO_WIDTH, _digits_to_words, orth_word

__all__ = [
    "ENGLISH_LEXICON",
    "EXCEPTIONS",
    "G2PError",
    "G2PResult",
    "g2p_text",
    "g2p_word",
    "phones_of",
    "safe_g2p",
    "safe_phones_of",
]


class G2PError(ValueError):
    """Raised for characters the G2P cannot convert."""


@dataclass(frozen=True)
class G2PResult:
    word: str
    phones: tuple[str, ...]
    flags: frozenset[str] = field(default_factory=frozenset)

    @property
    def ipa(self) -> str:
        return "".join(self.phones)

    @property
    def code_mixed(self) -> bool:
        return "code_mixed" in self.flags


# ---------------------------------------------------------------------------
# Grapheme tables
# ---------------------------------------------------------------------------
NUKTA = "़"
VIRAMA = "्"
ANUSVARA = "ं"
CHANDRABINDU = "ँ"
VISARGA = "ः"
AVAGRAHA = "ऽ"
OM = "ॐ"

CONS = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n", "ऩ": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "ऴ": "l", "व": "ʋ",
    "श": "ʃ", "ष": "ʃ", "स": "s", "ह": "ɦ",
}  # fmt: skip
NUKTA_CONS = {
    "क": "q", "ख": "x", "ग": "ɣ", "ज": "z", "ड": "ɽ", "ढ": "ɽʱ",
    "फ": "f", "झ": "ʒ", "य": "j",
}  # fmt: skip
VOWEL_SIGNS = {
    "ा": ["aː"], "ि": ["ɪ"], "ी": ["iː"], "ु": ["ʊ"], "ू": ["uː"],
    "ृ": ["r", "ɪ"], "ॄ": ["r", "iː"], "ॢ": ["l", "ɪ"],
    "े": ["eː"], "ै": ["ɛː"], "ो": ["oː"], "ौ": ["ɔː"],
    "ॅ": ["ɛ"], "ॉ": ["ɔ"], "ॆ": ["eː"], "ॊ": ["oː"],
}  # fmt: skip
INDEP_VOWELS = {
    "अ": ["ə"], "आ": ["aː"], "इ": ["ɪ"], "ई": ["iː"], "उ": ["ʊ"], "ऊ": ["uː"],
    "ऋ": ["r", "ɪ"], "ॠ": ["r", "iː"], "ऌ": ["l", "ɪ"],
    "ए": ["eː"], "ऐ": ["ɛː"], "ओ": ["oː"], "औ": ["ɔː"],
    "ऍ": ["ɛ"], "ऑ": ["ɔ"], "ऎ": ["eː"], "ऒ": ["oː"], "ऄ": ["ə"],
}  # fmt: skip

HOMORGANIC_NASAL = {
    "bilabial": "m", "labiodental": "m", "dental": "n", "alveolar": "n",
    "retroflex": "ɳ", "postalveolar": "ɲ", "palatal": "ɲ", "velar": "ŋ", "uvular": "ŋ",
}  # fmt: skip
FINAL_SCHWA_KEEP_AFTER = {"j", "r", "l"}
FINAL_LENGTHENING = {
    "ɪ": "iː",
    "ʊ": "uː",
    hp.nasalize("ɪ"): hp.nasalize("iː"),
    hp.nasalize("ʊ"): hp.nasalize("uː"),
}

# Whole-word exceptions (Devanagari, NFC) -> space-separated phones.
# Only general-knowledge items; none was taken from the gold test split.
_EXCEPTIONS_RAW = {
    # schwa-deletion failures across a morpheme boundary
    "राजमहल": "r aː dʒ m ə ɦ ə l",
    "जनमत": "dʒ ə n m ə t̪",
    "धनवान": "d̪ʱ ə n ʋ aː n",
    "दोपहर": "d̪ oː p ə ɦ ə r",  # दो + पहर
    # lexicalised pronunciations
    "सिंह": "s ɪ ŋ ɡʱ",
    "मुँह": "m ũː ɦ",
    "मुंह": "m ũː ɦ",
    # ज्ञ alone
    "ज्ञ": "ɡ j ə",
    # single-letter words with explicit schwa
    "व": "ʋ ə",
}
EXCEPTIONS: dict[str, tuple[str, ...]] = {
    unicodedata.normalize("NFC", k): tuple(hp.canon(p) for p in v.split())
    for k, v in _EXCEPTIONS_RAW.items()
}


@dataclass
class _Seg:
    kind: str  # "C", "V", "VISARGA"
    phone: str
    inherent: bool = False
    nasal: str | None = None  # "anusvara" | "chandrabindu"
    deleted: bool = False


def _segment(word: str, strict: bool = True, bad: list | None = None) -> list[_Seg]:
    """Split a Devanagari word into segments. In lenient mode problems are
    repaired or skipped and recorded in ``bad``."""
    segs: list[_Seg] = []
    i, n = 0, len(word)

    def fail(msg: str) -> None:
        if strict:
            raise G2PError(msg)
        if bad is not None:
            bad.append(msg)

    while i < n:
        ch = word[i]
        if ch in CONS:
            if ch == "ज" and word[i + 1 : i + 3] == VIRAMA + "ञ":
                segs += [_Seg("C", "ɡ"), _Seg("C", "j")]
                i += 3
            else:
                phone = CONS[ch]
                i += 1
                if i < n and word[i] == NUKTA:
                    if ch in NUKTA_CONS:
                        phone = NUKTA_CONS[ch]
                    else:
                        fail(f"unsupported nukta consonant {ch}{NUKTA} in {word!r}")
                    i += 1
                segs.append(_Seg("C", phone))
            # vowel after the consonant
            if i < n and word[i] == VIRAMA:
                i += 1
            elif i < n and word[i] in VOWEL_SIGNS:
                ph = VOWEL_SIGNS[word[i]]
                segs += [_Seg("C", p) if hp.is_consonant(p) else _Seg("V", p) for p in ph]
                i += 1
            else:
                segs.append(_Seg("V", "ə", inherent=True))
        elif ch in INDEP_VOWELS:
            ph = INDEP_VOWELS[ch]
            segs += [_Seg("C", p) if hp.is_consonant(p) else _Seg("V", p) for p in ph]
            i += 1
        elif ch in (ANUSVARA, CHANDRABINDU):
            if not segs or segs[-1].kind != "V":
                fail(f"nasal sign without a vowel in {word!r}")
            else:
                segs[-1].nasal = "anusvara" if ch == ANUSVARA else "chandrabindu"
            i += 1
        elif ch == VISARGA:
            if segs and segs[-1].kind == "V":
                segs[-1].inherent = False  # the schwa before visarga is pronounced
            segs.append(_Seg("VISARGA", "ɦ"))
            i += 1
        elif ch == OM:
            segs += [_Seg("V", "oː"), _Seg("C", "m")]
            i += 1
        elif ch == AVAGRAHA or ch in ZERO_WIDTH:
            i += 1
        elif ch in VOWEL_SIGNS:
            # a vowel sign not attached to a consonant (e.g. कोी, bare ा)
            fail(f"vowel sign U+{ord(ch):04X} without a consonant in {word!r}")
            ph = VOWEL_SIGNS[ch]
            segs += [_Seg("C", p) if hp.is_consonant(p) else _Seg("V", p) for p in ph]
            i += 1
        else:
            fail(f"unsupported character U+{ord(ch):04X} {ch!r} in {word!r}")
            i += 1
    return segs


def _resolve_nasals(segs: list[_Seg]) -> list[_Seg]:
    out: list[_Seg] = []
    for k, s in enumerate(segs):
        out.append(s)
        if s.kind != "V" or s.nasal is None:
            continue
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        if nxt is not None and nxt.kind == "C":
            f = hp.features(nxt.phone)
            if f.manner in ("stop", "affricate"):
                s.nasal = None
                out.append(_Seg("C", HOMORGANIC_NASAL[f.place]))
                continue
        s.phone = hp.nasalize(s.phone)
    return out


def _delete_schwas(segs: list[_Seg]) -> set[str]:
    """Apply schwa deletion in place (sets ``deleted``). Returns flags."""
    flags: set[str] = set()
    idx = [k for k, s in enumerate(segs) if s.kind in ("C", "V")]
    cv = [segs[k] for k in idx]

    def is_v(j: int) -> bool:
        return 0 <= j < len(cv) and cv[j].kind == "V" and not cv[j].deleted

    def is_c(j: int) -> bool:
        return 0 <= j < len(cv) and cv[j].kind == "C"

    def deletable(j: int) -> bool:
        s = cv[j]
        return s.kind == "V" and s.inherent and s.phone == "ə" and not s.deleted

    n_vowels = sum(1 for s in cv if s.kind == "V")
    # (a) word-final schwa
    last = len(cv) - 1
    if last >= 1 and deletable(last) and is_c(last - 1):
        cluster = is_c(last - 2)
        if n_vowels == 1 or cluster and cv[last - 1].phone in FINAL_SCHWA_KEEP_AFTER:
            flags.add("final_schwa_kept")
        else:
            cv[last].deleted = True
            flags.add("schwa_deleted")
    # (b) medial schwas, right to left: V C _ C V
    for j in range(last - 1, 1, -1):
        if not deletable(j):
            continue
        if is_c(j - 1) and is_v(j - 2) and is_c(j + 1) and _next_vowel_after(cv, j + 1):
            cv[j].deleted = True
            flags.add("schwa_deleted")
    return flags


def _next_vowel_after(cv: list[_Seg], j: int) -> bool:
    """True if the first non-deleted segment after index ``j`` is a vowel."""
    k = j + 1
    while k < len(cv) and cv[k].deleted:
        k += 1
    return k < len(cv) and cv[k].kind == "V"


def _devanagari_phones(
    word: str, strict: bool = True, underlying: bool = False
) -> tuple[tuple[str, ...], set[str]]:
    flags: set[str] = set()
    bad: list[str] = []
    segs = _resolve_nasals(_segment(word, strict, bad))
    if bad:
        flags.add("malformed")
    if not underlying:
        flags |= _delete_schwas(segs)
    phones: list[str] = []
    for k, s in enumerate(segs):
        if s.deleted:
            continue
        if s.kind == "VISARGA":
            flags.add("visarga")
            rest = [t for t in segs[k + 1 :] if not t.deleted]
            if not rest:
                phones.append("ɦ")
            continue
        phones.append(s.phone)
    # word-final short high vowels are long in polysyllabic words (व्यक्ति, किंतु)
    n_vowels = sum(1 for p in phones if hp.is_vowel(p))
    if not underlying and n_vowels > 1 and phones and phones[-1] in FINAL_LENGTHENING:
        phones[-1] = FINAL_LENGTHENING[phones[-1]]
        flags.add("final_vowel_lengthened")
    if any(p in hp.LOAN_PHONES and hp.is_consonant(p) for p in phones):
        flags.add("nukta")
    return tuple(phones), flags


# ---------------------------------------------------------------------------
# Latin-script (code-mixed English) fallback
# ---------------------------------------------------------------------------
# Common English words -> their usual Hindi (Devanagari) spelling. The phones
# come from the Devanagari G2P, so a Latin token and its Devanagari spelling
# always get the same phones. Loans are spelled without nukta, as in most
# Hindi text (फोन, प्लीज); the nukta question is handled by ORTH_NUKTA.
_ENGLISH_DEVA = {
    "the": "द", "a": "अ", "an": "ऐन", "and": "ऐंड", "of": "ऑफ", "to": "टू",
    "in": "इन", "is": "इज", "it": "इट", "on": "ऑन", "for": "फॉर", "you": "यू",
    "yes": "यस", "no": "नो", "ok": "ओके", "okay": "ओके", "please": "प्लीज",
    "thank": "थैंक", "thanks": "थैंक्स", "sorry": "सॉरी", "sir": "सर", "madam": "मैडम",
    "school": "स्कूल", "college": "कॉलेज", "bank": "बैंक", "phone": "फोन",
    "mobile": "मोबाइल", "computer": "कंप्यूटर", "office": "ऑफिस", "doctor": "डॉक्टर",
    "station": "स्टेशन", "bus": "बस", "train": "ट्रेन", "ticket": "टिकट",
    "hotel": "होटल", "police": "पुलिस", "car": "कार", "internet": "इंटरनेट",
    "online": "ऑनलाइन", "time": "टाइम", "number": "नंबर", "india": "इंडिया",
    "government": "गवर्नमेंट", "company": "कंपनी", "job": "जॉब", "class": "क्लास",
    "teacher": "टीचर", "market": "मार्केट", "road": "रोड", "city": "सिटी",
    "village": "विलेज", "money": "मनी", "family": "फैमिली", "friend": "फ्रेंड",
    "english": "इंग्लिश", "hindi": "हिंदी", "tv": "टीवी", "app": "ऐप",
    "video": "वीडियो",
}  # fmt: skip
ENGLISH_LEXICON: dict[str, str] = {
    k: unicodedata.normalize("NFC", v) for k, v in _ENGLISH_DEVA.items()
}

# Ordered letter rules (Indian-English-like approximation). Longest match first.
_LATIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("tion", ("ʃ", "ə", "n")), ("sion", ("ʒ", "ə", "n")),
    ("sh", ("ʃ",)), ("ch", ("tʃ",)), ("th", ("t̪ʰ",)), ("ph", ("f",)), ("ck", ("k",)),
    ("ng", ("ŋ",)), ("qu", ("k", "ʋ")), ("kh", ("x",)), ("gh", ("ɡ",)),
    ("ee", ("iː",)), ("ea", ("iː",)), ("oo", ("uː",)), ("oa", ("oː",)),
    ("ai", ("eː",)), ("ay", ("eː",)), ("ou", ("aː", "ʊ")), ("ow", ("aː", "ʊ")),
    ("au", ("ɔ",)), ("oi", ("ɔ", "ɪ")), ("oy", ("ɔ", "ɪ")),
    ("a", ("ɛ",)), ("e", ("eː",)), ("i", ("ɪ",)), ("o", ("ɔ",)), ("u", ("ə",)),
    ("b", ("b",)), ("c", ("k",)), ("d", ("ɖ",)), ("f", ("f",)), ("g", ("ɡ",)),
    ("h", ("ɦ",)), ("j", ("dʒ",)), ("k", ("k",)), ("l", ("l",)), ("m", ("m",)),
    ("n", ("n",)), ("p", ("p",)), ("q", ("k",)), ("r", ("r",)), ("s", ("s",)),
    ("t", ("ʈ",)), ("v", ("ʋ",)), ("w", ("ʋ",)), ("x", ("k", "s")), ("y", ("j",)),
    ("z", ("z",)),
]  # fmt: skip


def _latin_phones(word: str) -> tuple[tuple[str, ...], set[str]]:
    w = word.lower()
    if w in ENGLISH_LEXICON:
        ph, fl = _devanagari_phones(ENGLISH_LEXICON[w])
        return ph, fl | {"code_mixed", "latin_lexicon"}
    if not re.fullmatch(r"[a-z']+", w):
        raise G2PError(f"unsupported Latin token {word!r}")
    w = w.replace("'", "")
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]  # silent final e
    out: list[str] = []
    i = 0
    while i < len(w):
        if w[i] == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
            out.append("s")
            i += 1
            continue
        if w[i] == "y" and i > 0:
            out.append("iː" if i == len(w) - 1 else "ɪ")
            i += 1
            continue
        for g, ph in _LATIN_RULES:
            if w.startswith(g, i):
                out += ph
                i += len(g)
                # a doubled consonant letter is one phone (ll, tt, ss)
                if len(g) == 1 and g not in "aeiou" and i < len(w) and w[i] == g:
                    i += 1
                break
    return tuple(out), {"code_mixed", "latin_rules"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _script_runs(word: str, strict: bool = True, bad: list | None = None) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for ch in word:
        if "\u0900" <= ch <= "\u097f":
            s = "deva"
        elif ch.isascii() and ch.isalpha() or ch == "'":
            s = "latin"
        elif ch in "0123456789":
            s = "digit"
        elif ch in ZERO_WIDTH:
            continue
        else:
            msg = f"unsupported character U+{ord(ch):04X} {ch!r} in {word!r}"
            if strict:
                raise G2PError(msg)
            bad.append(msg)
            # accented Latin letter -> its ASCII base letter; anything else is skipped
            base = unicodedata.normalize("NFKD", ch)[0]
            if not (base.isascii() and base.isalpha()):
                runs.append(("skip", ""))  # a skipped character ends the run (2.5 -> 2, 5)
                continue
            ch, s = base.lower(), "latin"
        if runs and runs[-1][0] == s:
            runs[-1] = (s, runs[-1][1] + ch)
        else:
            runs.append((s, ch))
    return runs


def _schwa_count(phones: tuple[str, ...]) -> int:
    return sum(1 for p in phones if p == "ə")


@lru_cache(maxsize=200_000)
def g2p_word(
    word: str,
    use_exceptions: bool = True,
    strict: bool = True,
    underlying: bool = False,
    canonicalize: bool = True,
) -> G2PResult:
    """Convert one word (no spaces) to phones.

    ``strict=True`` raises :class:`G2PError` on unsupported characters,
    malformed sequences or empty input; ``strict=False`` never raises and
    flags ``malformed`` instead. ``underlying=True`` skips schwa deletion,
    final lengthening and the exception lexicon. ``canonicalize=False``
    skips step 0 (used in tests to check which spelling rules are
    pronunciation-neutral without help).
    """
    w = unicodedata.normalize("NFC", word)
    w = "".join(ch for ch in w if ch not in ZERO_WIDTH)
    if not w or any(ch.isspace() for ch in w):
        if strict:
            raise G2PError(f"g2p_word expects one non-empty word, got {word!r}")
        return G2PResult(word, (), frozenset({"malformed"}))
    ssa = {"ssa"} if "ष" in w else set()
    if canonicalize:
        w, _ = orth_word(w, "keep", G2P_CANONICAL_RULE_IDS)
    if use_exceptions and not underlying and w in EXCEPTIONS:
        flags = {"exception"} | ssa
        under = g2p_word(w, use_exceptions=False, strict=strict, underlying=True)
        if _schwa_count(under.phones) > _schwa_count(EXCEPTIONS[w]):
            flags.add("schwa_deleted")
        return G2PResult(word, EXCEPTIONS[w], frozenset(flags))
    bad: list[str] = []
    runs = _script_runs(w, strict, bad)
    phones: list[str] = []
    flags: set[str] = set(ssa)
    if bad:
        flags.add("malformed")
    if len({s for s, _ in runs if s != "skip"}) > 1:
        flags.add("mixed_script")
    for script, chunk in runs:
        if script == "skip":
            continue
        if script == "deva":
            ph, fl = _devanagari_phones(chunk, strict, underlying)
        elif script == "latin":
            try:
                ph, fl = _latin_phones(chunk)
            except G2PError:
                if strict:
                    raise
                ph, fl = (), {"malformed", "code_mixed"}
        else:
            ph, fl = [], {"numeral"}
            for nw in _digits_to_words(chunk).split():
                sub = g2p_word(nw, use_exceptions, strict, underlying)
                ph = [*ph, *sub.phones]
                fl |= sub.flags
        phones += ph
        flags |= fl
    hp.validate(phones)
    return G2PResult(word, tuple(phones), frozenset(flags))


def safe_g2p(word: str) -> G2PResult:
    """Lenient G2P: never raises; problems give the flag ``malformed``."""
    return g2p_word(word, strict=False)


def safe_phones_of(word: str) -> tuple[str, ...]:
    return safe_g2p(word).phones


def g2p_text(text: str, use_exceptions: bool = True) -> list[G2PResult]:
    """G2P for each whitespace-separated word (apply normalisation first)."""
    return [g2p_word(w, use_exceptions) for w in text.split()]


def phones_of(word: str) -> tuple[str, ...]:
    """Shortcut: phones of one word."""
    return g2p_word(word).phones


# ---------------------------------------------------------------------------
# Evaluation against the gold set (tests/fixtures/g2p_gold.tsv)
# ---------------------------------------------------------------------------
def _levenshtein(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load_gold(path: str) -> list[dict]:
    """Read the gold TSV. ``variants`` is a list of phone tuples."""
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    header = lines[0].rstrip("\n").split("\t")
    for ln in lines[1:]:
        rec = dict(zip(header, ln.rstrip("\n").split("\t")))
        rec["variants"] = [tuple(v.split()) for v in rec["phones"].split(" | ")]
        rows.append(rec)
    return rows


def evaluate(path: str, split: str | None = None, use_exceptions: bool = True) -> dict:
    """Phone error rate and word accuracy against the gold set.

    For each word the gold variant closest to the G2P output is used.
    PER = sum of unit-cost edit distances / sum of gold lengths.
    """
    rows = [r for r in load_gold(path) if split is None or r["split"] == split]
    errs = total = correct = 0
    by_cat: dict[str, list[int]] = {}
    failures = []
    for r in rows:
        hyp = g2p_word(r["word"], use_exceptions).phones
        best = min(r["variants"], key=lambda v: (_levenshtein(v, hyp), len(v)))
        e = _levenshtein(best, hyp)
        errs += e
        total += len(best)
        correct += e == 0
        c = by_cat.setdefault(r["category"], [0, 0, 0, 0])
        c[0] += e
        c[1] += len(best)
        c[2] += e == 0
        c[3] += 1
        if e:
            failures.append((r["word"], " ".join(best), " ".join(hyp)))
    return {
        "n_words": len(rows),
        "per": errs / total if total else float("nan"),
        "word_acc": correct / len(rows) if rows else float("nan"),
        "by_category": {
            k: {"n": v[3], "per": v[0] / v[1], "word_acc": v[2] / v[3]}
            for k, v in sorted(by_cat.items())
        },
        "failures": failures,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Evaluate the G2P on the gold set.")
    ap.add_argument("gold", nargs="?", default="tests/fixtures/g2p_gold.tsv")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--failures", action="store_true")
    a = ap.parse_args()
    res = evaluate(a.gold, a.split)
    print(
        f"split={a.split or 'all'} n={res['n_words']} PER={res['per']:.4f} "
        f"word_acc={res['word_acc']:.4f}"
    )
    for k, v in res["by_category"].items():
        print(f"  {k:14s} n={v['n']:3d} PER={v['per']:.4f} word_acc={v['word_acc']:.4f}")
    if a.failures:
        for w, g, h in res["failures"]:
            print(f"  FAIL {w}\tgold /{g}/\tg2p /{h}/")


for _phones in EXCEPTIONS.values():
    hp.validate(list(_phones))
