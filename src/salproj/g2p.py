"""Rule-based Hindi grapheme-to-phoneme conversion (Devanagari -> IPA phones).

Output phones are symbols of :mod:`salproj.hindi_phones`. The output is a
*phonemic citation form*: no allophonic detail (e.g. no [ɛ] for /ə/ next to
/ɦ/, no vowel nasalisation before nasal consonants).

Pipeline for one Devanagari word
--------------------------------
1. Exception lexicon (``EXCEPTIONS``) — whole-word lookup; flag ``exception``.
2. Segmentation into consonant (C) and vowel (V) segments. A consonant
   without a vowel sign or virama gets an *inherent schwa* (``ə``, marked).
   Nukta consonants map to ``q x ɣ z f ʒ ɽ ɽʱ``; ``ज्ञ`` is ``ɡj`` (Hindi
   pronunciation); ``ृ``/``ऋ`` is ``rɪ``; ``ॐ`` is ``oːm``.
3. Nasal signs. Chandrabindu nasalises its vowel. Anusvara after a *short*
   vowel (ə ɪ ʊ ɛ ɔ) and before a stop or affricate becomes the homorganic
   nasal consonant (m n ɳ ɲ ŋ); in every other context (after a long vowel,
   before a fricative, sonorant, vowel or word end) it nasalises the vowel.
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

Unknown characters raise :class:`G2PError` (no silent fallback).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from salproj import hindi_phones as hp
from salproj.normalize import ZERO_WIDTH, _digits_to_words

__all__ = [
    "ENGLISH_LEXICON",
    "EXCEPTIONS",
    "G2PError",
    "G2PResult",
    "g2p_text",
    "g2p_word",
    "phones_of",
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
    "श": "ʃ", "ष": "ʂ", "स": "s", "ह": "ɦ",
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

SHORT_VOWELS = {"ə", "ɪ", "ʊ", "ɛ", "ɔ"}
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


def _segment(word: str) -> list[_Seg]:
    segs: list[_Seg] = []
    i, n = 0, len(word)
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
                    if ch not in NUKTA_CONS:
                        raise G2PError(f"unsupported nukta consonant {ch}{NUKTA} in {word!r}")
                    phone = NUKTA_CONS[ch]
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
                raise G2PError(f"nasal sign without a vowel in {word!r}")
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
        else:
            raise G2PError(f"unsupported character U+{ord(ch):04X} {ch!r} in {word!r}")
    return segs


def _resolve_nasals(segs: list[_Seg]) -> list[_Seg]:
    out: list[_Seg] = []
    for k, s in enumerate(segs):
        out.append(s)
        if s.kind != "V" or s.nasal is None:
            continue
        if s.nasal == "anusvara" and s.phone in SHORT_VOWELS:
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


def _devanagari_phones(word: str) -> tuple[tuple[str, ...], set[str]]:
    flags: set[str] = set()
    segs = _resolve_nasals(_segment(word))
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
    if n_vowels > 1 and phones and phones[-1] in FINAL_LENGTHENING:
        phones[-1] = FINAL_LENGTHENING[phones[-1]]
        flags.add("final_vowel_lengthened")
    if any(p in hp.LOAN_PHONES and hp.is_consonant(p) for p in phones):
        flags.add("nukta")
    return tuple(phones), flags


# ---------------------------------------------------------------------------
# Latin-script (code-mixed English) fallback
# ---------------------------------------------------------------------------
_ENGLISH_RAW = {
    "the": "d̪ ə", "a": "ə", "an": "ɛ n", "and": "ɛː n ɖ", "of": "ɔ f", "to": "ʈ uː",
    "in": "ɪ n", "is": "ɪ z", "it": "ɪ ʈ", "on": "ɔ n", "for": "f ɔ r", "you": "j uː",
    "yes": "j eː s", "no": "n oː", "ok": "oː k eː", "okay": "oː k eː",
    "please": "p l iː z", "thank": "t̪ʰ ɛː ŋ k", "thanks": "t̪ʰ ɛː ŋ k s",
    "sorry": "s ɔ r iː", "sir": "s ə r", "madam": "m ɛː ɖ ə m",
    "school": "s k uː l", "college": "k ɔ l eː dʒ", "bank": "b ɛː ŋ k",
    "phone": "f oː n", "mobile": "m oː b aː ɪ l", "computer": "k ə m p j uː ʈ ə r",
    "office": "ɔ f ɪ s", "doctor": "ɖ ɔ k ʈ ə r", "station": "s ʈ eː ʃ ə n",
    "bus": "b ə s", "train": "ʈ r eː n", "ticket": "ʈ ɪ k ə ʈ", "hotel": "ɦ oː ʈ ə l",
    "police": "p ʊ l ɪ s", "car": "k aː r", "internet": "ɪ n ʈ ə r n eː ʈ",
    "online": "ɔ n l aː ɪ n", "time": "ʈ aː ɪ m", "number": "n ə m b ə r",
    "india": "ɪ n ɖ ɪ j aː", "government": "ɡ ə ʋ ə r n m eː n ʈ",
    "company": "k ə m p ə n iː", "job": "dʒ ɔ b", "class": "k l aː s",
    "teacher": "ʈ iː tʃ ə r", "market": "m aː r k eː ʈ", "road": "r oː ɖ",
    "city": "s ɪ ʈ iː", "village": "ʋ ɪ l eː dʒ", "money": "m ə n iː",
    "family": "f ɛː m ɪ l iː", "friend": "f r eː n ɖ", "english": "ɪ ŋ ɡ l ɪ ʃ",
    "hindi": "ɦ ɪ n d̪ iː", "tv": "ʈ iː ʋ iː", "app": "ɛː p", "video": "ʋ iː ɖ ɪ j oː",
}  # fmt: skip
ENGLISH_LEXICON: dict[str, tuple[str, ...]] = {
    k: tuple(hp.canon(p) for p in v.split()) for k, v in _ENGLISH_RAW.items()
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
        return ENGLISH_LEXICON[w], {"code_mixed", "latin_lexicon"}
    if not re.fullmatch(r"[a-z']+", w):
        raise G2PError(f"unsupported Latin token {word!r}")
    w = w.replace("'", "")
    w = re.sub(r"(.)\1", r"\1", w)  # collapse double letters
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
                break
    return tuple(out), {"code_mixed", "latin_rules"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _script_runs(word: str) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for ch in word:
        if "ऀ" <= ch <= "ॿ":
            s = "deva"
        elif ch.isascii() and ch.isalpha() or ch == "'":
            s = "latin"
        elif ch.isdigit():
            s = "digit"
        elif ch in ZERO_WIDTH:
            continue
        else:
            raise G2PError(f"unsupported character U+{ord(ch):04X} {ch!r} in {word!r}")
        if runs and runs[-1][0] == s:
            runs[-1] = (s, runs[-1][1] + ch)
        else:
            runs.append((s, ch))
    return runs


@lru_cache(maxsize=200_000)
def g2p_word(word: str, use_exceptions: bool = True) -> G2PResult:
    """Convert one word (no spaces) to phones.

    Raises :class:`G2PError` on unsupported characters or empty input.
    """
    w = unicodedata.normalize("NFC", word)
    w = "".join(ch for ch in w if ch not in ZERO_WIDTH)
    if not w or any(ch.isspace() for ch in w):
        raise G2PError(f"g2p_word expects one non-empty word, got {word!r}")
    if use_exceptions and w in EXCEPTIONS:
        return G2PResult(word, EXCEPTIONS[w], frozenset({"exception"}))
    runs = _script_runs(w)
    phones: list[str] = []
    flags: set[str] = set()
    if len({s for s, _ in runs}) > 1:
        flags.add("mixed_script")
    for script, chunk in runs:
        if script == "deva":
            ph, fl = _devanagari_phones(chunk)
        elif script == "latin":
            ph, fl = _latin_phones(chunk)
        else:
            ph, fl = [], {"numeral"}
            for nw in _digits_to_words(chunk).split():
                sub = g2p_word(nw, use_exceptions)
                ph = [*ph, *sub.phones]
        phones += ph
        flags |= fl
    hp.validate(phones)
    return G2PResult(word, tuple(phones), frozenset(flags))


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


for _table in (EXCEPTIONS, ENGLISH_LEXICON):
    for _phones in _table.values():
        hp.validate(list(_phones))
