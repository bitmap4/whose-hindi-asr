"""Speakers, L_s codings and covariates (prereg §4, §5.1, §7, §8).

Nothing here reads ASR output.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import phonology as ph
from salproj.analysis import CANDIDATES, NATIVE_L1
from salproj.analysis.provenance import ROOT

PREREG = ROOT / "prereg"
SPEAKERS = ROOT / "results" / "speakers.csv"

# belt (prereg §5.1): UP, MP, BR, JH, RJ, HR, DL, CG, UK, HP, CH
BELT_STATES = frozenset({
    "Uttar Pradesh", "Madhya Pradesh", "Bihar", "Jharkhand", "Rajasthan", "Haryana", "Delhi",
    "Chhattisgarh", "Uttarakhand", "Himachal Pradesh", "Chandigarh"})
# H2 regions (prereg §7)
REGIONS = {
    "North": ("Jammu Kashmir", "Jammu and Kashmir", "Himachal Pradesh", "Punjab", "Haryana", "Delhi",
              "Uttarakhand", "Uttar Pradesh", "Rajasthan", "Chandigarh"),
    "Central": ("Madhya Pradesh", "Chhattisgarh"),
    "East": ("Bihar", "Jharkhand", "West Bengal", "Odisha"),
    "Northeast": ("Assam", "Arunachal Pradesh", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
                  "Sikkim", "Tripura"),
    "West": ("Gujarat", "Maharashtra", "Goa", "Dadra and Nagar Haveli and Daman and Diu"),
    "South": ("Karnataka", "Kerala", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Puducherry"),
}
STATE_REGION = {s: r for r, ss in REGIONS.items() for s in ss}

# H3 groups (prereg §8): G' = no arbitrary gender on inanimate nouns
H3_NO_GENDER = ("asm", "ben", "ory", "brx")
H3_SEMANTIC = ("tam", "tel", "kan", "mal")

# R5 duplicate-source check (docs/phonology.md): drop these inventory ids
DUPLICATE_SOURCE_INVENTORIES = ("250", "1714", "2437")
R5_RULES = ("mech_primary", "union", "best_source", "ra_only", "threshold_ge", "old_rule",
            "dup_dropped")

EXCL_FLAGS = frozenset({"code_mixed", "latin_lexicon", "latin_rules", "numeral", "mixed_script",
                        "malformed"})
DEVANAGARI_WORD = re.compile(r"[ऀ-ॿ]+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def read_csv(path: Path) -> pd.DataFrame:
    return ph.read_commented_csv(Path(path))


# ---------------------------------------------------------------------------
# speakers
# ---------------------------------------------------------------------------
def speakers(path: Path = SPEAKERS) -> pd.DataFrame:
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    belt = s.state.isin(BELT_STATES).astype(int)
    if "belt" in s and not (s.belt.astype(int) == belt).all():  # W1 column (salproj.data)
        raise ValueError("speakers.csv belt differs from the prereg §5.1 state list")
    s["belt"] = belt
    s["native"] = (s.l1_iso == NATIVE_L1).astype(int)
    missing = sorted(set(s.state) - set(STATE_REGION))
    if missing:
        raise ValueError(f"states without an H2 region: {missing}")
    s["state_region"] = s.state.map(STATE_REGION)
    return s.reset_index(drop=True)


def l1_regions(spk: pd.DataFrame) -> dict[str, str]:
    """Region of each L1 = the zone with the most speakers of the L1 (prereg §7)."""
    out = {}
    for l1, g in spk.groupby("l1_iso"):
        c = g.state_region.value_counts()
        if len(c) > 1 and c.iloc[0] == c.iloc[1]:
            raise ValueError(f"region tie for {l1}: {dict(c)}")
        out[l1] = c.index[0]
    return out


# ---------------------------------------------------------------------------
# L_s codings
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def predictions() -> pd.DataFrame:
    return read_csv(PREREG / "predictions.csv")


def _status(x: float) -> str:
    return ph.status(float(x))


def _dup_dropped(per_inv: str, fallback: str) -> str:
    if not per_inv:
        return fallback
    vals = [float(v) for k, v in (p.split(":") for p in per_inv.split(";"))
            if k not in DUPLICATE_SOURCE_INVENTORIES]
    return _status(float(np.mean(vals))) if vals else "undefined"


def status_table() -> pd.DataFrame:
    """One row per (l1, contrast): every coding the analysis uses.

    Columns: ``status`` (primary), ``graded`` (R4), ``<rule>`` for each R5 rule
    (mechanical, no overrides; lack / have / tie / undefined).
    """
    p = predictions()
    rows = []
    for r in p.itertuples():
        d = {"l1": r.l1_code, "contrast": r.contrast, "status": r.status,
             "graded": float(r.graded), "confirmatory": int(r.confirmatory)}
        d["mech_primary"] = _status(r.derived_graded)
        d["union"] = r.status_union
        d["best_source"] = r.status_best_source
        d["ra_only"] = r.status_ra_only
        d["threshold_ge"] = r.status_threshold_ge
        d["old_rule"] = r.status_old_rule
        d["dup_dropped"] = _dup_dropped(r.per_inventory_lack, d["mech_primary"])
        rows.append(d)
    return pd.DataFrame(rows)


def l_map(contrast: str, coding: str = "status", tie: str | None = None) -> dict[str, float]:
    """L1 code -> L for one contrast; L1s not in the map are excluded (ties, undefined).

    ``coding``: "status" (primary), "graded" (R4, continuous, ties = 0.5 kept) or an R5
    rule. ``tie``: None (exclude ties), "lack" or "have" (resolve ties).
    """
    st = status_table()
    st = st[(st.contrast == contrast) & (st.l1 != NATIVE_L1)]
    if st.empty:
        raise KeyError(contrast)
    out: dict[str, float] = {}
    for r in st.itertuples():
        if coding == "graded":
            out[r.l1] = float(r.graded)
            continue
        s = getattr(r, coding)
        if s == "tie" and tie is not None:
            s = tie
        if s == "lack":
            out[r.l1] = 1.0
        elif s == "have":
            out[r.l1] = 0.0
    return out


def l1_profiles(contrasts=CANDIDATES) -> pd.DataFrame:
    """L1 x contrast primary status (non-native L1s)."""
    st = status_table()
    st = st[(st.l1 != NATIVE_L1) & st.contrast.isin(contrasts)]
    return st.pivot(index="l1", columns="contrast", values="status")


def substitutions() -> dict[tuple[str, str, str], frozenset[str]]:
    """(l1, contrast, target phone) -> predicted hypothesis phones (prereg §5.6 D1)."""
    from salproj import hindi_phones as hp

    s = read_csv(PREREG / "substitutions.csv")
    return {(r.l1_code, r.contrast, hp.canon(r.target)):
            frozenset(hp.canon(x) for x in r.predicted_hyp_phones.split())
            for r in s.itertuples()}


def distances() -> pd.DataFrame:
    return read_csv(PREREG / "distances.csv")


# ---------------------------------------------------------------------------
# covariates
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def word_freq() -> dict[str, float]:
    """Normalised word -> log(1 + f_w) (prereg/word_freq.csv)."""
    w = read_csv(PREREG / "word_freq.csv")
    return {nfc(a): float(b) for a, b in zip(w.word, w.logf, strict=True)}


def logf(word: str) -> float:
    return word_freq().get(nfc(word), float("nan"))


def english_flags(normalized: str) -> tuple[list[str], list[bool]]:
    """Words of ``normalized`` and their English-gloss flag (rule of prereg §5.1:
    ``english_flags`` in ``reviews/prereg_review_checks.py``)."""
    words: list[str] = []
    flags: list[bool] = []
    for tok in normalized.split():
        if tok.startswith("["):
            if words and tok.strip("[]")[:1].isupper():
                flags[-1] = True
            continue
        for w in tok.replace("-", " ").split():
            words.append(w)
            flags.append(False)
    return words, flags


def eng_for_text(text: str, normalized: str, n_norm_words: int) -> list[int]:
    """eng per normalised `text` word; all 0 if the word counts differ (prereg §5.1)."""
    words, flags = english_flags(normalized)
    if not (len(words) == len(text.split()) == n_norm_words):
        return [0] * n_norm_words
    return [int(f) for f in flags]


TAG_RE = re.compile(r"\[[^\]]*\]")


def strip_tags(s: str) -> str:
    return TAG_RE.sub(" ", s)


def std_pairs() -> frozenset[tuple[str, str]]:
    s = read_csv(PREREG / "standardisation_pairs.csv")
    return frozenset((nfc(a), nfc(b)) for a, b in zip(s.text_word, s.verbatim_word, strict=True))
