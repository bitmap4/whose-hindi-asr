"""Orthographic rules must not change G2P output (review B5, lead decision 4)."""

import pytest

from salproj.g2p import g2p_word, phones_of
from salproj.normalize import (
    DEFAULT_RULE_IDS,
    LOAN_VARIANTS,
    ORTH_RULES,
    normalize_orthographic,
)

# Rules whose claim is "same pronunciation": they keep the phones even when
# the G2P does not canonicalise the spelling first.
PRONUNCIATION_NEUTRAL = {
    "ORTH_CHANDRABINDU",
    "ORTH_NASAL_CLUSTER",
    "ORTH_FINAL_VIRAMA",
    "ORTH_LOAN_VARIANT",
    "ORTH_SSA",
}

EXAMPLES = [
    (rule.id, src)
    for rule in ORTH_RULES
    for src, _ in rule.examples
    if rule.id in DEFAULT_RULE_IDS and rule.id != "ORTH_NUKTA"
]


@pytest.mark.parametrize("rule,src", EXAMPLES)
def test_g2p_of_orth_equals_g2p(rule, src):
    dst = normalize_orthographic(src).text
    assert dst != src, (rule, src)
    assert phones_of(dst) == phones_of(src)
    if rule in PRONUNCIATION_NEUTRAL:
        a = g2p_word(src, canonicalize=False).phones
        b = g2p_word(dst, canonicalize=False).phones
        assert a == b, (rule, src)


def test_nukta_keep_is_a_no_op():
    for src, _ in next(r for r in ORTH_RULES if r.id == "ORTH_NUKTA").examples:
        word = src.split()[0]
        assert normalize_orthographic(word, nukta="keep").text == word


def test_candra_o_is_opt_in_and_changes_phones():
    assert "ORTH_CANDRA_O" not in DEFAULT_RULE_IDS
    dst = normalize_orthographic("डॉक्टर", rules=("ORTH_CANDRA_O",)).text
    assert dst == "डोक्टर" and phones_of(dst) != phones_of("डॉक्टर")


def test_loan_variants_have_identical_phones():
    for variant, canonical in LOAN_VARIANTS.items():
        assert phones_of(variant) == phones_of(canonical), (variant, canonical)
        a = g2p_word(variant, canonicalize=False).phones
        assert a == g2p_word(canonical, canonicalize=False).phones


def test_nasal_convention_is_one_rule():
    # anusvara and chandrabindu, short and long vowels: VN before stops, Ṽ elsewhere
    for a, b in [("हिन्दी", "हिंदी"), ("गान्धी", "गांधी"), ("अँधेरा", "अंधेरा"), ("चाँद", "चांद")]:
        assert g2p_word(a, canonicalize=False).phones == g2p_word(b, canonicalize=False).phones
    assert phones_of("दांत")[-2:] == ("n", "t̪")
    assert phones_of("हंस")[1] == "ə̃"
