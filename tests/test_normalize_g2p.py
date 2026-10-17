"""Normalisation rules that claim "same pronunciation" must keep G2P output."""

from salproj.g2p import phones_of
from salproj.normalize import LOAN_VARIANTS, normalize_orthographic


def test_loan_variants_have_identical_phones():
    for variant, canonical in LOAN_VARIANTS.items():
        assert phones_of(variant) == phones_of(canonical), (variant, canonical)


def test_orthographic_rules_preserve_g2p_where_claimed():
    # rules that claim identical pronunciation under our G2P
    for src in ["हिन्दी", "सम्बन्ध", "ठण्डा", "जगत्", "पञ्जाब"]:
        dst = normalize_orthographic(src).text
        assert phones_of(src) == phones_of(dst), src
