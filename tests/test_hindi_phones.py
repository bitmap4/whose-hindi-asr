import unicodedata

import pytest

from salproj import hindi_phones as hp


def test_inventory_core_symbols_present():
    for s in [
        "t̪",
        "d̪",
        "ʈ",
        "ɖ",
        "pʰ",
        "bʱ",
        "ɽ",
        "ɽʱ",
        "ʋ",
        "ʃ",
        "ʂ",
        "tʃ",
        "dʒ",
        "f",
        "z",
        "x",
        "ɣ",
        "q",
        "ə",
        "aː",
        "ɪ",
        "iː",
        "ʊ",
        "uː",
        "eː",
        "ɛː",
        "oː",
        "ɔː",
    ]:
        assert hp.is_phone(s), s


def test_symbols_are_nfd_and_nfc_input_accepted():
    for s in hp.PHONES:
        assert unicodedata.is_normalized("NFD", s)
    nfc = unicodedata.normalize("NFC", "ãː")
    assert hp.is_phone(nfc)
    assert hp.features(nfc).nasal


def test_feature_tags_consonants():
    assert hp.feature_tags("ʈʰ") >= {"consonant", "retroflex", "stop", "voiceless", "aspirated"}
    assert "breathy" in hp.feature_tags("ɡʱ")
    assert "voiced" in hp.feature_tags("ɡʱ")
    assert "sibilant" in hp.feature_tags("ʂ")
    assert "loan" in hp.feature_tags("z")
    assert "loan" not in hp.feature_tags("dʒ")
    assert hp.feature_tags("t̪") >= {"dental", "obstruent"}
    assert "sonorant" in hp.feature_tags("ʋ")


def test_feature_tags_vowels():
    assert hp.feature_tags("aː") >= {"vowel", "open", "long", "oral", "unrounded"}
    assert hp.feature_tags("ʊ̃") >= {"vowel", "short", "nasal", "rounded", "back"}


def test_nasalize_roundtrip():
    for v in hp.ORAL_VOWELS:
        n = hp.nasalize(v)
        assert n in hp.NASAL_VOWELS
        assert hp.denasalize(n) == v
        assert hp.nasalize(n) == n


def test_to_phoible():
    assert hp.to_phoible("bʱ") == unicodedata.normalize("NFD", "b̤")
    assert hp.to_phoible("tʃ") == "t̠ʃ"
    assert hp.to_phoible("ʈ") == "ʈ"


def test_unknown_symbol_raises():
    with pytest.raises(KeyError):
        hp.features("θ")
    with pytest.raises(ValueError):
        hp.validate(["p", "θ"])
