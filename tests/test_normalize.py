import unicodedata

import pytest

from salproj.normalize import (
    ORTH_RULES,
    normalize_minimal,
    normalize_orthographic,
    number_to_hindi,
)


def nfc(s):
    return unicodedata.normalize("NFC", s)


def test_minimal_punctuation_whitespace_case():
    r = normalize_minimal("  राम,  सीता।  Hello!  धीरे-धीरे ॥ ")
    assert r.text == "राम सीता hello धीरे धीरे"


def test_minimal_nfc_nukta_decomposed():
    precomposed = "ज़"  # ज़ as one code point
    r = normalize_minimal(precomposed + "रूर")
    assert r.text == nfc("ज़रूर")
    assert "़" in r.text


def test_digits_policies():
    assert normalize_minimal("२५ लोग").text == "25 लोग"
    assert normalize_minimal("२५ लोग", digits="keep").text == "२५ लोग"
    assert normalize_minimal("2.5 किलो").text == "2.5 किलो"
    assert normalize_minimal("25 लोग", digits="words").text == "पच्चीस लोग"
    assert normalize_minimal("1,00,000", digits="words").text == "एक लाख"
    assert normalize_minimal("50%", digits="words").text == "पचास प्रतिशत"
    assert normalize_minimal("2.5", digits="words").text == "दो दशमलव पाँच"
    with pytest.raises(ValueError):
        normalize_minimal("x", digits="roman")


def test_number_to_hindi():
    assert number_to_hindi(0) == "शून्य"
    assert number_to_hindi(99) == "निन्यानवे"
    assert number_to_hindi(1947) == "उन्नीस सौ सैंतालीस"
    assert number_to_hindi(1947, hundreds_reading=False) == "एक हजार नौ सौ सैंतालीस"
    assert number_to_hindi(1000) == "एक हजार"
    assert number_to_hindi(2025) == "दो हजार पच्चीस"
    assert number_to_hindi(2_50_00_000) == nfc("दो करोड़ पचास लाख")


@pytest.mark.parametrize(
    "src,dst,rule",
    [
        ("हिन्दी", "हिंदी", "ORTH_NASAL_CLUSTER"),
        ("सम्बन्ध", "संबंध", "ORTH_NASAL_CLUSTER"),
        ("ठण्डा", "ठंडा", "ORTH_NASAL_CLUSTER"),
        ("माँ", "मां", "ORTH_CHANDRABINDU"),
        ("गयी", "गई", "ORTH_YA_GLIDE"),
        ("चाहिये", "चाहिए", "ORTH_YA_GLIDE"),
        ("जायेगा", "जाएगा", "ORTH_YA_GLIDE"),
        ("जगत्", "जगत", "ORTH_FINAL_VIRAMA"),
        ("हुवा", "हुआ", "ORTH_VA_GLIDE"),
        ("जावो", "जाओ", "ORTH_VA_GLIDE"),
        ("हज़ार", "हजार", "ORTH_NUMBER_VARIANT"),
        ("भाषा", "भाशा", "ORTH_SSA"),
        ("मारकेट", "मार्केट", "ORTH_LOAN_VARIANT"),
    ],
)
def test_orth_rules_fire(src, dst, rule):
    r = normalize_orthographic(src)
    assert r.text == nfc(dst)
    assert rule in r.counts()


def test_orth_rules_do_not_overfire():
    for w in ["अन्न", "सम्मान", "उन्होंने", "कन्या", "ये", "समय", "मंज़िल"]:
        r = normalize_orthographic(w)
        assert r.text == nfc(w), w
        assert r.fired == []


def test_nukta_modes():
    w = "ज़्यादा सड़क फ़ोन"
    assert normalize_orthographic(w).text == nfc(w)
    assert normalize_orthographic(w, nukta="strip_loan").text == nfc("ज्यादा सड़क फोन")
    assert normalize_orthographic(w, nukta="strip_all").text == nfc("ज्यादा सडक फोन")
    r = normalize_orthographic(w, nukta="strip_loan")
    assert r.counts() == {"ORTH_NUKTA": 2}
    assert r.params["nukta"] == "strip_loan"


def test_rule_subset_and_unknown_rule():
    r = normalize_orthographic("हिन्दी माँ", rules=("ORTH_CHANDRABINDU",))
    assert r.text == nfc("हिन्दी मां")
    with pytest.raises(ValueError):
        normalize_orthographic("x", rules=("NOPE",))


def test_every_rule_documented_with_examples():
    for rule in ORTH_RULES:
        assert rule.description and rule.examples


def test_bracket_tags_dropped_and_counted():
    r = normalize_minimal("[uhh] ठीक [noise] है")
    assert r.text == "ठीक है"
    assert r.counts() == {"MIN_BRACKET_TAG": 2}


def test_zero_width_deleted_without_space_at_minimal_level():
    r = normalize_minimal("क्‍ष द्‌व")
    assert r.text == "क्ष द्व"
    assert r.counts() == {"MIN_ZERO_WIDTH": 2}


def test_number_words_have_no_nukta_and_match_written_words():
    a = normalize_orthographic("एक हज़ार", digits="words").text
    b = normalize_orthographic("1000", digits="words").text
    assert a == b == "एक हजार"
