from pathlib import Path

import pytest

from salproj import hindi_phones as hp
from salproj.g2p import G2PError, evaluate, g2p_text, g2p_word, load_gold, phones_of

GOLD = str(Path(__file__).parent / "fixtures" / "g2p_gold.tsv")


def ph(s):
    return tuple(hp.canon(x) for x in s.split())


@pytest.mark.parametrize(
    "word,expected",
    [
        # word-final schwa deletion
        ("राम", "r aː m"),
        ("घर", "ɡʱ ə r"),
        # medial V C _ C V deletion, right to left
        ("कमला", "k ə m l aː"),
        ("समझना", "s ə m ə dʒʱ n aː"),
        ("बचपन", "b ə tʃ p ə n"),
        ("हलचल", "ɦ ə l tʃ ə l"),
        ("अचानक", "ə tʃ aː n ə k"),
        # schwa kept: first syllable, before a cluster, after cluster + j/r
        ("जंगल", "dʒ ə ŋ ɡ ə l"),
        ("सत्य", "s ə t̪ j ə"),
        ("मित्र", "m ɪ t̪ r ə"),
        ("धर्म", "d̪ʱ ə r m"),
        # anusvara and chandrabindu
        ("हिंदी", "ɦ ɪ n d̪ iː"),
        ("ठंडा", "ʈʰ ə ɳ ɖ aː"),
        ("माँ", "m ãː"),
        ("में", "m ẽː"),
        ("हंस", "ɦ ə̃ s"),
        # nukta consonants
        ("ज़मीन", "z ə m iː n"),
        ("सड़क", "s ə ɽ ə k"),
        ("पढ़ना", "p ə ɽʱ n aː"),
        ("ख़बर", "x ə b ə r"),
        # conjuncts, ऋ, ज्ञ, क्ष
        ("प्यार", "p j aː r"),
        ("कृपा", "k r ɪ p aː"),
        ("ज्ञान", "ɡ j aː n"),
        ("क्षमा", "k ʃ ə m aː"),
        ("भाषा", "bʱ aː ʃ aː"),
        # visarga
        ("दुःख", "d̪ ʊ kʰ"),
        ("अतः", "ə t̪ ə ɦ"),
        # loans with candra o
        ("डॉक्टर", "ɖ ɔ k ʈ ə r"),
    ],
)
def test_known_words(word, expected):
    assert g2p_word(word).phones == ph(expected)


def test_flags():
    assert "schwa_deleted" in g2p_word("कमला").flags
    assert "final_schwa_kept" in g2p_word("सत्य").flags
    assert "nukta" in g2p_word("ज़मीन").flags
    assert "visarga" in g2p_word("दुःख").flags
    assert "exception" in g2p_word("सिंह").flags
    assert g2p_word("सिंह", use_exceptions=False).phones != g2p_word("सिंह").phones


def test_latin_code_mixed():
    r = g2p_word("school")
    assert r.code_mixed and "latin_lexicon" in r.flags
    assert r.phones == ph("s k uː l")
    r = g2p_word("Laptop")
    assert r.code_mixed and "latin_rules" in r.flags
    hp.validate(list(r.phones))
    assert g2p_word("shop").phones[0] == "ʃ"


def test_numerals_and_mixed_script():
    r = g2p_word("25")
    assert "numeral" in r.flags
    assert r.phones == g2p_word("पच्चीस").phones
    r = g2p_word("मेराphone")
    assert "mixed_script" in r.flags and r.code_mixed


def test_errors_are_loud():
    with pytest.raises(G2PError):
        g2p_word("")
    with pytest.raises(G2PError):
        g2p_word("दो शब्द")
    with pytest.raises(G2PError):
        g2p_word("ab@c")
    with pytest.raises(G2PError):
        g2p_word("ঀ")  # Bengali sign


def test_g2p_text_splits_words():
    rs = g2p_text("राम घर")
    assert [r.word for r in rs] == ["राम", "घर"]


def test_gold_set_size_sources_and_inventory():
    rows = load_gold(GOLD)
    assert len(rows) >= 300
    cats = {r["category"] for r in rows}
    assert {"schwa", "conjunct", "nukta", "loan", "compound", "nasal"} <= cats
    for r in rows:
        assert r["source"].startswith("https://en.wiktionary.org/w/index.php?")
        assert "oldid=" in r["source"]
        for v in r["variants"]:
            hp.validate(list(v))
        hp.validate(list(phones_of(r["word"])))


def test_gold_accuracy_regression_guard():
    res = evaluate(GOLD)
    assert res["per"] <= 0.03
    assert res["word_acc"] >= 0.90
